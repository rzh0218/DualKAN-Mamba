"""三阶段训练器（M4 完整实现）。

三阶段训练策略（对应 SPEC §5）：
- Stage1（背景重建预训练，~30epoch）：冻结目标分支（T=0），
    L = λ_rec·L_rec + λ_tv·TV(B)
- Stage2（目标分支监督训练，~50epoch）：冻结背景分支（或低LR），
    L = L_seg + λ_sparse·L_sparse + λ_res·L_res
- Stage3（联合微调，~120epoch）：全解冻，
    L = λ_seg·L_seg + λ_rec·L_rec + λ_sparse·L_sparse + λ_dis·L_dis + λ_tv·TV(T)

坍缩监控：
- mean(T) 趋近于零 → 告警
- T̃·B̃ 长期不下降 → 告警
"""
import json
import copy
import os
import time
from typing import Optional

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast

from .optimizer import build_optimizer, build_scheduler, get_lr_dict, MambaWarmupScheduler
from ..metrics.build import MetricsCalculator
from ..metrics.fast import FastMetricsCalculator, build_target_cache
from ..utils.logger import setup_logger, TensorBoardLogger
from ..utils.misc import save_checkpoint, count_parameters, make_output_dirs, save_config


class ThreeStageTrainer:
    """三阶段训练器。

    Args:
        cfg: 配置 dict
        model: 模型（DualKANDetector）
        criterion: 损失函数（CombinedLoss）
        train_loader: 训练集 DataLoader
        val_loader: 验证集 DataLoader（可选）
        test_loader: 测试集 DataLoader（可选，训练结束自动输出全指标用）
        exp_name: 实验名称
    """

    def __init__(
        self,
        cfg: dict,
        model: nn.Module,
        criterion: nn.Module,
        train_loader,
        val_loader=None,
        test_loader=None,
        exp_name: str = "default",
    ):
        self.cfg = cfg
        self.model = model
        self.criterion = criterion
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader

        # 设备
        self.device = torch.device(
            cfg["project"]["device"] if torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)

        # 输出目录
        self.dirs = make_output_dirs(cfg["project"]["output_dir"], exp_name)
        save_config(cfg, os.path.join(self.dirs["config"], "config.yaml"))

        # 日志
        self.logger = setup_logger(self.dirs["logs"], name="train")
        self.tb_logger = TensorBoardLogger(self.dirs["logs"])

        # 混合精度
        self.use_amp = cfg["project"].get("amp", True) and self.device.type == "cuda"
        self.scaler = GradScaler(enabled=self.use_amp)

        # 训练阶段配置
        self.stage_epochs = {
            1: cfg["train"]["stage1"]["epochs"],
            2: cfg["train"]["stage2"]["epochs"],
            3: cfg["train"]["stage3"]["epochs"],
        }
        self.stage2_bg_lr_scale = cfg["train"]["stage2"].get("bg_lr_scale", 0.0)

        # 末尾精修区间（可选）：常规三阶段完成后，加载 val best → 独立低 lr 调度
        # final_refine.enabled=false（或不写）时行为与旧版完全一致。
        self.final_refine = cfg["train"].get("final_refine", {}) or {}
        self.stage3_refinement = cfg['train']['stage3'].get('refinement', {}) or {}
        if self.stage3_refinement.get('enabled') and self.final_refine.get('enabled'):
            raise ValueError('Stage3 refinement replaces final_refine; enable only one')
        self._stage3_refinement_resume = None
        self._training_metric_loader = None
        self._training_metric_batches = None
        self._training_target_cache = None
        self.training_metric_history = []

        # 平滑窗口选模（治理训练震荡 / val 尖峰坏权重）：
        # 常规阶段 best 竞争改用"当前轮 + 前 N-1 轮"的 trailing 窗口平均 val IoU
        # 比较（选中窗口均值峰值的中心轮权重），避免单轮孤立尖峰当选。
        # val_smooth_window=1（默认）时行为与旧版完全一致（单轮比较）。
        # 精修阶段保持单轮竞争（低 lr 轨迹相对平稳，尖峰多为真实收益；且原 best 兜底）。
        self.val_smooth_window = max(1, int(cfg["train"].get("val_smooth_window", 1) or 1))
        self._sel_val_history = []  # 参与选模轮次的 val IoU（按时间序）

        # 优化器与调度器
        total_epochs = sum(self.stage_epochs.values())
        self.optimizer = build_optimizer(model, cfg)
        self.scheduler = build_scheduler(self.optimizer, cfg, total_epochs)
        self.mamba_warmup = self._build_mamba_warmup()

        # 训练状态
        self.current_epoch = 0
        self.current_stage = 0
        self.best_metric = 0.0
        self.best_val_record = None  # best 时的验证指标快照（epoch/stage/IoU/nIoU/Pd/Fa/threshold）
        self.global_step = 0
        # no-val 协议（eval_on_test）下的 test 评估点记录
        self.test_eval_history = []
        self.test_top_k = int(cfg["train"].get("test_top_k", 0))
        self.test_top_checkpoints = []
        if self.test_top_k < 0:
            raise ValueError("test_top_k must be nonnegative")
        if self.test_top_k and (val_loader is not None or test_loader is None
                                or not cfg["train"].get("eval_on_test")
                                or self.final_refine.get("enabled")
                                or self.stage3_refinement.get("enabled")):
            raise ValueError("test_top_k requires ordinary three-stage test-set selection")
        # 快速评估：test GT 连通域缓存（构建一次，多次评估复用；仅无过滤协议）
        self._test_target_cache = None
        self._test_batches = None

        # 坍缩监控历史
        self.collapse_history = {"mean_T": [], "Ttilde_Btilde": []}

        # 日志初始化
        self.logger.info(f"[INIT] Model parameters: {count_parameters(model) / 1e6:.3f}M")
        self.logger.info(f"[INIT] Device: {self.device}, AMP: {self.use_amp}")
        self.logger.info(f"[INIT] Output dir: {self.dirs['exp']}")
        self.logger.info(f"[INIT] Stage epochs: {self.stage_epochs}")
        self.logger.info(f"[INIT] Optimizer param groups: {len(self.optimizer.param_groups)}")
        for g in self.optimizer.param_groups:
            self.logger.info(f"       {g.get('name','?')}: lr={g['lr']}, params={len(g['params'])}")

    # ================================================================
    # 阶段管理
    # ================================================================

    def _set_stage(self, stage: int):
        """设置训练阶段，调整冻结策略。

        Args:
            stage: 1 / 2 / 3
        """
        self.current_stage = stage
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"进入 Stage {stage}")
        self.logger.info(f"{'='*60}")

        if stage == 1:
            # Stage1：冻结目标分支，训练背景分支 + 编码器
            self._freeze_target_branch()
            self.logger.info("Stage1: 目标分支冻结 (requires_grad=False)")
            self.logger.info("Stage1: 损失 = λ_rec·L_rec + λ_tv·TV(B)")

        elif stage == 2:
            # Stage2：冻结背景分支（或低LR），训练目标分支 + 编码器
            self._freeze_bg_branch(lr_scale=self.stage2_bg_lr_scale)
            if self.stage2_bg_lr_scale == 0:
                self.logger.info("Stage2: 背景分支冻结 (requires_grad=False)")
            else:
                self.logger.info(f"Stage2: 背景分支低学习率 (lr_scale={self.stage2_bg_lr_scale})")
            self.logger.info("Stage2: 损失 = L_seg + λ_sparse·L_sparse + λ_res·L_res")

        elif stage == 3:
            # Stage3：全解冻
            self._unfreeze_all()
            self.logger.info("Stage3: 全解冻 (all requires_grad=True)")
            self.logger.info("Stage3: 损失 = 全五项 + TV(T)")

        else:
            raise ValueError(f"Invalid stage: {stage}. Must be 1, 2, or 3.")

        # 重建优化器（参数分组可能变化）
        self.optimizer = build_optimizer(self.model, self.cfg)
        total_epochs = sum(self.stage_epochs.values())
        self.scheduler = build_scheduler(self.optimizer, self.cfg, total_epochs)
        self.mamba_warmup = self._build_mamba_warmup()

        # 阶段切换：释放上一阶段验证/保存遗留的显存缓存块，降低 Stage3
        # 全解冻（新增整条背景分支的保存激活）时的 OOM 概率
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        # 显著性掩蔽 α：Stage1/2 目标分支冻结 → 掩蔽关闭（α=0）；Stage3 起 warmup
        if hasattr(self.model, "set_saliency_alpha_value"):
            if stage in (1, 2):
                self.model.set_saliency_alpha_value(0.0)
            else:
                self.model.set_saliency_alpha(0)

        # Stage1 强制 T≡0（tune4 根因修复）：冻结只停梯度、不停前向输出，
        # 随机初始化的 T（mean≈0.45）会部分满足 L_rec 挤死 B；Stage1 重建必须
        # 完全由 B 承担（对应 recon_loss 文档"T=0 退化为 ||I−B||₁"设计意图）。
        if hasattr(self.model, "set_force_T_zero"):
            self.model.set_force_T_zero(stage == 1)

        # 阶段切换：清空坍缩监控历史（T̃·B̃ 判据改为阶段内比较，避免跨阶段
        # 尺度突变——如 Stage2 目标分支开始训练、T̃ 增长——被误报为"同质化"）
        if hasattr(self, "collapse_history"):
            for k in self.collapse_history:
                self.collapse_history[k].clear()

    def _build_mamba_warmup(self, total_epochs: Optional[int] = None):
        """构建 Mamba 分组学习率 warmup 调度器（无 mamba 分组时为 None）。

        Args:
            total_epochs: 余弦总长度（缺省=三阶段 epoch 总和；末尾精修区间
                          传精修轮数，使 cosine 在精修期内走满到下限）。
        """
        has_mamba_group = any(
            g.get("name") == "mamba" for g in self.optimizer.param_groups
        )
        if not has_mamba_group:
            return None
        warmup_epochs = self.cfg["train"].get("mamba_warmup_epochs", 5)
        if total_epochs is None:
            total_epochs = sum(self.stage_epochs.values())
        base_lr = self.cfg["train"]["stage1"].get("lr_bg", 5e-4)
        min_lr = self.cfg["train"].get("lr_min", 1e-6)
        self.logger.info(
            f"[INIT] Mamba LR warmup: {warmup_epochs} epochs → cosine, "
            f"base_lr={base_lr:.2e}, min_lr={min_lr:.2e}"
        )
        return MambaWarmupScheduler(
            self.optimizer,
            mamba_group_name="mamba",
            warmup_epochs=warmup_epochs,
            total_epochs=total_epochs,
            base_lr=base_lr,
            min_lr=min_lr,
        )

    def _freeze_target_branch(self):
        """冻结目标分支参数。"""
        for name, param in self.model.named_parameters():
            if "target_branch" in name:
                param.requires_grad = False
            else:
                param.requires_grad = True

    def _freeze_bg_branch(self, lr_scale: float = 0.0):
        """冻结背景分支参数（或低学习率）。

        Args:
            lr_scale: 0=完全冻结，>0=低学习率（暂不实现低LR，直接冻结）
        """
        for name, param in self.model.named_parameters():
            if "bg_branch" in name:
                param.requires_grad = (lr_scale > 0)
            else:
                param.requires_grad = True

    def _unfreeze_all(self):
        """解冻所有参数。"""
        for param in self.model.parameters():
            param.requires_grad = True

    def _check_freeze(self, stage: int) -> bool:
        """验证冻结策略是否正确。

        Returns:
            bool: 是否正确
        """
        target_frozen = all(
            not p.requires_grad for n, p in self.model.named_parameters()
            if "target_branch" in n
        )
        bg_frozen = all(
            not p.requires_grad for n, p in self.model.named_parameters()
            if "bg_branch" in n
        )
        all_trainable = all(p.requires_grad for p in self.model.parameters())

        if stage == 1:
            return target_frozen and not bg_frozen
        elif stage == 2:
            return bg_frozen and not target_frozen
        elif stage == 3:
            return all_trainable
        return False

    # ================================================================
    # 训练主循环
    # ================================================================

    def train(self, max_epochs: Optional[int] = None, start_stage: int = 1):
        """执行三阶段训练。

        Args:
            max_epochs: 最大训练 epoch 数（None=按配置完整训练）
            start_stage: 起始阶段（1/2/3）。>1 时跳过之前的阶段（用于续训，
                         加载权重后直接从目标阶段开始），epoch 编号保持全局连续。
        """
        self.logger.info("\n" + "=" * 60)
        self.logger.info("开始三阶段训练")
        self.logger.info("=" * 60)

        epoch_offset = 0
        truncated = False
        for stage in ([] if self._stage3_refinement_resume is not None else [1, 2, 3]):
            if stage < start_stage:
                epoch_offset += self.stage_epochs[stage]
                self.logger.info(
                    f"[RESUME] 跳过 Stage {stage}（{self.stage_epochs[stage]} epochs），"
                    f"从 Stage {start_stage} 继续（全局 epoch 从 {epoch_offset} 起）"
                )
                continue
            self._set_stage(stage)

            # 验证冻结策略
            if not self._check_freeze(stage):
                self.logger.warning(f"[WARN] Stage {stage} 冻结策略验证失败！")

            stage_epochs = self.stage_epochs[stage]
            if max_epochs is not None:
                stage_epochs = min(stage_epochs, max(1, max_epochs - epoch_offset))

            for epoch_in_stage in range(stage_epochs):
                epoch = epoch_offset + epoch_in_stage
                self.current_epoch = epoch

                # 显著性掩蔽 α：Stage3 内按 epoch_in_stage 线性 warmup
                if stage == 3 and hasattr(self.model, "set_saliency_alpha"):
                    self.model.set_saliency_alpha(epoch_in_stage)

                self._train_one_epoch(epoch, stage)
                if stage == 3 and (self.stage3_refinement.get('enabled')
                                   or self.cfg['train'].get('training_metrics', False)):
                    self._record_training_metrics(epoch)

                # 验证 / no-val 协议下定期 test 评估
                eval_interval = self.cfg["train"].get("eval_interval", 5)
                # Stage3 每个 epoch 都验证（细粒度观察 best IoU 轨迹，选模更准）
                if stage == 3:
                    eval_interval = 1
                # no-val + eval_on_test：可选从某全局 epoch 起才开始 test 评估选模
                eval_on_test_from = self.cfg["train"].get("eval_on_test_from_epoch", 0)
                if self.val_loader is not None and (epoch + 1) % eval_interval == 0:
                    metric, det = self._validate(epoch, stage)
                    # Stage1 不参与 best 竞争（目标分支冻结、T=0，IoU 无意义）；
                    # Stage2/3 按同一验证 IoU 口径比较。
                    # IoU 相同时保留较早 checkpoint（严格大于 + 1e-8 epsilon）。
                    participate = stage >= 2
                    is_best = False
                    if participate:
                        # 平滑窗口选模：trailing 窗口（当前轮 + 前 N-1 轮）平均 val IoU
                        # 作为选模指标，避免训练震荡下单轮孤立尖峰当选（test 可能崩）。
                        # val_smooth_window=1 时等价于旧版单轮比较。
                        self._sel_val_history.append(metric)
                        w = self.val_smooth_window
                        if len(self._sel_val_history) >= w:
                            sel_metric = sum(self._sel_val_history[-w:]) / w
                            if sel_metric > self.best_metric + 1e-8:
                                self.best_metric = sel_metric
                                self.best_val_record = {
                                    "epoch": epoch + 1,
                                    "stage": stage,
                                    "val_iou": det["iou"],
                                    "val_iou_smooth": sel_metric,
                                    "val_niou": det["niou"],
                                    "val_pd": det["pd"],
                                    "val_fa": det["fa"],
                                    "threshold": det["threshold"],
                                }
                                is_best = True
                    self._save_checkpoint(epoch, stage, is_best=is_best,
                                          val_record=self.best_val_record if is_best else None)
                elif (self.cfg["train"].get("eval_on_test", False)
                      and self.test_loader is not None
                      and (epoch + 1) % eval_interval == 0
                      and (epoch + 1) >= eval_on_test_from):
                    metric, det = self._evaluate_test(epoch, stage)
                    if self.test_top_k:
                        is_best = self.best_val_record is None or metric > self.best_metric
                    else:
                        is_best = metric > self.best_metric + 1e-8
                    if is_best:
                        self.best_metric = metric
                        self.best_val_record = {
                            "epoch": epoch + 1,
                            "stage": stage,
                            "mode": "test",
                            "val_iou": det["iou"],
                            "val_niou": det["niou"],
                            "val_pd": det["pd"],
                            "val_fa": det["fa"],
                            "threshold": det["threshold"],
                        }
                    if self.test_top_k:
                        self._record_test_selection()
                    else:
                        self._save_checkpoint(epoch, stage, is_best=is_best,
                                              val_record=self.best_val_record if is_best else None)
                else:
                    # 定期保存
                    if not self.test_top_k and (epoch + 1) % self.cfg["train"].get("save_interval", 10) == 0:
                        self._save_checkpoint(epoch, stage, is_best=False)

                # 学习率调度
                if self.scheduler is not None:
                    self.scheduler.step()
                if self.mamba_warmup is not None:
                    self.mamba_warmup.step()

            epoch_offset += stage_epochs
            if max_epochs is not None and epoch_offset >= max_epochs:
                truncated = True
                break

        if self.stage3_refinement.get('enabled') and not truncated:
            from .stage3_refinement import Stage3Refinement
            Stage3Refinement(self).run(self._stage3_refinement_resume)

        # —— 末尾精修区间（可选 final_refine.enabled）——
        # 常规三阶段完整跑完（未被 --epochs 截断）且启用时才触发：
        # 加载常规阶段 val best → 独立低 lr 余弦调度精修 N 轮 →
        # 精修各轮与原 best 一起按 val IoU 竞争（只有超过才替换 best_model.pth）。
        if self.final_refine.get("enabled", False) and not truncated:
            if (self.val_loader is None
                    and not self.cfg["train"].get("eval_on_test", False)):
                self.logger.warning(
                    "[REFINE] final_refine.enabled 但无验证集且未开 eval_on_test，跳过精修"
                )
            else:
                self._run_final_refine()

        # 训练结束：始终保存 last checkpoint，不覆盖 best_model.pth。
        # best 已在 Stage2/3（及可选精修区间）验证点中按 IoU 锁定；
        # 末尾保存仅作为 last 轮次备份（精修开启时 = 精修最后一轮）。
        if not self.test_top_k and not (self.stage3_refinement.get('enabled') and not truncated):
            self._save_checkpoint(self.current_epoch, self.current_stage, is_best=False,
                                  is_last=True)
        self.tb_logger.close()
        self.logger.info("\n" + "=" * 60)
        self.logger.info("三阶段训练完成")
        sel_mode = "test" if (self.val_loader is None and self.best_val_record
                              and self.best_val_record.get("mode") == "test") else "val"
        self.logger.info(f"Best {sel_mode} IoU: {self.best_metric:.4f}")
        if self.best_val_record is not None:
            self.logger.info(
                f"Best at epoch {self.best_val_record['epoch']} "
                f"(stage {self.best_val_record['stage']}, 选模口径={sel_mode}), "
                f"nIoU {self.best_val_record['val_niou']:.4f}, "
                f"Pd {self.best_val_record['val_pd']:.4f}, "
                f"th {self.best_val_record['threshold']}"
            )
        self.logger.info("=" * 60)

        # eval_on_test 模式：打印各评估点 test 指标汇总 + 最佳 epoch
        if self.cfg["train"].get("eval_on_test", False) and self.test_eval_history:
            self._print_test_summary()

        # 训练结束自动输出全指标（IoU/nIoU/Pd/F1/Fa/TP-FN-FP；train.final_eval=false 关闭）
        if self.cfg["train"].get("final_eval", True):
            # 精修流程：最终评估用选模结果（best_model.pth = 常规 best 与精修
            # 各轮中的胜者），而非训练末尾权重——与"选定后再评估 test"协议一致。
            if (self.final_refine.get("enabled", False) or self.stage3_refinement.get('enabled')) and not truncated:
                best_path = os.path.join(self.dirs["checkpoints"], "best_model.pth")
                if os.path.exists(best_path):
                    bsd = torch.load(best_path, map_location=self.device,
                                     weights_only=False)["model_state_dict"]
                    self.model.load_state_dict(bsd)
                    self.logger.info("[REFINE] final_eval 加载最终 best（选模结果）")
            if self.val_loader is not None:
                self._full_evaluate("val", self.val_loader)
            if self.test_loader is not None:
                self._full_evaluate("test", self.test_loader)

    def _make_training_metric_loader(self):
        """All training images, fixed order, no augmentation or dropped tail."""
        if self._training_metric_loader is None:
            from torch.utils.data import DataLoader
            from ..data.transforms import build_val_transforms
            dataset = copy.copy(self.train_loader.dataset)
            if hasattr(dataset, 'transforms'):
                data = self.cfg['data']
                dataset.transforms = build_val_transforms(data.get('img_size', 256),
                                                         data.get('normalize', True),
                                                         data.get('to_gray', True))
            self._training_metric_loader = DataLoader(
                dataset, batch_size=self.cfg['data']['batch_size'], shuffle=False,
                drop_last=False, num_workers=0, collate_fn=self.train_loader.collate_fn)
        return self._training_metric_loader

    def _record_training_metrics(self, epoch):
        from .stage3_refinement import preserved_evaluation, atomic_json
        started = time.perf_counter()
        fast = self.cfg['train'].get('fast_training_metrics', False)
        with preserved_evaluation(self.model), torch.inference_mode():
            if fast:
                # Only cache the ordered, unaugmented evaluation view of the train split.
                if self._training_target_cache is None:
                    self._training_metric_batches = tuple(
                        (b['image'].to(self.device), b['mask'].cpu())
                        for b in self._make_training_metric_loader())
                    masks = torch.cat([mask for _, mask in self._training_metric_batches])
                    self._training_target_cache = build_target_cache(masks)
                    self.logger.info('[FAST-EVAL] training_set cached %d images', len(masks))
                # Centroid Fa is a separate paper metric for test selection only.
                metric_cfg = dict(self.cfg, eval=dict(self.cfg['eval'], paper_fa=False))
                calculator = FastMetricsCalculator(metric_cfg, self._training_target_cache)
                for images, masks in self._training_metric_batches:
                    calculator.update(self.model(images)['pred'].float(), masks)
            else:
                calculator = MetricsCalculator(self.cfg)
                for batch in self._make_training_metric_loader():
                    prediction = self.model(batch['image'].to(self.device))['pred'].float().cpu()
                    calculator.update(prediction, batch['mask'].cpu())
            metric = calculator.compute()
        self.training_metric_history.append(dict(epoch=epoch + 1, stage=3,
                                                  metric_label='training_set', metrics=metric))
        atomic_json(os.path.join(self.dirs['exp'], 'training_metrics.json'), self.training_metric_history)
        self.logger.info('[TRAIN-METRICS] Epoch[%d] IoU %.8f nIoU %.8f Pd %.8f Fa %.8f | Time: %.2fs',
                         epoch + 1, *[metric[k] for k in ('iou', 'niou', 'pd', 'fa')],
                         time.perf_counter() - started)

    def _train_one_epoch(self, epoch: int, stage: int):
        """训练一个 epoch。

        Args:
            epoch: 全局 epoch 编号
            stage: 当前阶段（1/2/3）
        """
        self.model.train()
        total_loss = 0.0
        loss_components = {}
        num_batches = 0
        start_time = time.time()

        for batch_idx, batch in enumerate(self.train_loader):
            # 数据移到设备
            images = batch["image"].to(self.device)
            masks = batch["mask"].to(self.device)
            batch["image"] = images
            batch["mask"] = masks

            self.optimizer.zero_grad()

            with autocast(enabled=self.use_amp):
                outputs = self.model(images)
                loss_dict = self.criterion(outputs, batch, stage=stage)
                loss = loss_dict["loss"]

            # 数值防御：batch loss 非有限值（nan/inf）时跳过该 batch，
            # 避免污染权重后整段训练永久 nan（GradScaler 检测不到 NaN 梯度）。
            if not torch.isfinite(loss):
                self.logger.warning(
                    f"[SKIP] Epoch[{epoch}] Batch[{batch_idx}] loss 非有限值 "
                    f"(nan/inf)，跳过该 batch 不更新参数"
                )
                self.optimizer.zero_grad()
                continue

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.cfg["train"].get("grad_clip", 1.0)
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # 统计
            total_loss += loss.item()
            for key, val in loss_dict.items():
                if key != "loss":
                    loss_components[key] = loss_components.get(key, 0.0) + val.item()
            num_batches += 1
            self.global_step += 1

            # 坍缩监控（train.collapse_monitor=false 时完全关闭，日志零警告；
            # 开启时仅对含 GT 目标的批次判 max(T)——无目标背景批次 T→0 是正确行为）
            if self.cfg["train"].get("collapse_monitor", True):
                self._check_collapse(outputs, has_target=(masks.sum() > 0).item())

            # 日志
            if (batch_idx + 1) % self.cfg["train"].get("log_interval", 20) == 0:
                avg_loss = total_loss / num_batches
                lr_dict = get_lr_dict(self.optimizer)
                lr_str = ", ".join(f"{k}={v:.2e}" for k, v in lr_dict.items())
                self.logger.info(
                    f"Stage{stage} Epoch[{epoch+1}] Batch[{batch_idx+1}/{len(self.train_loader)}] "
                    f"Loss: {avg_loss:.4f} | lr: {lr_str}"
                )
                self.tb_logger.log_scalar(f"stage{stage}/train_loss", avg_loss, self.global_step)

        # Epoch 总结
        elapsed = time.time() - start_time
        avg_loss = total_loss / max(num_batches, 1)
        avg_components = {k: v / max(num_batches, 1) for k, v in loss_components.items()}
        comp_str = ", ".join(f"{k}={v:.4f}" for k, v in avg_components.items())
        self.logger.info(
            f"Stage{stage} Epoch[{epoch+1}] Avg Loss: {avg_loss:.4f} | {comp_str} | "
            f"Time: {elapsed:.1f}s"
        )
        self.tb_logger.log_scalar(f"stage{stage}/epoch_loss", avg_loss, epoch)

    @torch.no_grad()
    def _validate(self, epoch: int, stage: int) -> tuple:
        """在验证集上评估，返回 (metric, det_dict)。

        Returns:
            metric: 验证集全局累计像素 IoU（与 evaluate.py 同口径），用于 best 选择。
            det_dict: MetricsCalculator.compute() 的完整结果（IoU/nIoU/Pd/Fa/TP/FN/FP）。
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        calculator = MetricsCalculator(self.cfg)

        for batch in self.val_loader:
            images = batch["image"].to(self.device)
            masks = batch["mask"].to(self.device)
            batch["image"] = images
            batch["mask"] = masks

            with autocast(enabled=self.use_amp):
                outputs = self.model(images)
                loss_dict = self.criterion(outputs, batch, stage=stage)

            total_loss += loss_dict["loss"].item()
            num_batches += 1
            calculator.update(outputs["pred"].cpu(), batch["mask"].cpu())

        avg_loss = total_loss / max(num_batches, 1)
        det = calculator.compute()
        metric = det["iou"]  # best 选择指标 = 验证 IoU（不再用 loss 倒数）
        self.logger.info(
            f"[VAL] Stage{stage} Epoch[{epoch+1}] Loss: {avg_loss:.4f} | "
            f"IoU {det['iou']:.4f} | nIoU {det['niou']:.4f} | "
            f"Pd {det['pd']:.4f} | F1 {det.get('f1', 0.0):.4f} | "
            f"Fa {det['fa']:.4f} ({det['fa_unit']}) | TP/FN/FP {det['tp']}/{det['fn']}/{det['fp']} | GT {det['num_gt']}"
        )
        self.tb_logger.log_scalar(f"stage{stage}/val_loss", avg_loss, epoch)
        self.tb_logger.log_scalar(f"stage{stage}/val_iou", det["iou"], epoch)
        return metric, det

    @torch.no_grad()
    def _full_evaluate(self, split: str, loader) -> dict:
        """训练结束全指标评估：IoU / nIoU / Pd / Precision / F1 / Fa / Fa_pixel / TP-FN-FP。

        在给定划分（val/test）上跑完整检测指标并保存 JSON 到
        outputs/<exp>/eval/train_final_<split>.json，随后打印汇总。
        阈值与虚警后处理过滤均取配置 eval 段（与 evaluate.py 同口径）。
        """
        from torch.utils.data import DataLoader
        assert isinstance(loader, DataLoader) or hasattr(loader, "__iter__"), \
            "loader 必须可迭代"

        self.model.eval()
        calculator = MetricsCalculator(self.cfg)
        for batch in loader:
            images = batch["image"].to(self.device)
            outputs = self.model(images)
            calculator.update(outputs["pred"].cpu(), batch["mask"].cpu())

        det = calculator.compute()
        eval_dir = os.path.join(self.dirs["exp"], "eval")
        os.makedirs(eval_dir, exist_ok=True)
        out_path = os.path.join(eval_dir, f"train_final_{split}.json")
        with open(out_path, "w") as f:
            json.dump({"split": split, "detection": det}, f, indent=2, ensure_ascii=False)

        self.logger.info("\n" + "=" * 60)
        self.logger.info(f"[FINAL EVAL] {split}（阈值 {det['threshold']}）")
        self.logger.info(
            f"  IoU {det['iou']:.4f} | nIoU {det['niou']:.4f} | Pd {det['pd']:.4f} | "
            f"F1 {det.get('f1', 0.0):.4f}"
        )
        self.logger.info(
            f"  Fa {det['fa']:.4f} ({det['fa_unit']}) | Fa_pixel {det['fa_pixel']:.4f} "
            f"(×10⁻⁶) | TP/FN/FP {det['tp']}/{det['fn']}/{det['fp']} | GT {det['num_gt']}"
        )
        self.logger.info(f"  结果已保存: {out_path}")
        self.logger.info("=" * 60)
        return det

    @torch.inference_mode()
    def _evaluate_test(self, epoch: int, stage: int) -> tuple:
        """no-val 协议（eval_on_test）：在 test 集上评估并记录全指标。

        返回 (test IoU, det_dict)；评估点追加到 self.test_eval_history。
        使用缓存 GT 连通域的快速计算器（与 MetricsCalculator 同口径，
        仅支持无面积/形状过滤协议），避免每轮重复做 GT 连通域分析。
        """
        gpu_metrics = self.cfg.get("eval", {}).get("gpu_pixel_metrics", False)
        if gpu_metrics and self.device.type != "cuda":
            raise RuntimeError("gpu_pixel_metrics requires CUDA")
        if self._test_target_cache is None:
            if gpu_metrics:
                self._test_batches = tuple(self.test_loader)
            batches = self.test_loader if self._test_batches is None else self._test_batches
            targets = torch.cat([b["mask"] for b in batches])
            self._test_target_cache = build_target_cache(targets)
            self.logger.info(
                f"[FAST-EVAL] 已构建 test GT 连通域缓存 "
                f"({len(self._test_target_cache.images)} 张，仅构建一次)"
            )
        self.model.eval()
        calculator = FastMetricsCalculator(self.cfg, self._test_target_cache)
        batches = self.test_loader if self._test_batches is None else self._test_batches
        for batch in batches:
            images = batch["image"].to(self.device, non_blocking=gpu_metrics)
            outputs = self.model(images)
            pred = outputs["pred"]
            calculator.update(pred if gpu_metrics else pred.cpu(), batch["mask"])

        det = calculator.compute()
        self.test_eval_history.append({
            "epoch": epoch + 1,
            "stage": stage,
            "iou": det["iou"],
            "niou": det["niou"],
            "pd": det["pd"],
            "f1": det.get("f1", 0.0),
            "fa": det["fa"],
            "fa_pixel": det["fa_pixel"],
            **{k: det[k] for k in ("fa_centroid", "fa_spkan") if k in det},
            "tp": det["tp"],
            "fn": det["fn"],
            "fp": det["fp"],
            "threshold": det["threshold"],
        })
        self.logger.info(
            f"[TEST-EVAL] Stage{stage} Epoch[{epoch + 1}] | IoU {det['iou']:.4f} | "
            f"nIoU {det['niou']:.4f} | Pd {det['pd']:.4f} | F1 {det.get('f1', 0.0):.4f} | "
            f"Fa {det['fa']:.4f} ({det['fa_unit']}) | TP/FN/FP {det['tp']}/{det['fn']}/{det['fp']} | "
            f"Fa_pixel {det['fa_pixel']:.4f} (×10⁻⁶) | GT {det['num_gt']} | th {det['threshold']}"
        )
        return det["iou"], det

    def _record_test_selection(self):
        """Persist test metrics and retain the highest-IoU checkpoints."""
        from .stage3_refinement import atomic_json

        row = dict(self.test_eval_history[-1])
        ranked = sorted([*self.test_top_checkpoints, row],
                        key=lambda entry: (-entry["iou"], entry["epoch"]))
        retained = ranked[:self.test_top_k]
        directory = self.dirs["checkpoints"]
        if row in retained:
            row["checkpoint"] = f"test_epoch{row['epoch']:03d}.pth"
            path = os.path.join(directory, row["checkpoint"])
            torch.save({
                "epoch": row["epoch"] - 1,
                "stage": row["stage"],
                "model_state_dict": self.model.state_dict(),
                "test_metrics": row,
                "cfg": self.cfg,
            }, path + ".tmp")
            os.replace(path + ".tmp", path)
            self.logger.info(f"[SAVE] Test IoU rank {retained.index(row) + 1}: {path}")
        path = os.path.join(self.dirs["exp"], "test_selection.json")
        atomic_json(path, {
            "metric_label": "test_set_selection",
            "parameters": count_parameters(self.model),
            "top_checkpoints": retained,
            "history": self.test_eval_history,
        })
        for displaced in ranked[self.test_top_k:]:
            if "checkpoint" in displaced:
                os.remove(os.path.join(directory, displaced["checkpoint"]))
        self.test_top_checkpoints = retained

    def _print_test_summary(self) -> None:
        """打印 eval_on_test 模式下所有 test 评估点汇总，标注 IoU 最高的 epoch。"""
        self.logger.info("\n" + "=" * 60)
        self.logger.info(f"[TEST-EVAL SUMMARY] 各评估点 test 指标（th={self.test_eval_history[0]['threshold']}）")
        self.logger.info("  epoch  stage    IoU    nIoU     Pd      F1      Fa  TP/FN/FP")
        best = max(self.test_eval_history, key=lambda r: r["iou"])
        for r in self.test_eval_history:
            marker = " *" if r["epoch"] == best["epoch"] else ""
            self.logger.info(
                f"  {r['epoch']:>5d}  {r['stage']:>5d}  {r['iou']:.4f}  {r['niou']:.4f}  "
                f"{r['pd']:.4f}  {r['f1']:.4f}  {r['fa']:.4f}  "
                f"{r['tp']}/{r['fn']}/{r['fp']}{marker}"
            )
        best_checkpoint = (self.test_top_checkpoints[0]["checkpoint"]
                           if self.test_top_checkpoints else "best_model.pth")
        self.logger.info(
            f"  BEST: epoch {best['epoch']} (IoU {best['iou']:.4f}, nIoU {best['niou']:.4f}, "
            f"Pd {best['pd']:.4f}, Fa {best['fa']:.4f}) → "
            f"{best_checkpoint}"
        )
        self.logger.info("=" * 60)

    # ================================================================
    # 坍缩监控
    # ================================================================

    def _check_collapse(self, outputs: dict, has_target: bool = True):
        """坍缩监控：目标分支输出消失（max(T)）、T̃·B̃不下降告警。

        Args:
            outputs: 模型输出 dict，含 T, B
            has_target: 本批次是否含 GT 目标像素。False 时跳过 max(T) 判据——
                        无目标的背景批次 T→0 是正确行为（tune3 实测：SIRST 训练集
                        含大量纯背景图，若对无目标批次也判 max(T)<1e-3，健康模型
                        也会被误报刷屏）。

        说明：原判据 mean(T)<1e-4 对稀疏小目标任务（IRST）不适——T 为稀疏强度场，
        均值天然 ~1e-5（如 2×2 目标 × 0.3 → 4×0.3/65536≈1.8e-5），健康模型也会触发
        误报。tune2 进一步确认 `mean(T)/mean(B)<1e-3` 同样误报（实测健康运行
        max(T)=0.06~0.07，但比值天然 ~1e-5~1e-6）。
        tune3 起判据演进为：
        **max(T) 消失（仅对含目标批次）**——真坍缩信号；tune3 实测确认 τ 初值
        1.0→0.1 后模型健康尺度 T 整体降 ~100 倍（τ=0.19、max(T)=0.35 仍健康），
        因此 1e-3 绝对阈值 + 含目标条件才是正确组合（无目标批次不再误报）。
        T̃·B̃ 判据为同质化告警，历史在阶段切换时清空（阶段内比较）。
        """
        T = outputs["T"]
        B = outputs["B"]
        eps = self.cfg["model"]["head"].get("eps", 1e-6)

        mean_T = T.mean().item()
        max_T = T.max().item()
        mean_B = B.mean().item()
        ratio_TB = mean_T / (mean_B + eps)
        T_tilde = T / (T + B + eps)
        B_tilde = B / (T + B + eps)
        decouple_val = (T_tilde * B_tilde).mean().item()

        self.collapse_history["mean_T"].append(mean_T)
        self.collapse_history["Ttilde_Btilde"].append(decouple_val)

        # 告警：目标分支输出消失（真坍缩信号；仅对含目标的批次判断）
        if has_target and max_T < 1e-3:
            self.logger.warning(
                f"[COLLAPSE WARN] 目标分支输出消失：max(T)={max_T:.2e}（批次含目标）。"
                f"目标分支可能坍缩，建议检查 λ_seg/λ_rec 平衡与训练信号。"
            )

        # 告警：T̃·B̃ 长期不下降（训练足够步后才检查，有冷却）
        min_steps = 500  # 训练初期不检查
        cooldown = 100   # 告警冷却步数
        history = self.collapse_history["Ttilde_Btilde"]

        if len(history) > min_steps and (len(history) % cooldown == 0):
            recent = history[-100:]
            past = history[:-100]
            if len(past) > 0:
                recent_avg = sum(recent) / len(recent)
                past_avg = sum(past) / len(past)
                # 只有 recent 显著高于 past（>5%）才告警
                if recent_avg > past_avg * 1.05:
                    self.logger.warning(
                        f"[COLLAPSE WARN] T̃·B̃ 长期不下降"
                        f"（recent={recent_avg:.4f}, history={past_avg:.4f}），"
                        f"双分支可能同质化，建议增大 λ_decouple。"
                    )

    # ================================================================
    # Checkpoint
    # ================================================================

    def _save_checkpoint(self, epoch: int, stage: int, is_best: bool = False,
                         val_record: dict = None, is_last: bool = False,
                         ckpt_prefix: str = None):
        """保存 checkpoint。

        Args:
            epoch: 全局 epoch
            stage: 当前阶段
            is_best: 是否为最佳模型（复制为 best_model.pth）
            val_record: best 时的验证指标快照（仅 is_best=True 时写入 state）
            is_last: 是否为训练末尾的 last checkpoint（保存为 last_model.pth）
            ckpt_prefix: 自定义 checkpoint 文件名前缀（如精修区间
                         "checkpoint_refine_epochN"）；缺省 =
                         "checkpoint_stage{stage}_epoch{epoch+1}"
        """
        state = {
            "epoch": epoch,
            "stage": stage,
            "global_step": self.global_step,
            "best_metric": self.best_metric,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "collapse_history": self.collapse_history,
            "cfg": self.cfg,
        }
        if val_record is not None:
            state["val_record"] = val_record
        if self.scheduler is not None:
            state["scheduler_state_dict"] = self.scheduler.state_dict()

        name = ckpt_prefix or f"checkpoint_stage{stage}_epoch{epoch+1}"
        save_path = os.path.join(self.dirs["checkpoints"], f"{name}.pth")
        save_checkpoint(state, save_path, is_best=is_best)
        self.logger.info(f"[SAVE] Checkpoint saved: {save_path} (best={is_best}, last={is_last})")
        if is_last:
            last_path = os.path.join(self.dirs["checkpoints"], "last_model.pth")
            torch.save(state, last_path)
            self.logger.info(f"[SAVE] Last model: {last_path}")

    def _setup_refine_optimizer(self, fr: dict, refine_epochs: int):
        """为末尾精修区间重建 fresh 优化器/调度器。

        build_optimizer 从 stage1.lr_* 读各参数组 base lr、build_scheduler 从
        train.lr_min* 读下限——精修需要独立的低 lr 计划，因此临时覆盖这些
        字段重建（fresh，不继承常规优化器/调度器状态），随后恢复配置原值。
        GroupedCosineScheduler 的 total_epochs 传精修轮数，cosine 在精修期内
        走满到下限（与手动精修实验 --resume+--start_stage 3 语义一致）。
        """
        train_cfg = self.cfg["train"]
        stage1 = train_cfg["stage1"]
        keys_base = ("lr_encoder", "lr_target", "lr_bg")
        keys_min = ("lr_min", "lr_min_target", "lr_min_bg",
                    "lr_min_mamba", "mamba_warmup_epochs")
        saved_base = {k: stage1.get(k) for k in keys_base}
        saved_min = {k: train_cfg.get(k) for k in keys_min}

        stage1["lr_encoder"] = fr.get("lr_encoder", 1e-5)
        stage1["lr_target"] = fr.get("lr_target", 1e-5)
        stage1["lr_bg"] = fr.get("lr_bg", 5e-5)
        train_cfg["lr_min"] = fr.get("lr_min", 1e-6)
        train_cfg["lr_min_target"] = fr.get("lr_min_target", 1e-6)
        train_cfg["lr_min_bg"] = fr.get("lr_min_bg", 5e-6)
        train_cfg["lr_min_mamba"] = fr.get("lr_min_mamba", 5e-6)
        train_cfg["mamba_warmup_epochs"] = fr.get("mamba_warmup_epochs", 0)

        self.optimizer = build_optimizer(self.model, self.cfg)
        self.scheduler = build_scheduler(self.optimizer, self.cfg, refine_epochs)
        self.mamba_warmup = self._build_mamba_warmup(total_epochs=refine_epochs)
        self.logger.info(
            f"[REFINE] fresh 优化器/调度器：{refine_epochs}ep cosine 走满, "
            f"target {stage1['lr_target']:.1e}→{train_cfg['lr_min_target']:.1e}, "
            f"bg {stage1['lr_bg']:.1e}→{train_cfg['lr_min_bg']:.1e}, "
            f"warmup={train_cfg['mamba_warmup_epochs']}"
        )

        for k, v in saved_base.items():
            if v is None:
                stage1.pop(k, None)
            else:
                stage1[k] = v
        for k, v in saved_min.items():
            if v is None:
                train_cfg.pop(k, None)
            else:
                train_cfg[k] = v

    def _run_final_refine(self):
        """末尾精修区间（train.final_refine.enabled=true 时，常规三阶段完成后自动触发）。

        协议（与用户确认的正式流程一致）：
        1. 常规三阶段照旧跑完（原学习率策略，val 选 best）；
        2. 加载常规阶段 val best（best_model.pth）作为精修起点，不接着最后一轮；
        3. 用独立的低 lr 余弦调度精修 final_refine.epochs 轮（full 损失 +
           SLS + 辅助监督，全解冻；fresh 优化器/调度器，cosine 走满到下限）；
        4. 精修各轮与常规 best 一起按 val IoU 竞争 best_model.pth——
           只有超过才替换（is_best 才覆盖），精修失败不会丢掉好模型；
        5. 选定后由 final_eval 统一评估 val/test，不在评估阶段挑起点/轮数/阈值。
        """
        fr = self.final_refine
        refine_epochs = max(1, int(fr.get("epochs", 30)))
        sel_mode = "val" if self.val_loader is not None else "test"
        self.logger.info("\n" + "=" * 60)
        self.logger.info(
            f"[REFINE] 末尾精修：{refine_epochs} 轮（加载常规 {sel_mode} best，"
            f"独立低 lr 调度；选模口径={sel_mode}）"
        )
        self.logger.info("=" * 60)

        # 1. 常规阶段结束，加载选模 best（best_model.pth）作为精修起点。
        best_path = os.path.join(self.dirs["checkpoints"], "best_model.pth")
        if not os.path.exists(best_path):
            self.logger.warning("[REFINE] 未找到 best_model.pth（常规阶段无选模竞争？），跳过精修")
            return
        ckpt = torch.load(best_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.logger.info(
            f"[REFINE] 起点=常规 {sel_mode} best（epoch {ckpt.get('epoch')}, "
            f"选模 IoU {self.best_metric:.4f}）；精修仅替换超过该分数的轮次"
        )

        # 2. 独立 fresh 优化器/调度器（低 lr 计划，cosine 在精修期内走满）。
        self._setup_refine_optimizer(fr, refine_epochs)
        self.scaler = GradScaler(enabled=self.use_amp)
        self.current_stage = 3
        if hasattr(self.model, "set_force_T_zero"):
            self.model.set_force_T_zero(False)
        if hasattr(self.model, "set_saliency_alpha_value"):
            self.model.set_saliency_alpha_value(0.0)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        # 3. 精修循环：每轮训练 + 验证 + best 竞争（原 best 兜底）。
        base_epoch = sum(self.stage_epochs.values())  # 常规总轮数，作为全局偏移
        for re in range(refine_epochs):
            epoch = base_epoch + re
            self.current_epoch = epoch
            # 显著性掩蔽 α 与手动精修实验一致：refine 内部 0..epochs-1 线性 warmup
            if hasattr(self.model, "set_saliency_alpha"):
                self.model.set_saliency_alpha(re)
            self._train_one_epoch(epoch, stage=3)
            if self.val_loader is not None:
                metric, det = self._validate(epoch, stage=3)
            else:
                metric, det = self._evaluate_test(epoch, stage=3)
            is_best = metric > self.best_metric + 1e-8
            if is_best:
                self.best_metric = metric
                self.best_val_record = {
                    "epoch": epoch + 1,
                    "stage": 3,
                    "mode": sel_mode,
                    "refine_epoch": re + 1,
                    "val_iou": det["iou"],
                    "val_niou": det["niou"],
                    "val_pd": det["pd"],
                    "val_fa": det["fa"],
                    "threshold": det["threshold"],
                }
            self._save_checkpoint(
                epoch, stage=3, is_best=is_best,
                val_record=self.best_val_record if is_best else None,
                ckpt_prefix=f"checkpoint_refine_epoch{re + 1}",
            )
            if self.scheduler is not None:
                self.scheduler.step()
            if self.mamba_warmup is not None:
                self.mamba_warmup.step()

        # 4. 精修结束：best_model.pth 已是常规 best 与精修各轮的胜者。
        self.logger.info("\n" + "=" * 60)
        self.logger.info(
            f"[REFINE] 完成：{refine_epochs} 轮。最终 best {sel_mode} IoU = {self.best_metric:.4f}"
        )
        if self.best_val_record is not None and self.best_val_record.get("refine_epoch"):
            self.logger.info(
                f"[REFINE] best 来自精修第 {self.best_val_record['refine_epoch']} 轮"
                f"（全局 epoch {self.best_val_record['epoch']}，替换了常规 best）"
            )
        else:
            self.logger.info(
                f"[REFINE] 精修未超过常规 best → best_model.pth 保留常规权重（兜底生效）"
            )

    def load_checkpoint(self, ckpt_path: str):
        """加载 checkpoint，恢复训练状态。

        Args:
            ckpt_path: checkpoint 路径
        """
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        state = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        if 'stage3_refinement' in state:
            if not self.stage3_refinement.get('enabled'):
                raise ValueError('Refinement checkpoint requires enabled Stage3 refinement')
            self._unfreeze_all()
            self.optimizer = build_optimizer(self.model, self.cfg)
            self.model.load_state_dict(state['model_state_dict'], strict=True)
            self.optimizer.load_state_dict(state['optimizer_state_dict'])
            self.scaler.load_state_dict(state['scaler_state_dict'])
            self.current_epoch, self.current_stage = state['epoch'], 3
            self.global_step = state['global_step']
            self.best_metric, self.best_val_record = state['best_metric'], state['val_record']
            self._stage3_refinement_resume = state['stage3_refinement']
            self.scheduler = self.mamba_warmup = None
            return

        # 1. 先恢复 stage 和冻结策略（重建优化器参数组）
        saved_stage = state.get("stage", 0)
        if saved_stage in [1, 2, 3]:
            self._set_stage(saved_stage)

        # 2. 加载模型参数
        self.model.load_state_dict(state["model_state_dict"])

        # 3. 加载优化器（此时参数组已与保存时一致）
        self.optimizer.load_state_dict(state["optimizer_state_dict"])

        # 4. 加载 scaler 和 scheduler
        self.scaler.load_state_dict(state["scaler_state_dict"])
        if "scheduler_state_dict" in state and self.scheduler is not None:
            self.scheduler.load_state_dict(state["scheduler_state_dict"])

        # 5. 恢复训练状态
        self.current_epoch = state.get("epoch", 0)
        self.current_stage = state.get("stage", 0)
        self.global_step = state.get("global_step", 0)
        self.best_metric = state.get("best_metric", 0.0)
        self.best_val_record = state.get("val_record")
        self.collapse_history = state.get("collapse_history", {"mean_T": [], "Ttilde_Btilde": []})

        self.logger.info(
            f"[LOAD] Checkpoint loaded: epoch={self.current_epoch}, "
            f"stage={self.current_stage}, best_metric={self.best_metric:.4f}"
        )
