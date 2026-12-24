"""日志工具：控制台日志 + TensorBoard。"""

import os
import sys
import logging
from datetime import datetime

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False


def setup_logger(log_dir: str, name: str = "train") -> logging.Logger:
    """设置日志记录器，同时输出到控制台和文件。

    Args:
        log_dir: 日志保存目录
        name: logger 名称

    Returns:
        配置好的 logger
    """
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    # 控制台输出
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # 文件输出
    log_file = os.path.join(log_dir, f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


class TensorBoardLogger:
    """TensorBoard 日志封装。"""

    def __init__(self, log_dir: str):
        if TENSORBOARD_AVAILABLE:
            self.writer = SummaryWriter(log_dir=log_dir)
        else:
            self.writer = None
            print("[WARN] tensorboard not installed, skipping TB logging.")

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        if self.writer is not None:
            self.writer.add_scalar(tag, value, step)

    def log_image(self, tag: str, img_tensor, step: int) -> None:
        if self.writer is not None:
            self.writer.add_image(tag, img_tensor, step)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
