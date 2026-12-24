#!/usr/bin/env python3
"""NUDT-SIRST training and preflight. Default mode is read-only status."""
import argparse,csv,fcntl,json,os,subprocess,sys,time,traceback
from pathlib import Path
from common import ROOT,atomic_json,digest,code_hash
from prepare import prepare


def run_command(command,log):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a',buffering=1) as f:
        f.write('\nCOMMAND '+json.dumps(command)+'\n')
        return subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=False).returncode


def summarize(output,manifest):
    rows=[]
    for entry in manifest['entries']:
        result=output/'runs'/entry['id']/'result.json'
        row={'id':entry['id'],'dataset':entry['dataset'],'group':entry['group'],'seed':42,'status':'pending'}
        if result.exists():
            r=json.loads(result.read_text());row.update(status=r['status'],best_epoch=r['best']['epoch'],parameters=r['parameters'],training_seconds=r['training_seconds'])
            row.update({k:r.get('efficiency',{}).get(k) for k in ('latency_median_ms','latency_p95_ms','fps','peak_allocated_mb')})
            row.update({k:r['test_set'].get(k) for k in ('iou','niou','pd','f1','fa','fa_pixel','tp','fp','fn')})
        elif (output/'failures'/f"{entry['id']}.json").exists(): row['status']='failed'
        rows.append(row)
    baselines={r['dataset']:r['iou'] for r in rows if r['group']=='B0' and r['status']=='completed'}
    for r in rows:
        if r['status']=='completed' and r['dataset'] in baselines: r['delta_iou_pp']=100*(r['iou']-baselines[r['dataset']])
    atomic_json(output/'summary.json',rows)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    tmp=output/'summary.csv.tmp'
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    os.replace(tmp,output/'summary.csv')
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['status','prepare','preflight','run'],default='status')
    p.add_argument('--output',type=Path,default=(ROOT/'outputs/300'))
    p.add_argument('--mask-policy',choices=['baseline-off','baseline-on'])
    p.add_argument('--sirst-root');p.add_argument('--irstd-root')
    a=p.parse_args();output=a.output.resolve()
    if a.mode=='status':
        f=output/'manifest.json'
        if not f.exists(): print('Not prepared. No training started.');return 0
        manifest=json.loads(f.read_text());print(json.dumps(summarize(output,manifest),indent=2));return 0
    if not a.mask_policy:
        policy=ROOT/'policy.json'
        if policy.exists(): a.mask_policy=json.loads(policy.read_text())['mask_policy']
        else: p.error('Mask policy needs user decision; supply --mask-policy after approval of baseline-off/B4 enabled or baseline-on/B4 disabled')
    output.mkdir(parents=True,exist_ok=True)
    with (output/'suite.lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise SystemExit('Another suite already owns this output directory')
        if (output/'manifest.json').exists():
            old=json.loads((output/'manifest.json').read_text())
            if old['code_sha256']!=code_hash() or old['mask_policy']!=a.mask_policy:
                raise SystemExit('Code/policy changed. Use a new --output; existing results are preserved.')
            manifest=old
        else: manifest=prepare(output,a.mask_policy,a.sirst_root,a.irstd_root)
        for entry in manifest['entries']:
            if digest(entry['config'])!=entry['config_sha256']:
                raise SystemExit('Locked config changed: '+entry['id'])
        if a.mode=='prepare': print(f'Prepared {len(manifest["entries"])} configs. No training.');return 0
        # Audit model and data first, before the first optimizer step.
        for entry in manifest['entries']:
            report=output/'preflight'/(entry['id']+'.json')
            fingerprint=digest(entry['config'])
            if report.exists():
                saved=json.loads(report.read_text())
                if saved.get('config_sha256')==fingerprint and saved.get('code_sha256')==manifest['code_sha256']: continue
            rc=run_command([sys.executable,'-u',str(ROOT/'worker.py'),'--mode','preflight','--config',entry['config'],'--report',str(report)],output/'logs'/(entry['id']+'.preflight.log'))
            if rc: raise SystemExit(f'Preflight failed for {entry["id"]}, see logs. No training jobs started by this invocation.')
            saved=json.loads(report.read_text());saved.update(config_sha256=fingerprint,code_sha256=manifest['code_sha256']);atomic_json(report,saved)
            print('PREFLIGHT PASSED',entry['id'],flush=True)
        if a.mode=='preflight': print('All configured checks passed. Optimizer steps: 0.');return 0
        failures=[]
        for index,entry in enumerate(manifest['entries'],1):
            exp=output/'runs'/entry['id'];result=exp/'result.json'
            if result.exists():
                r=json.loads(result.read_text())
                if r.get('status')=='completed' and r.get('config_sha256')==digest(entry['config']) and Path(r['checkpoint']).exists() and r['checkpoint_sha256']==digest(r['checkpoint']):
                    print('SKIP completed',entry['id'],flush=True);continue
                raise SystemExit(f'Invalid completed result {result}; preserve and inspect before rerunning')
            # No misleading weights-only resume: interrupted jobs restart in a clean directory.
            if exp.exists():
                archive=output/'interrupted';archive.mkdir(exist_ok=True)
                exp.rename(archive/(entry['id']+'_'+str(time.time_ns())))
            atomic_json(output/'status.json',{'status':'running','index':index,'total':len(manifest['entries']),'current':entry['id'],'pid':os.getpid()})
            print(f'[{index}/{len(manifest["entries"])}] START {entry["id"]}',flush=True)
            rc=run_command([sys.executable,'-u',str(ROOT/'worker.py'),'--mode','train','--config',entry['config']],output/'logs'/(entry['id']+'.train.log'))
            if rc or not result.exists():
                failures.append(entry['id']);atomic_json(output/'failures'/(entry['id']+'.json'),{'exit_code':rc,'time':time.time(),'log':str(output/'logs'/(entry['id']+'.train.log'))})
            else: (output/'failures'/(entry['id']+'.json')).unlink(missing_ok=True)
            summarize(output,manifest)
        rows=summarize(output,manifest)
        status='completed' if all(r['status']=='completed' for r in rows) else 'completed_with_failures'
        atomic_json(output/'status.json',{'status':status,'failed':failures,'completed':sum(r['status']=='completed' for r in rows),'total':len(manifest['entries'])})
        print(status,'summary:',output/'summary.csv',flush=True)
        return 1 if failures else 0

if __name__=='__main__': sys.exit(main())
