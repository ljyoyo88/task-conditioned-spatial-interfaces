"""Exploratory R extension: five S/low, then five SG/none. Preview by default."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def validate_plan(plan):
    expected=[('S','low',f'test_low_{i:02d}') for i in range(1,6)]
    expected += [('SG','none',f'test_none_{i:02d}') for i in range(1,6)]
    rows=plan.get('trials',[])
    if (plan.get('batch')!='R_extension_1101' or plan.get('execution_ready') is not True
        or [(r['arm'],r['condition'],r['placement']) for r in rows]!=expected
        or [r['trial_id'] for r in rows]!=[f'trial_{i:03d}' for i in range(1,11)]):
        raise ValueError('Only the declared five S/low then five SG/none trials are permitted; no S/high')

def verify():
    manifest=read(HERE/'extension_manifest.json')
    for name,digest in manifest['files'].items():
        if sha(HERE/name)!=digest:raise ValueError('Frozen extension changed: '+name)
    plan=read(HERE/'plan_extension.json');validate_plan(plan)
    if plan['frozen_code']!=str(HERE):raise ValueError('Wrong frozen extension directory')
    for path,digest in manifest['bindings'].items():
        if sha(path)!=digest:raise ValueError('Bound input changed: '+path)
    return plan,manifest

def active_runs():
    found=[]
    for path in Path('/proc').glob('[0-9]*'):
        try:
            if int(path.name)==os.getpid() or path.stat().st_uid!=os.getuid():continue
            args=(path/'cmdline').read_bytes().decode(errors='replace').split('\0')
            names={Path(a).name for a in args if a}
            if '--go' in args and (names & {'run_batch_r.py','run_retrieval_extension.py'}
                or any(n.startswith('retry_trial_') and n.endswith('.py') for n in names)):
                found.append(int(path.name))
        except (OSError,ValueError):pass
    return found

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=('verify','prepare','status','run'))
    ap.add_argument('selection',nargs='?',default='next')
    ap.add_argument('--go',action='store_true')
    args=ap.parse_args()
    if args.go and args.action!='run':ap.error('--go only applies to run')
    plan,manifest=verify();root=Path(plan['output_root'])
    if args.action=='verify':
        print(json.dumps({'verified':True,'code_sha256':manifest['code_sha256'],
            'frozen_code':str(HERE),'output_root':str(root),'robot_constructed':False},indent=2));return
    if args.action=='prepare':
        root.mkdir(parents=True,exist_ok=False)
        (root/'plan.json').write_bytes((HERE/'plan_extension.json').read_bytes())
        print('Prepared ten additional exploratory trials; no hardware:',root);return
    if sha(root/'plan.json')!=sha(HERE/'plan_extension.json'):raise ValueError('Evaluation plan changed')
    from run_batch_r import next_trial
    done,pending=next_trial(plan)
    if args.action=='status':
        print(json.dumps({'completed':done,'next':pending},indent=2));return
    if pending is None:raise ValueError('All extension trials attempted; no automatic retries')
    alias=pending['arm'].lower()+'_'+pending['placement'].removeprefix('test_')
    if args.selection not in ('next',pending['trial_id'],alias):raise ValueError('Next is '+alias)
    out=root/pending['trial_id']
    print(json.dumps({'planned':pending,'output':str(out),'go':args.go,'fresh_perception':True,
        'no_spatial_transform':True,'all_36_candidates':True,'wait_before_normal_shutdown':True},indent=2),flush=True)
    if not args.go:return
    if not sys.stdin.isatty():raise ValueError('Interactive terminal required')
    active=active_runs()
    if active:raise RuntimeError('Another R process is active; finish it first: '+str(active))
    os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
    from real_bc.retrieval_replay import execute_live
    execution={**plan,'execution_release':str(HERE),'execution_code_sha256':manifest['code_sha256']}
    result=execute_live(execution,pending,out)
    print(json.dumps({k:result.get(k) for k in ('trial_id','arm','condition','outcome',
        'selected_episode','selected_condition','nearest_distance','commands','stop_reason')},indent=2))

if __name__=='__main__':main()
