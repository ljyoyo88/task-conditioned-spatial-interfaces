"""Batch R: SG-only nearest-demo replay. Preview unless --go is explicit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent


def read(path):return json.loads(Path(path).read_text())


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify():
    manifest=read(HERE/'release_manifest.json')
    for name,digest in manifest['files'].items():
        if sha(HERE/name)!=digest:raise ValueError('Frozen R file changed: '+name)
    plan=read(HERE/'plan_R.json')
    if (plan['batch']!='R' or plan['frozen_code']!=manifest.get('plan_frozen_code',str(HERE))
            or manifest.get('frozen_code',str(HERE))!=str(HERE)):
        raise ValueError('Wrong batch or deployment directory')
    if len(plan['trials'])!=10 or any(r['arm']!='SG' for r in plan['trials']):
        raise ValueError('Batch R must be 10 SG-only trials')
    for path,digest in plan['bindings'].items():
        if sha(path)!=digest:raise ValueError('Bound laboratory input changed: '+path)
    for path,digest in manifest.get('execution_bindings',{}).items():
        if sha(path)!=digest:raise ValueError('Bound execution input changed: '+path)
    return plan,manifest


def next_trial(plan):
    root=Path(plan['output_root']);done=[];pending=None
    for row in plan['trials']:
        path=root/row['trial_id']
        if path.exists():
            if pending is not None:
                raise ValueError('Trial order has a gap; preserve records and inspect')
            trial=path/'trial.json'
            if not trial.is_file():raise ValueError('Incomplete directory; preserve and inspect: '+str(path))
            rec=read(trial)
            if rec.get('status')!='complete' or not rec.get('outcome'):
                raise ValueError('Incomplete annotation; preserve and inspect: '+str(path))
            done.append(dict(trial_id=row['trial_id'],placement=row['placement'],outcome=rec['outcome'],
                selected_episode=rec.get('selected_episode'),commands=rec.get('commands',0),
                target_position_distance_mm=rec.get('target_position_distance_mm')))
        elif pending is None:pending=row
    return done,pending


def audit(plan,output):
    # No live factory or perception path is called. CPU math and fake CAN only.
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    from real_bc.nearest_demo import NearestDemoIndex
    from real_bc.retrieval_preflight import check_trajectory
    torch.set_num_threads(1)
    c=torch.load(plan['checkpoint'],map_location='cpu',weights_only=True)
    index=NearestDemoIndex(c,plan['data_root'])
    safety=read(plan['interfaces'])['piper_safety_path']
    results=[]
    for ep in index.episodes:
        selection={'episode':ep['episode'],'episode_path':ep['path'],'source_sha256':ep['binding']['sha256']}
        result=check_trajectory(selection,c,plan['replay_demo'],safety)
        results.append(result)
        print(ep['episode'],'PASS' if result['passed'] else 'REJECT',result['error'],flush=True)
    data={'batch':'R','hardware_constructed':False,'gpu_used':False,'results':results,
          'passed':sum(r['passed'] for r in results),'n':len(results)}
    with Path(output).open('x') as stream:json.dump(data,stream,indent=2);stream.write('\n')
    print(json.dumps({'passed':data['passed'],'n':data['n'],'saved':str(output)}))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=('verify','prepare','status','run','audit'))
    ap.add_argument('selection',nargs='?',default='next')
    ap.add_argument('--go',action='store_true')
    ap.add_argument('--audit-out',type=Path)
    args=ap.parse_args()
    if args.go and args.action!='run':ap.error('--go only applies to run')
    plan,manifest=verify();root=Path(plan['output_root'])
    if args.action=='verify':
        print(json.dumps({'verified':True,'batch':'R','code_sha256':manifest['code_sha256'],
            'frozen_code':str(HERE),'output_root':str(root),'robot_constructed':False},indent=2));return
    if args.action=='prepare':
        root.mkdir(parents=True,exist_ok=False)
        (root/'plan.json').write_bytes((HERE/'plan_R.json').read_bytes())
        print('Prepared 10 SG-only trials; no robot/camera/GPU started:',root);return
    if args.action=='audit':
        if args.audit_out is None:ap.error('audit requires a NEW --audit-out path')
        if args.audit_out.exists():raise FileExistsError(args.audit_out)
        audit(plan,args.audit_out);return
    if not (root/'plan.json').is_file() or sha(root/'plan.json')!=sha(HERE/'plan_R.json'):
        raise ValueError('Evaluation plan missing/changed; run prepare once')
    done,pending=next_trial(plan)
    if args.action=='status':
        print(json.dumps({'batch':'R','completed':done,'next':pending},indent=2));return
    if pending is None:raise ValueError('All R trials have been attempted; no automatic retries')
    allowed=('next',pending['trial_id'],pending['placement'],pending['placement'].removeprefix('test_'))
    if args.selection not in allowed:raise ValueError('Next planned placement: '+pending['placement'])
    out=root/pending['trial_id']
    print(json.dumps({'planned':pending,'output':str(out),'go':args.go,'fresh_perception':True,
        'candidate_count':36,'translation':False,'source_column':'derived follower action',
        'preflight_before_robot':True},indent=2),flush=True)
    if not args.go:
        print('Preview only: no capture, robot or GPU. Add --go to attempt this one trial.');return
    if not sys.stdin.isatty():raise ValueError('Interactive terminal required; do not pipe stdin')
    os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
    from real_bc.retrieval_replay import execute_live
    execution_plan={**plan,'execution_release':str(HERE),
                    'execution_code_sha256':manifest['code_sha256']}
    result=execute_live(execution_plan,pending,out)
    print(json.dumps({k:result.get(k) for k in ('trial_id','outcome','selected_episode',
        'selected_condition','nearest_distance','target_position_difference_mm',
        'target_position_distance_mm','commands','stop_reason')},indent=2))


if __name__=='__main__':main()
