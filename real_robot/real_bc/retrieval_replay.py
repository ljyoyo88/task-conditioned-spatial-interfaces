"""Exploratory batch R: SG geometry retrieval and unretargeted source replay."""
from pathlib import Path
from types import SimpleNamespace
import json
import time

import numpy as np
import torch

from .config import TrainConfig
from .deploy_bc import EnterAbort, initialize_scene, prompt_outcome
from .io_utils import read_json, write_json, file_sha256
from .lab_interfaces import CommandBackend, load_live_robot
from .nearest_demo import NearestDemoIndex, RULE
from .nearest_replay_adapter import ReplayAdapter, ReplayStopped, run_lab_replay
from .retrieval_preflight import source_trajectory, check_trajectory
from .perception_gate import acquire_qualified_scene, bind_reference, PerceptionFailed
from .perception_prep import PerceptionProcessor, review_overlays
from .placement_boxes import load_placement_box, rerun_target
from .release_shadow import ReleaseShadow
from .trial_metrics import initial_metrics, initialization_failure_metrics, annotate_trial
from .z_floor import ZFloorGuard


EXTENSION_BATCH = 'R_extension_1101'


def validate_execution(plan, planned):
    if plan.get('execution_ready') is not True:
        raise RuntimeError('Only declared ready retrieval plans may execute')
    if plan.get('batch') == 'R' and planned['arm'] == 'SG':
        return
    if (plan.get('batch') == EXTENSION_BATCH
            and (planned['arm'], planned['condition']) in (('S','low'),('SG','none'))
            and planned in plan.get('trials', [])):
        return
    raise RuntimeError('Retrieval permits only original R SG or declared extension S/low and SG/none; S/high is disabled')


def tight_box_for_scene(plan, row):
    if file_sha256(plan['placement_boxes']) != plan['placement_boxes_sha256']:
        raise ValueError('Predeclared tight boxes changed')
    boxes = read_json(plan['placement_boxes'])
    if row['condition'] == 'none' and str(row['placement']) not in boxes['placements']:
        return None
    return load_placement_box(plan['placement_boxes'], row['placement'], plan['boxes'])


def qualified_scene(context, plan, row, output, reference, *, prompt=input):
    """Same A initialize/gate/review/default->tight functions and frozen inputs."""
    config = read_json(plan['interfaces'])
    tight = tight_box_for_scene(plan, row)
    with CommandBackend(config) as backend:
        processor = PerceptionProcessor(backend)
        fallback = {'source': None}

        def acquire(directory):
            if fallback['source'] is not None:
                return rerun_target(fallback['source'], processor, tight, directory, row['condition'],
                                    context.vertices, context.config.obstacle_bump_threshold_m)
            p = initialize_scene(context, backend, processor, read_json(plan['boxes']),
                                 plan['target_mesh'], plan['obstacle_mesh'], directory,
                                 row['condition'], prompt=prompt)
            p['box_source'] = 'default'
            p['frames']['target']['box_source'] = 'default'
            write_json(directory/'perception.json', p)
            return p

        def review(p, verdict):
            print('Pose gate:', 'PASS' if verdict['passed'] else 'FAIL', '; '.join(verdict['reasons']))
            for frame in p['frames'].values():
                for kind, path in review_overlays(frame):
                    print('Review', p.get('box_source', 'default'), kind, path)
            return prompt('Accept SAM/FP overlays [y]; n rejects (default -> predeclared tight box): ').strip().lower() == 'y'

        def activate(p):
            if tight is None or p.get('box_source') == 'placement_tight':
                return False
            fallback['source'] = p
            return True

        return acquire_qualified_scene(acquire, reference, output, row['condition'],
                                       review=review, activate_fallback=activate)


def execute_live(plan, planned, output, *, prompt=input):
    """Launcher calls only after explicit --go; construct hardware after gates."""
    validate_execution(plan, planned)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    checkpoint = torch.load(plan['checkpoint'], map_location='cpu', weights_only=True)
    index = NearestDemoIndex(checkpoint, plan['data_root'])
    guard = ZFloorGuard.from_checkpoint(checkpoint, margin_mm=5, grasp_floor_enabled=False)
    reference = bind_reference(plan['perception_gate'], plan['checkpoint'], checkpoint)
    context = SimpleNamespace(checkpoint=checkpoint, config=TrainConfig(**checkpoint['config']),
                              vertices=np.asarray(checkpoint['obstacle_vertices_m']))
    shadow = ReleaseShadow(read_json(plan['release_shadow_calibration']), guard.fk)
    output.mkdir(parents=True, exist_ok=False)
    row = {**planned, 'run_id':output.parent.name, 'baseline':RULE, 'exploratory':True,
           'decision_timing':plan.get('decision_timing','after batch A'), 'dry_run':False, 'status':'initializing', 'outcome':None,
           'commands':0, 'normalization_checkpoint':plan['checkpoint'], 'model_inference':False,
           'checkpoint_common_start_state':checkpoint['common_start_state'], 'fps':checkpoint['control_hz'],
           'batch':plan['batch'],'trajectory_translation_applied':False,'trajectory_rotation_applied':False,
           'obstacle_crossing_no_contact':None,
           'execution_release':plan.get('execution_release'),
           'execution_code_sha256':plan.get('execution_code_sha256'),
           'wait_before_normal_shutdown':True,
           'selected_episode':None,'selected_condition':None,'nearest_distance':None,
           'target_position_difference_mm':None,'target_position_distance_mm':None,
           'slow':1, 'abort_rad':.25, 'max_dq':.05, 'max_dg':.005,
           'temporal_ensemble':False, 'z_floor':True, 'floor_margin_mm':5, 'grasp_z_floor':False,
           'release_stop':False, 'release_shadow':True, 'perception_gate_reference_sha256':file_sha256(plan['perception_gate']),
           'placement_boxes_sha256':plan['placement_boxes_sha256'], 'started_at_unix_s':time.time(),
           **initial_metrics(planned['condition'])}
    write_json(output/'trial.json', row)
    adapter = None
    try:
        perception, history = qualified_scene(context, plan, planned, output, reference, prompt=prompt)
        row.update(perception_gate_passed=True, perception_attempts_count=len(history['attempts']),
                   perception_retry_count=history['retry_count'], perception_accepted_attempt=history['accepted_attempt'],
                   box_source=perception.get('box_source','default'))
        selected = index.select(perception, planned['condition'], planned['arm'])
        mean=np.asarray(checkpoint['normalization']['target']['mean'][:3])
        std=np.asarray(checkpoint['normalization']['target']['std'][:3])
        target_current=np.asarray(selected['query_vector'][:3])*std+mean
        target_demo=np.asarray(selected['selected_vector'][:3])*std+mean
        delta=target_current-target_demo
        selected.update(target_position_frame='camera',target_position_difference_sign='current minus selected demo',
            current_target_position_m=target_current.tolist(),selected_target_position_m=target_demo.tolist(),
            target_position_difference_m=delta.tolist(),target_position_difference_mm=(delta*1000).tolist(),
            target_position_distance_mm=float(np.linalg.norm(delta)*1000),trajectory_translation_applied=False)
        write_json(output/'nearest_demo.json', selected)
        trajectory, trajectory_info = source_trajectory(selected)
        episode=Path(selected['episode_path'])
        row.update(selected_episode=selected['episode'], selected_condition=selected['selected_condition'],
                   nearest_distance=selected['distance'], trajectory=trajectory_info,
                   target_position_frame='camera',target_position_difference_mm=selected['target_position_difference_mm'],
                   target_position_distance_mm=selected['target_position_distance_mm'],
                   lab_replay_sha256=file_sha256(plan['replay_demo']))
        preflight=check_trajectory(selected,checkpoint,plan['replay_demo'],
                                  read_json(plan['interfaces'])['piper_safety_path'],fk=guard.fk)
        write_json(output/'trajectory_preflight.json',preflight)
        row['trajectory_preflight']=preflight
        write_json(output/'trial.json', row)
        if not preflight['passed']:
            row['initialization_failure_kind']='trajectory_preflight_failed'
            raise RuntimeError('trajectory_preflight_failed; robot was not constructed; '+str(preflight['error']))
        print(json.dumps({'variant':planned['arm'], 'selected_episode':selected['episode'],
                          'selected_condition':selected['selected_condition'], 'distance':selected['distance'],
                          'target_position_difference_mm':selected['target_position_difference_mm'],
                          'target_position_distance_mm':selected['target_position_distance_mm'],
                          'start_action':trajectory[0].tolist(), 'trajectory':trajectory_info}, indent=2))
        print('Selection is fixed by geometry; do not substitute another demonstration based on its condition or expected outcome.')
        if prompt('Confirm scene and allow motion [y]: ').strip().lower() != 'y':
            raise InterruptedError('Scene not confirmed; robot was not constructed')
        robot, safety = load_live_robot(read_json(plan['interfaces']))
        with (output/'control.jsonl').open('x') as stream:
            def record(event):
                stream.write(json.dumps({'monotonic_s':time.monotonic(),'unix_s':time.time(),**event}, allow_nan=False)+'\n')
                stream.flush()
            adapter = ReplayAdapter(robot, safety, trajectory[0], trajectory,
                                    0, checkpoint['control_hz'], guard,
                                    record=record, abort=EnterAbort(), shadow=shadow,
                                    start_kind='selected_episode_action0', park_prompt=prompt)
            row['status']='running'; write_json(output/'trial.json',row)
            run_lab_replay(plan['replay_demo'], episode, adapter, prompt=prompt)
    except (Exception, KeyboardInterrupt, SystemExit) as exc:
        row['error']=type(exc).__name__+': '+str(exc)
        if adapter is None:
            row.update(outcome='perception_failed' if isinstance(exc,PerceptionFailed) else 'initialization_failed',
                       stop_reason=row['error'], **initialization_failure_metrics(planned['condition']))
        elif isinstance(exc,ReplayStopped) and adapter.stop_reason=='operator_finished':
            row['stop_reason']=adapter.stop_reason
        else:
            row.update(outcome='aborted',stop_reason=adapter.stop_reason or row['error'])
    finally:
        history_path=output/'perception_attempts.json'
        if history_path.exists():
            history=read_json(history_path)
            row.update(perception_gate_passed=history['passed'],perception_attempts_count=len(history['attempts']),
                       perception_retry_count=history['retry_count'],perception_accepted_attempt=history['accepted_attempt'])
        if adapter:
            row.update(commands=adapter.index, demo_commands=max(0,adapter.index-adapter.alignment_frames),
                       z_floor_triggers=adapter.floor_triggers, exit_shutdown=adapter.safety.exit_report,
                       exit_wait=adapter.exit_wait_report,
                       release_shadow_first_event=shadow.first_event, release_shadow_error=shadow.error,
                       stop_reason=row.get('stop_reason') or adapter.stop_reason)
            if not adapter.exit_attempted or not (adapter.safety.exit_report or {}).get('completed'):
                row.update(outcome='aborted',shutdown_error='Exit was not confirmed complete')
        row['status']='complete' if row['outcome'] else 'awaiting_outcome'
        write_json(output/'trial.json',row)
    if row['outcome'] is None:
        try:
            row['outcome']=prompt_outcome()
        except (KeyboardInterrupt,EOFError):
            row['annotation_interrupted']=True
            write_json(output/'trial.json',row)
            return row
    row['status']='complete'; write_json(output/'trial.json',row)
    annotate_trial(row,output/'trial.json',prompt=prompt)
    if adapter and adapter.index:
        # Preserve the revised H1 definition independently of the legacy label.
        for key,message in [('grasp_success','Object lifted from its original support'),
                            ('obstacle_crossing_no_contact','Lifted and carried past obstacle AND no obstacle contact throughout the task'),
                            ('placed_in_frame','Resting carton bottom center inside green tape inner boundary (lying down counts)')]:
            if key == 'obstacle_crossing_no_contact' and planned['condition'] == 'none':
                row[key] = None
                write_json(output/'trial.json',row)
                continue
            while True:
                try: answer=prompt(message+' [y/n/u]: ').strip().lower()
                except (EOFError,KeyboardInterrupt):
                    row['annotation_interrupted']=True;write_json(output/'trial.json',row);return row
                if answer in ('y','n','u'):
                    row[key]={'y':True,'n':False,'u':None}[answer];break
            write_json(output/'trial.json',row)
        try: row['notes']=prompt('Final carton orientation and notes: ').strip()
        except (EOFError,KeyboardInterrupt): row['annotation_interrupted']=True
        write_json(output/'trial.json',row)
    return row
