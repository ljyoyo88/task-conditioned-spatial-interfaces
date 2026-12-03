"""Collect scripted-teacher demonstrations on the selected pool (CPU, no rendering).

Every training cell gets the nominal PortalTeacher attempt and, only if needed, the
declared -2 mm / +2 mm grasp-height retries; collection stops at the first clean success.
Donor cells (separate splits whose scene geometry feeds SGshuffle) get one nominal attempt.
Validation/test cells never receive teacher attempts.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import multiprocessing
from pathlib import Path

from ..common import canonical, read_json, seed_for, write_json
from ..scene.layouts import OBJECTS
from ..scene.runtime import BarrierRuntime, SubstepMonitor, identity, raw_proprio
from ..scene.teacher import PortalTeacher
from ..scoring.base import advance
from ..scoring.events import PlacementScorer
from ..scoring.measurements import Measurements
from .contract import summarize_coverage
from .materialize import load_configs
from .pool import plan

COLLECT_SPLITS = ('train', 'validation_donor', 'test_donor')


class Recorder:
    """Synchronized T actions and T+1 observations; evaluator-only data kept separate."""

    def __init__(self, directory, runtime, metadata):
        import h5py
        self.directory, self.runtime = Path(directory), runtime
        self.directory.mkdir(parents=True, exist_ok=False)
        self.h5 = h5py.File(self.directory/'trajectory.h5', 'w')
        self.frames = (self.directory/'evaluator.jsonl').open('w')
        self.h5.attrs['schema'] = 'rank1_development_trajectory_v1'
        self.h5.attrs['metadata_evaluator_only'] = canonical(metadata)
        self.h5.attrs['alignment'] = 'observations[t] precede actions[t]; T actions and T+1 observations'
        self.h5.attrs['object_order_evaluator_only'] = json.dumps(OBJECTS)
        self.h5.attrs['sim_state_format'] = 'robosuite time/qpos/qvel; replay from initial reset, not arbitrary intermediate checkpoints'
        self.datasets = {}

    def append(self, name, value):
        a = self.runtime.np.asarray(value)
        if name not in self.datasets:
            group, _, key = name.rpartition('/')
            parent = self.h5.require_group(group) if group else self.h5
            self.datasets[name] = parent.create_dataset(key, shape=(0, *a.shape), maxshape=(None, *a.shape),
                                                       chunks=(1, *a.shape), dtype=a.dtype,
                                                       compression='gzip', compression_opts=4)
        d = self.datasets[name]
        d.resize(d.shape[0]+1, axis=0)
        d[-1] = a

    def observation(self, step, frame, measurements, phase=None):
        r = self.runtime
        self.append('observations/raw_proprio', raw_proprio(r))
        if r.render:
            for key in ('agentview_image', 'robot0_eye_in_hand_image'):
                self.append('observations/'+key, r.obs[key])
        self.append('evaluator/sim_state', r.state())
        self.append('evaluator/time', r.np.array(r.env.sim.data.time))
        self.append('evaluator/object_poses', r.np.array([o['root_world_position'] +
                    r.np.array(o['world_rotation']).reshape(-1).tolist() for o in measurements.poses().values()]))
        row = {'step': step, 'phase_of_previous_action': phase, 'identity': identity(r), 'measurements': frame}
        self.frames.write(canonical(row)+'\n')

    def action(self, value):
        self.append('actions', value)

    def close(self):
        self.frames.close()
        self.h5.close()


def eligible_cells(selection):
    """Cells that receive teacher attempts, in a fixed order."""
    return sorted((e for e in selection['instruction_episodes'] if e['split'] in COLLECT_SPLITS),
                  key=lambda e: (COLLECT_SPLITS.index(e['split']), e['family_id'], e['state_id'], e['pair_order']))


def recipe(config, teacher, target, attempt):
    """Teacher configuration of one attempt: the declared grasp-height offset for this retry."""
    delta = config['coverage']['attempt_order'][attempt]['grasp_z_delta_m']
    result = deepcopy(teacher)
    result['grasp_root_z_offset_m'][target] += delta
    return result, delta


def run_attempt(pool, out, config, configs, seeds, cell, state, attempt):
    """Run one teacher attempt from a saved pool state; record it under ``out``; return its summary."""
    pool = Path(pool)
    target = cell['target_scorer_only']
    teacher_config, delta = recipe(config, configs['teacher'], target, attempt)
    directory = Path(out)/'cells'/cell['episode_id']/f'attempt_{attempt:02d}'
    metadata = {**cell, 'attempt': attempt, 'grasp_z_delta_m': delta, 'reset_seed': state['reset_seed'],
                'teacher_seed': seed_for(seeds['teacher'], cell['episode_id'], attempt)}
    runtime = monitor = writer = None
    try:
        runtime = BarrierRuntime(pool/'scene.bddl', configs['scene']['runtime'], state['boxes'], render=False)
        runtime.restore(runtime.np.load(pool/state['path']/'sim_state.npy'), state['reset_seed'])
        snapshot = runtime.snapshot()
        measurements = Measurements(runtime, snapshot, configs['scoring'])
        frame = measurements.frame()
        scorer = PlacementScorer(target, frame, configs['scoring'])
        monitor = SubstepMonitor(runtime, target, configs['geometry'])
        teacher = PortalTeacher(runtime, snapshot, target, teacher_config, configs['geometry'], runtime.boxes())
        writer = Recorder(directory, runtime, metadata)
        write_json(directory/'initial_snapshot.json', {**snapshot, 'fixtures': runtime.boxes()})
        writer.observation(0, frame, measurements)
        status, steps = 'TIMEOUT', 0
        for t in range(1, config['coverage']['attempt_horizon_steps']+1):
            action, phase = teacher.action(t-1)
            if action is None:
                status = 'TEACHER_STOPPED'
                break
            monitor.control_step = t
            writer.action(action)
            advance(runtime, action)
            monitor.sample()
            frame = measurements.frame()
            event = scorer.update(t, frame)
            writer.observation(t, frame, measurements, phase)
            steps = t
            if event['released_success']:
                status = 'REQUESTED_RELEASED'
                break
        score = scorer.result(monitor.result())
        row = {**metadata, 'steps': steps, 'attempt_end': status, 'score': score,
               'v2_clean_success': score['clean_success'], 'teacher_failure': teacher.failure,
               'result': str((directory/'result.json').relative_to(out))}
        write_json(directory/'result.json', row)
        return row
    finally:
        if writer is not None:
            writer.close()
        if monitor is not None:
            monitor.close()
        if runtime is not None:
            runtime.close()


def collect_family(pool, out, config, configs, seeds, cells):
    """All attempts of one family's cells (one worker process per family)."""
    family = read_json(Path(pool)/'families'/cells[0]['family_id']/'family.json')
    states = {s['state_id']: s for s in family['states']}
    rows = []
    for cell in cells:
        limit = config['coverage']['attempts_per_training_cell'] if cell['split'] == 'train' else 1
        for attempt in range(limit):
            row = run_attempt(pool, out, config, configs, seeds, cell, states[cell['state_id']], attempt)
            rows.append(row)
            if row['v2_clean_success']:
                break
    return rows


def collect(pool, out, collection_config, workers=4, limit_families=None, log=print):
    """Collect demonstrations for every eligible cell; return the training coverage summary."""
    config, configs = load_configs(collection_config)
    seeds = plan(config)['seed_namespaces']
    selection = read_json(Path(pool)/'selection.json')
    cells = eligible_cells(selection)
    families = list(dict.fromkeys(c['family_id'] for c in cells))[:limit_families]
    Path(out).mkdir(parents=True, exist_ok=False)
    rows = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as executor:
        jobs = [executor.submit(collect_family, str(pool), str(out), config, configs, seeds,
                                [c for c in cells if c['family_id'] == f]) for f in families]
        for job in jobs:
            family_rows = job.result()
            rows.extend(family_rows)
            log(f"{family_rows[0]['family_id']}: {sum(r['v2_clean_success'] for r in family_rows)} clean "
                f"of {len(family_rows)} attempts")
    train = [r for r in rows if r['split'] == 'train']
    collected = sorted({r['family_id'] for r in train})
    summary = summarize_coverage(config, collected, [
        {'family': r['family_id'], 'assignment': r['assignment'], 'condition': r['condition_evaluator_only'],
         'target': r['target_scorer_only'], 'attempt': r['attempt'], 'v2_clean_success': r['v2_clean_success']}
        for r in train])
    summary['positive_demonstrations'] = [r['result'] for r in train if r['v2_clean_success']]
    summary['donor_records'] = [r['result'] for r in rows if r['split'] != 'train']
    write_json(Path(out)/'summary.json', summary)
    return summary
