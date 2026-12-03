"""Build the candidate pool: settle every proposed layout in the simulator and select families.

Each proposal is one *family*: two object assignments x three barrier conditions = six
physical start states, each paired with two instructions (12 cells). A family is admitted
only if all six states are physically valid. Admitted families are grouped into
near-duplicate components and stratified into the train/validation/test (+ donor) splits.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import multiprocessing
from pathlib import Path

from ..common import read_json, write_json
from ..scene.construction import CONDITIONS, constraint_reasons, fixtures, opening_from_boxes
from ..scene.layouts import CANDIDATES, scene_bddl
from ..scene.runtime import BarrierRuntime, SceneRuntime, SubstepMonitor, array_hash
from ..scoring.measurements import Measurements
from .pool import challenge, descriptor, group_and_select, plan, proposal, selection_manifest, summarize


def build_family(root, manifest, configs, proposal):
    """Settle and validate the six start states of one proposed family; write them under ``root``."""
    root = Path(root)
    directory = root/'families'/proposal['family_id']
    row = {**deepcopy(proposal), 'states': [], 'challenges': [], 'rejection_reasons': [],
           'physically_valid': False, 'settled_descriptor': None}
    canonical_positions = []
    geo, runtime_config = configs['geometry'], configs['scene']['runtime']
    bootstrap_seed = manifest['seed_namespaces']['reset']
    for assignment in range(2):
        placements, seed = proposal['placements'][assignment], proposal['reset_seed']
        base = SceneRuntime(root/'scene.bddl', runtime_config, render=False)
        try:
            # One native bootstrap orientation / robot configuration for the
            # population; family variation is only the committed XY draws.
            base.reset(bootstrap_seed)
            base.move_xy(placements)
            base.settle(runtime_config['settle_steps'])
            canonical = base.state()
            canonical_snapshot = base.snapshot()
            canonical_positions.append({n: o['root_world_position'][:2] for n, o in canonical_snapshot['objects'].items()})
            destination = canonical_snapshot['invariant']['destination_region']['world_center']
        finally:
            base.close()
        invariant = None
        for condition in CONDITIONS:
            state_id = f"{proposal['family_id']}_a{assignment}_{condition}"
            state_dir = directory/'states'/state_id
            state_dir.mkdir(parents=True, exist_ok=True)
            boxes = fixtures(geo, destination, condition)
            runtime = BarrierRuntime(root/'scene.bddl', runtime_config, boxes, render=False)
            try:
                runtime.restore(canonical, seed)
                saved, snapshot, validity = runtime.validate_start(placements, seed)
                invariant = invariant or snapshot['invariant_hash']
                if snapshot['invariant_hash'] != invariant:
                    validity['reasons'].append('geometry_twins_differ_in_S_or_proprio')
                if array_hash(saved) != array_hash(canonical):
                    validity['reasons'].append('geometry_twins_differ_in_generalized_state')
                monitor = SubstepMonitor(runtime, CANDIDATES[0], geo)
                contacts = monitor.result()['barrier_contacts']
                monitor.close()
                if contacts:
                    validity['reasons'].append('initial_robot_or_object_fixture_contact')
                clearance = Measurements(runtime, snapshot, configs['scoring']).destination_clearance()
                if not clearance['clear']:
                    validity['reasons'].append('initial_basket_opening_obstructed')
                measured = runtime.boxes()
                opening = opening_from_boxes(measured)
                for target in CANDIDATES:
                    p = snapshot['objects'][target]['root_world_position']
                    validity['reasons'].extend(f'initial_{target}:{reason}' for reason in constraint_reasons(p, geo))
                    if not p[1] < opening['center_y'] < destination[1]:
                        validity['reasons'].append(f'barrier_not_between_{target}_and_destination')
                    if condition != 'clear':
                        row['challenges'].append({'assignment': assignment, 'condition': condition,
                                                  **challenge(snapshot, measured, target)})
                region = snapshot['invariant']['destination_region']
                for box in measured:
                    if abs(box['center'][1]-destination[1]) <= box['half_size'][1]+max(region['local_half_size'][:2]):
                        validity['reasons'].append('fixture_overlaps_basket_opening')
                # Both instructions must start from the identical restored state.
                identities = []
                for target in CANDIDATES:
                    runtime.restore(saved, seed)
                    identities.append(runtime.snapshot()['identity'])
                if any(v != snapshot['identity'] for v in identities):
                    validity['reasons'].append('instruction_pair_identity_mismatch')
                validity['reasons'] = sorted(set(validity['reasons']))
                validity['valid'] = not validity['reasons']
                snapshot['fixtures'] = measured
                runtime.np.save(state_dir/'sim_state.npy', saved, allow_pickle=False)
                write_json(state_dir/'snapshot.json', snapshot)
                entry = {'state_id': state_id, 'assignment': assignment, 'condition': condition,
                         'reset_seed': seed, 'boxes': boxes, 'valid': validity['valid'],
                         'reasons': validity['reasons'], 'invariant_hash': snapshot['invariant_hash'],
                         'identity': snapshot['identity'], 'path': str(state_dir.relative_to(root))}
                write_json(state_dir/'state.json', entry)
                row['states'].append(entry)
                row['rejection_reasons'].extend(validity['reasons'])
            finally:
                runtime.close()
    row['settled_descriptor'] = descriptor(canonical_positions)
    row['physically_valid'] = len(row['states']) == 6 and all(s['valid'] for s in row['states'])
    row['rejection_reasons'] = sorted(set(row['rejection_reasons']))
    write_json(directory/'family.json', row)
    return row


def load_configs(collection_config):
    """The scene/geometry/scoring/teacher configurations named by the collection contract."""
    base = Path(collection_config).resolve().parents[1]
    c = read_json(collection_config)
    return c, {role: read_json(base/path) for role, path in c['bindings'].items()}


def build_pool(collection_config, development_nodes, out, workers=4, log=print):
    """Propose, settle and select families batch by batch until every split quota is filled.

    ``development_nodes`` are the families used during development; any candidate in
    their near-duplicate component is excluded so they cannot leak into the splits.
    """
    c, configs = load_configs(collection_config)
    manifest = plan(c)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out/'scene.bddl').write_text(scene_bddl())
    development = read_json(development_nodes)
    batch_size = c['candidate_pool']['batch_size']
    rows, grouping = [], None
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
        for batch in range(c['candidate_pool']['max_batches']):
            proposals = [proposal(manifest, i) for i in range(batch*batch_size, (batch+1)*batch_size)]
            rows.extend(executor.map(build_family, [str(out)]*len(proposals), [manifest]*len(proposals),
                                     [configs]*len(proposals), proposals))
            grouping = group_and_select(manifest, rows, development)
            report = summarize(manifest, rows, grouping)
            log(f"batch {batch+1}: {report['physically_valid_families']}/{report['proposals']} valid families; "
                f"component deficits {report['component_deficits_by_stratum']}")
            if grouping['quota_complete']:
                break
    write_json(out/'grouping.json', grouping)
    write_json(out/'summary.json', summarize(manifest, rows, grouping))
    if not grouping['quota_complete']:
        raise RuntimeError('Proposal budget exhausted before every split quota was filled')
    selection = selection_manifest(manifest, rows, grouping)
    write_json(out/'selection.json', selection)
    return selection
