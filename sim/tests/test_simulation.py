"""End-to-end smoke test in the simulator (about 20 s).

scene -> candidate family -> scripted demonstration -> training arrays -> BC updates -> closed-loop rollout.
Skipped unless LIBERO is installed and configured (LIBERO_CONFIG_PATH or ~/.libero/config.yaml).
"""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CONFIGURED = (importlib.util.find_spec('libero') is not None and
              (Path(os.environ.get('LIBERO_CONFIG_PATH', Path.home()/'.libero'))/'config.yaml').is_file())


@unittest.skipUnless(CONFIGURED, 'LIBERO simulator not installed/configured')
class SimulationPipelineTests(unittest.TestCase):
    def test_pipeline(self):
        import numpy as np
        from rank1_controlled.bc.rollout import BCPolicy, run_episode
        from rank1_controlled.bc.train import configure, train
        from rank1_controlled.common import read_json, write_json
        from rank1_controlled.dataset.collect import run_attempt
        from rank1_controlled.dataset.materialize import build_family, load_configs
        from rank1_controlled.dataset.pool import plan, proposal
        from rank1_controlled.dataset.training_arrays import build
        from rank1_controlled.interfaces.arms import Conditioner
        from rank1_controlled.scene.layouts import scene_bddl

        config, configs = load_configs(ROOT/'configs/collection.json')
        manifest = plan(config)
        native = read_json(ROOT/'configs/native_normalization.json')
        with tempfile.TemporaryDirectory() as temp:
            pool = Path(temp)/'pool'
            pool.mkdir()
            (pool/'scene.bddl').write_text(scene_bddl())
            # 1. Six start states of the first proposed family; it is physically valid in the thesis pool.
            family = build_family(pool, manifest, configs, proposal(manifest, 0))
            self.assertTrue(family['physically_valid'])
            self.assertEqual([s['condition'] for s in family['states']], ['clear', 'left_opening', 'right_opening']*2)
            # 2. One scripted teacher demonstration through the left barrier opening.
            state = next(s for s in family['states'] if s['state_id'].endswith('a0_left_opening'))
            cell = {'episode_id': state['state_id']+'_alphabet_soup', 'family_id': family['family_id'], 'split': 'train',
                    'state_id': state['state_id'], 'assignment': 0, 'condition_evaluator_only': 'left_opening',
                    'target_scorer_only': 'alphabet_soup_1'}
            demos = Path(temp)/'demos'
            row = run_attempt(pool, demos, config, configs, manifest['seed_namespaces'], cell, state, 0)
            self.assertTrue(row['v2_clean_success'], row['score'])
            # 3. Training arrays from that demonstration.
            folder = (demos/row['result']).parent
            data = Path(temp)/'arrays'
            rows, _ = build([{'key': 'e000', 'trajectory': folder/'trajectory.h5', 'snapshot': folder/'initial_snapshot.json',
                              'target': 'alphabet_soup_1'}], native, data)
            self.assertEqual(rows[0]['anchors'], -(-row['steps']//10))
            arrays = np.load(data/'train_interface.npz')
            self.assertEqual(arrays['e000_slots'].shape, (rows[0]['anchors'], 10, 13))
            # 4. Two BC updates on it, then a short closed-loop rollout from the same start state.
            configure(1)
            bc = read_json(ROOT/'configs/t1_bc.json') | {'data': data, 'native_normalization': ROOT/'configs/native_normalization.json'}
            bc['training'] = bc['training'] | {'anchors_per_episode': 2}
            train(bc, 'SG', 17, Path(temp)/'bc', updates=2, log=lambda _: None)
            policy = BCPolicy(Path(temp)/'bc/final.pt',
                              Conditioner('SG', read_json(data/'manifest.json')['slot_normalization'], native), native)
            initial = {'sim_state': np.load(pool/state['path']/'sim_state.npy'), 'boxes': state['boxes'],
                       'reset_seed': state['reset_seed']}
            result = run_episode(initial, 'alphabet_soup_1', policy, configs, max_steps=20)
            self.assertEqual(result['steps'], 20)
            self.assertFalse(result['clean_success'])
            write_json(Path(temp)/'ok.json', result)


if __name__ == '__main__':
    unittest.main()
