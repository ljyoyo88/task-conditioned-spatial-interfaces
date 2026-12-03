"""Input arms, BC model and BC training (CPU only, a few seconds)."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from rank1_controlled.bc.model import SlotTransformer, masked_mse
from rank1_controlled.bc.train import TrainingSet, configure, train
from rank1_controlled.common import read_json
from rank1_controlled.interfaces.arms import Conditioner, ablate_scene, replace_scene, training_donor_schedule
from rank1_controlled.interfaces.slots import canonical_scene

ROOT = Path(__file__).resolve().parents[1]


def t1_config():
    config = read_json(ROOT/'configs/t1_bc.json')
    for key in ('data', 'native_normalization'):
        config[key] = ROOT/config[key]
    return config


class InterfaceArmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = t1_config()
        cls.native = read_json(cls.config['native_normalization'])
        cls.data = TrainingSet(cls.config['data'], cls.native)
        cls.manifest = read_json(cls.config['data']/'manifest.json')

    def test_s_and_sgshuffle_change_only_the_scene_slots(self):
        slots = self.data.slots[:4]
        donor = torch.ones(8, 13)
        for out in (ablate_scene(slots), replace_scene(slots, donor)):
            self.assertTrue(torch.equal(out[:, :2], slots[:, :2]))
        self.assertFalse(ablate_scene(slots)[:, 2:].any())
        self.assertTrue(torch.equal(replace_scene(slots, donor)[:, 2:], donor.expand(4, 8, 13)))

    def test_s_arm_ignores_scene_geometry_but_sg_does_not(self):
        stats = self.manifest['slot_normalization']
        rng = np.random.default_rng(0)

        def slots(n):  # axis-aligned boxes: position, rotation columns, full extents, valid flag
            return np.c_[rng.normal(size=(n, 3)), np.tile([1., 0, 0, 0, 1, 0], (n, 1)),
                         rng.uniform(.05, .2, (n, 3)), np.ones(n)]
        base = {'task_slots': slots(2), 'raw_proprio': rng.normal(size=8)}
        scenes = [{**base, 'scene_slots': canonical_scene(slots(5))} for _ in range(2)]
        for arm, same in (('S', True), ('SG', False)):
            cond = Conditioner(arm, stats, self.native)
            a, b = (cond.pack(x) for x in scenes)
            self.assertEqual(np.array_equal(a['slots'], b['slots']), same, arm)
            self.assertTrue(np.array_equal(a['state32'], b['state32']))

    def test_donor_bank_reproduces_the_thesis_evaluation_donors(self):
        bank = self.data.donor_bank()
        self.assertEqual({t: len(p) for t, p in bank.pools.items()}, {'alphabet_soup_1': 6, 'cream_cheese_1': 6})
        cases = self.manifest['seen_cases']
        self.assertEqual(bank.draw_evaluation_donors([c['target'] for c in cases]),
                         [c['sgshuffle_donor'] for c in cases])

    def test_training_donor_schedule_is_a_prefix_stream(self):
        self.assertTrue(np.array_equal(training_donor_schedule(12000)[:5], training_donor_schedule(5)))


class BCTests(unittest.TestCase):
    def test_parameter_count_matches_the_thesis_model(self):
        self.assertEqual(sum(p.numel() for p in SlotTransformer().parameters()), 1_308_102)

    def test_padded_action_labels_do_not_affect_the_loss(self):
        torch.manual_seed(0)
        pred, target = torch.randn(3, 10, 7), torch.randn(3, 10, 7)
        pads = torch.zeros(3, 10, dtype=torch.bool)
        pads[:, 7:] = True
        changed = target.clone()
        changed[pads] = 1234.
        self.assertTrue(torch.equal(masked_mse(pred, target, pads), masked_mse(pred, changed, pads)))

    def test_first_update_reproduces_the_thesis_training_logs(self):
        # Losses logged at update 1 (seed 17) by the original thesis training runs.
        expected = {'SG': 0.3105376660823822, 'S': 0.3102675974369049, 'SGshuffle': 0.3105314075946808}
        configure(4)
        with tempfile.TemporaryDirectory() as temp:
            for arm, loss in expected.items():
                train(t1_config(), arm, 17, Path(temp)/arm, updates=1, log=lambda _: None)
                logged = read_json(Path(temp)/arm/'metrics.jsonl')
                self.assertEqual(logged['loss'], loss, arm)
                state = torch.load(Path(temp)/arm/'final.pt', weights_only=True)
                self.assertEqual((state['arm'], state['seed'], state['step']), (arm, 17, 1))


if __name__ == '__main__':
    unittest.main()
