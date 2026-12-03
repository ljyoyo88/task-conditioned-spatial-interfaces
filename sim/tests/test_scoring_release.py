from copy import deepcopy
from pathlib import Path
import unittest

from rank1_controlled.common import ContractError, read_json
from rank1_controlled.scoring.base import MONITORED, PlacementScorer

SOUP, CHEESE = MONITORED[:2]


def frame():
    return {"native_success": False, "gripper_width": .077,
            "objects": {n: {"position": [0., 0., .01], "rotation": [1.,0.,0.,0.,1.,0.,0.,0.,1.],
                            "linear_speed": 0., "angular_speed": 0., "in_basket": False,
                            "footprint_inside": False, "gripper_contact": False} for n in MONITORED}}


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.config = read_json(Path(__file__).parents[1]/'configs/scoring.json')['placement']
        self.f = frame()
        self.scorer = PlacementScorer(CHEESE, self.f, self.config)
        self.step = 0

    def feed(self, count=1):
        for _ in range(count):
            self.step += 1
            self.scorer.update(self.step, deepcopy(self.f))

    def lift(self, names=(CHEESE,)):
        for n in names:
            self.f['objects'][n]['position'][2] += .04
        self.feed(5)

    def place(self):
        self.f['objects'][CHEESE].update(in_basket=True, footprint_inside=True)

    def test_cheese_success_does_not_depend_on_native_soup_goal(self):
        self.lift(); self.place(); self.feed(9)
        self.assertFalse(self.scorer.result()['released_success'])
        self.feed()
        r = self.scorer.result()
        self.assertTrue(r['clean_success'])
        self.assertFalse(r['native_soup_success'])
        self.assertEqual(r['released_step'],15)

    def test_holding_inside_basket_is_not_release(self):
        self.lift(); self.place()
        self.f['objects'][CHEESE]['gripper_contact'] = True
        self.feed(15)
        self.assertTrue(self.scorer.result()['requested_in_success'])
        self.assertFalse(self.scorer.result()['released_success'])

    def test_closed_gripper_motion_and_overhang_fail_release(self):
        for mutation in ('closed', 'linear', 'angular', 'overhang'):
            with self.subTest(mutation=mutation):
                self.setUp(); self.lift(); self.place()
                if mutation == 'closed': self.f['gripper_width'] = .02
                elif mutation == 'linear': self.f['objects'][CHEESE]['linear_speed'] = .1
                elif mutation == 'angular': self.f['objects'][CHEESE]['angular_speed'] = 1.
                else: self.f['objects'][CHEESE]['footprint_inside'] = False
                self.feed(12)
                self.assertFalse(self.scorer.result()['released_success'])

    def test_release_window_resets_after_transient_loss_of_support(self):
        self.lift(); self.place(); self.feed(9)
        self.f['objects'][CHEESE]['in_basket'] = False; self.feed()
        self.place(); self.feed(9)
        self.assertFalse(self.scorer.result()['released_success'])
        self.feed(); self.assertTrue(self.scorer.result()['released_success'])
        self.assertEqual(len(self.scorer.result()['exit_events']),1)

    def test_slow_pose_drift_is_not_a_stable_placement(self):
        self.lift(); self.place()
        for _ in range(20):
            self.f['objects'][CHEESE]['position'][0] += .0005
            self.feed()
        self.assertFalse(self.scorer.result()['released_success'])

    def test_simultaneous_or_wrong_first_lift_cannot_be_clean(self):
        for names in ((SOUP,CHEESE),(SOUP,)):
            with self.subTest(names=names):
                self.setUp(); self.lift(names); self.lift((CHEESE,)); self.place(); self.feed(10)
                self.assertTrue(self.scorer.result()['released_success'])
                self.assertFalse(self.scorer.result()['clean_success'])
                self.assertIn(SOUP,self.scorer.result()['wrong_lifts'])

    def test_native_soup_completion_does_not_complete_cheese(self):
        self.f['native_success'] = self.f['objects'][SOUP]['in_basket'] = True
        self.feed(12)
        self.assertFalse(self.scorer.result()['released_success'])
        self.lift(); self.place(); self.feed(10)
        self.assertFalse(self.scorer.result()['clean_success'])

    def test_short_lift_does_not_count_and_steps_cannot_be_skipped(self):
        self.f['objects'][CHEESE]['position'][2] += .04; self.feed(4)
        self.f['objects'][CHEESE]['position'][2] -= .04; self.feed()
        self.assertIsNone(self.scorer.result()['first_lift'])
        with self.assertRaises(ContractError): self.scorer.update(7,self.f)
        self.f['objects'][CHEESE]['linear_speed'] = float('nan')
        with self.assertRaises(ContractError): self.scorer.update(6,self.f)


if __name__ == '__main__':
    unittest.main()
