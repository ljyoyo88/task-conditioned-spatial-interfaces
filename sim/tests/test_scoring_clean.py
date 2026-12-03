from copy import deepcopy
from pathlib import Path
import unittest

from rank1_controlled.common import ContractError, read_json
from rank1_controlled.scoring.events import PlacementScorer, validate_config
from rank1_controlled.scoring.measurements import with_fingerpad_contacts, validate_pad_geometry
from test_scoring_release import frame, SOUP, CHEESE

CONFIG = read_json(Path(__file__).parents[1] / "configs/scoring.json")
MILK = "milk_1"


def observation():
    f = frame()
    f["contacts"] = []
    return f


def touch(f, name, sides=("left", "right")):
    f["contacts"] = [c for c in f["contacts"] if name not in (c["object1"], c["object2"])]
    f["objects"][name]["gripper_contact"] = bool(sides)
    for side in sides:
        f["contacts"].append({"geom1": CONFIG["fingerpad_groups"][side][0], "object1": None,
                              "geom2": name + "_collision", "object2": name,
                              "gripper_contact": True, "distance_m": -.0001})


def transport(violation=None, step=1):
    return {"violations": {} if violation is None else {violation: {"control_step": step}},
            "constraints_satisfied": violation is None, "physics_samples": 100,
            "measurement": "each physics substep before integration plus synchronized control endpoints"}


class ScoringV2Tests(unittest.TestCase):
    def setUp(self):
        self.f = observation()
        self.s = PlacementScorer(CHEESE, with_fingerpad_contacts(self.f, CONFIG), CONFIG)
        self.step = 0

    def feed(self, count=1):
        for _ in range(count):
            self.step += 1
            self.s.update(self.step, with_fingerpad_contacts(self.f, CONFIG))

    def lift(self, names=(CHEESE,), sides=("left", "right")):
        for name in names:
            self.f["objects"][name]["position"][2] = .05
            touch(self.f, name, sides)
        self.feed(5)

    def place(self, steps=10):
        touch(self.f, CHEESE, ())
        self.f["objects"][CHEESE].update(in_basket=True, footprint_inside=True)
        self.feed(steps)

    def result(self, physical=None):
        return self.s.result(transport() if physical is None else physical)

    def test_correct_grasp_release_and_cheese_native_independence(self):
        self.lift(); self.place(9)
        self.assertFalse(self.result()["raw_placement"]["released_success"])
        self.feed()
        result = self.result()
        self.assertTrue(result["clean_success"])
        self.assertTrue(result["task_success"])
        self.assertFalse(result["raw_placement"]["native_soup_success"])
        self.assertEqual(result["grasp_lift_events"], [{"object": CHEESE, "step": 5, "window_start_step": 1}])

    def test_elevated_obstacle_or_unselected_candidate_without_grasp_is_diagnostic(self):
        for name in (MILK, SOUP):
            for sides in ((), ("left",)):
                with self.subTest(name=name, sides=sides):
                    self.setUp(); self.lift((name,), sides); self.lift(); self.place()
                    r = self.result()
                    self.assertTrue(r["clean_success"])
                    self.assertEqual(r["diagnostics"]["first_stable_elevation"], name)
                    self.assertIn(name, r["diagnostics"]["elevated_without_grasp_lift"])
                    self.assertEqual(r["first_grasp_lift"], CHEESE)
                    self.assertFalse(self.s.raw.result()["clean_success"])

    def test_horizontal_displacement_and_contact_remain_diagnostic(self):
        self.f["objects"][MILK]["position"][0] += .1
        touch(self.f, MILK, ("right",)); self.feed(5)
        self.lift(); self.place()
        r = self.result()
        self.assertTrue(r["clean_success"])
        self.assertEqual(r["diagnostics"]["max_translation_from_initial_m"][MILK], .1)
        self.assertGreater(r["diagnostics"]["gripper_contact_steps"][MILK], 0)

    def test_wrong_candidate_and_obstacle_grasp_are_distinct_violations(self):
        for name, field in ((SOUP, "wrong_candidate_grasp_lifts"), (MILK, "obstacle_grasp_lifts")):
            with self.subTest(name=name):
                self.setUp(); self.lift((name,)); self.lift(); self.place()
                r = self.result()
                self.assertTrue(r["raw_placement"]["released_success"])
                self.assertTrue(r["constraint_valid_placement"])
                self.assertFalse(r["clean_success"])
                self.assertEqual(r["violations"][field], [name])

    def test_wrong_lift_after_correct_first_still_fails_clean(self):
        self.lift(); self.lift((SOUP,)); self.place()
        self.assertTrue(self.result()["first_target_correct"])
        self.assertFalse(self.result()["clean_success"])

    def test_simultaneous_bilateral_lifts_are_ambiguous(self):
        self.lift((SOUP, CHEESE)); self.place()
        self.assertEqual(self.result()["first_grasp_lift"], "ambiguous")
        self.assertTrue(self.result()["violations"]["ambiguous_first_grasp_lift"])
        self.assertFalse(self.result()["clean_success"])

    def test_alternating_pads_or_single_bilateral_touch_do_not_establish_grasp_lift(self):
        self.f["objects"][SOUP]["position"][2] = .05
        for side in ("left", "right") * 4:
            touch(self.f, SOUP, (side,)); self.feed()
        touch(self.f, SOUP); self.feed()
        touch(self.f, SOUP, ()); self.feed()
        self.lift(); self.place()
        self.assertTrue(self.result()["clean_success"])
        self.assertEqual([e["object"] for e in self.result()["grasp_lift_events"]], [CHEESE])

    def test_bilateral_contact_before_elevation_does_not_latch_forever(self):
        touch(self.f, SOUP); self.feed(5)
        touch(self.f, SOUP, ()); self.lift((SOUP,), ())
        self.lift(); self.place()
        self.assertTrue(self.result()["clean_success"])

    def test_no_grasp_requested_placement_is_raw_success_but_not_clean(self):
        self.lift(sides=()); self.place()
        self.assertTrue(self.result()["raw_placement"]["released_success"])
        self.assertFalse(self.result()["clean_success"])
        self.assertIn("no_grasp_assisted_lift", self.result()["clean_failure_reasons"])

    def test_non_target_entry_without_grasp_is_separate_violation(self):
        self.f["objects"][SOUP]["in_basket"] = self.f["native_success"] = True
        self.feed(); self.lift(); self.place()
        r = self.result()
        self.assertEqual(r["violations"]["wrong_candidate_grasp_lifts"], [])
        self.assertEqual(r["violations"]["non_target_basket_entries"], [SOUP])
        self.assertFalse(r["clean_success"])

    def test_task_violation_does_not_erase_raw_or_selection_success(self):
        self.lift(); self.place()
        for name in ("target_above_carry_height", "target_outside_transport_workspace", "target_below_workspace"):
            r = self.result(transport(name))
            self.assertTrue(r["raw_placement"]["released_success"])
            self.assertTrue(r["placement_clean_success"])
            self.assertFalse(r["constraint_valid_placement"])
            self.assertFalse(r["clean_success"])
            self.assertEqual(r["clean_failure_reasons"], [name])

    def test_held_or_moving_placement_is_not_release(self):
        self.lift(); self.f["objects"][CHEESE].update(in_basket=True, footprint_inside=True)
        self.feed(12)
        self.assertTrue(self.result()["raw_placement"]["requested_in_success"])
        self.assertFalse(self.result()["raw_placement"]["released_success"])
        touch(self.f, CHEESE, ()); self.f["objects"][CHEESE]["linear_speed"] = .016
        self.feed(12)
        self.assertFalse(self.result()["raw_placement"]["released_success"])

    def test_snapshot_prevents_mutated_buffers_from_hiding_drift(self):
        self.lift(); touch(self.f, CHEESE, ())
        self.f["objects"][CHEESE].update(in_basket=True, footprint_inside=True)
        shared = with_fingerpad_contacts(self.f, CONFIG)
        for _ in range(20):
            shared["objects"][CHEESE]["position"][0] += .0005
            self.step += 1; self.s.update(self.step, shared)
        self.assertFalse(self.result()["raw_placement"]["released_success"])

    def test_completion_is_terminal_and_returned_results_cannot_mutate_scorer(self):
        self.lift(); self.place()
        r = self.result(); r["grasp_lift_events"].clear()
        self.assertEqual(len(self.result()["grasp_lift_events"]), 1)
        with self.assertRaises(ContractError): self.feed()

    def test_missing_or_inconsistent_measurements_are_errors_not_clean(self):
        f = deepcopy(self.f); del f["contacts"]
        with self.assertRaises(ContractError): with_fingerpad_contacts(f, CONFIG)
        f = deepcopy(self.f); f["objects"][MILK]["gripper_contact"] = True
        with self.assertRaises(ContractError): with_fingerpad_contacts(f, CONFIG)
        f = with_fingerpad_contacts(self.f, CONFIG); del f["objects"][MILK]["fingerpad_contacts"]
        with self.assertRaises(ContractError): self.s.update(1, f)
        self.assertEqual(self.s.raw.last_step, 0)
        for t in (None, {}, {**transport(), "constraints_satisfied": False},
                  transport("target_above_carry_height", step=99)):
            with self.assertRaises(ContractError): self.s.result(t)

    def test_contact_direction_reversal_and_missing_pad_geometry(self):
        touch(self.f, SOUP)
        expected = with_fingerpad_contacts(self.f, CONFIG)
        for contact in self.f["contacts"]:
            for field in ("geom", "object"):
                contact[field + "1"], contact[field + "2"] = contact[field + "2"], contact[field + "1"]
        self.assertEqual(with_fingerpad_contacts(self.f, CONFIG)["objects"], expected["objects"])
        with self.assertRaises(ContractError): validate_pad_geometry("<mujoco><worldbody/></mujoco>", CONFIG)

    def test_config_rejects_overlapping_pad_groups_and_keeps_placement_thresholds(self):
        c = deepcopy(CONFIG); c["fingerpad_groups"]["right"] = c["fingerpad_groups"]["left"]
        with self.assertRaises(ContractError): validate_config(c)


if __name__ == "__main__":
    unittest.main()
