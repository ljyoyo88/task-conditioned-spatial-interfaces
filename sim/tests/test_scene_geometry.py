from copy import deepcopy
from pathlib import Path
import unittest

from rank1_controlled.common import ContractError, read_json
from rank1_controlled.scene.construction import fixtures, opening_from_boxes, constraint_reasons, validate_config


class GeometryV2Tests(unittest.TestCase):
    def setUp(self):
        self.c = read_json(Path(__file__).parents[1]/'configs/geometry.json')

    def test_changed_openings_have_no_shared_crossing_and_are_order_independent(self):
        left = fixtures(self.c,[-.02,.24,.07],'left_opening')
        right = fixtures(self.c,[-.02,.24,.07],'right_opening')
        a,b = opening_from_boxes(left),opening_from_boxes(right)
        self.assertLess(a['x_max'],b['x_min'])
        self.assertEqual(a,opening_from_boxes(left[::-1]))
        self.assertEqual([x['half_size'] for x in left],[x['half_size'] for x in right])

    def test_cap_and_endpoints_exclude_declared_task_shortcuts(self):
        self.assertIn('target_above_carry_height',constraint_reasons([0,0,.3],self.c))
        self.assertIn('target_outside_transport_workspace',constraint_reasons([-3.5,.105,.2],self.c))
        self.assertEqual([],constraint_reasons([0,.24,.2],self.c))
        c=deepcopy(self.c);c['target_root_height_limit_m']=c['barrier_height_m']
        with self.assertRaises(ContractError):validate_config(c)
        c=deepcopy(self.c);c['barrier_piece_length_m']=.1
        with self.assertRaises(ContractError):fixtures(c,[0,.24,.07],'left_opening')

    def test_invalid_geometry_cannot_masquerade_as_intervention(self):
        c=deepcopy(self.c);c['opening_offsets_x_m']['right_opening']=-.1
        with self.assertRaises(ContractError):validate_config(c)
        boxes=fixtures(self.c,[0,.24,.07],'left_opening');boxes[1]['center'][1]+=.1
        with self.assertRaises(ContractError):opening_from_boxes(boxes)

    def test_constraint_checks_cover_nonfinite_floor_and_boundaries(self):
        self.assertEqual(['nonfinite_target_position'],constraint_reasons([float('nan'),0,0],self.c))
        self.assertIn('target_below_workspace',constraint_reasons([0,0,-.02],self.c))
        self.assertEqual([],constraint_reasons([.45,.45,.255],self.c))
