import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))

from app.ai.attributes import containing_person_box, ppe_region


PERSON = [800.0, 400.0, 100.0, 300.0]   # x, y, w, h


class PpeRegionTests(unittest.TestCase):
    """PPE item boxes are anchored to the body, not to the model's own box.

    Live events showed "No Gloves" drawn above the wearer's head and "No
    Helmet" drawn across the torso, because the checkpoint's item boxes are
    not body-accurate. These tests pin the anatomical placement.
    """

    def test_helmet_sits_on_the_head(self):
        x, y, w, h = ppe_region(PERSON, 'helmet')
        self.assertGreaterEqual(y, PERSON[1])
        self.assertLess(y, PERSON[1] + PERSON[3] * 0.10)
        self.assertLess(y + h, PERSON[1] + PERSON[3] * 0.35)
        self.assertGreater(x, PERSON[0])
        self.assertLess(x + w, PERSON[0] + PERSON[2])

    def test_mask_sits_on_the_face(self):
        x, y, w, h = ppe_region(PERSON, 'mask')
        self.assertLess(y, PERSON[1] + PERSON[3] * 0.15)
        self.assertLess(y + h, PERSON[1] + PERSON[3] * 0.35)

    def test_gloves_sit_below_the_torso(self):
        x, y, w, h = ppe_region(PERSON, 'gloves')
        self.assertGreater(y, PERSON[1] + PERSON[3] * 0.50)
        self.assertLessEqual(y + h, PERSON[1] + PERSON[3])

    def test_shoes_sit_at_the_feet(self):
        x, y, w, h = ppe_region(PERSON, 'shoes')
        self.assertGreater(y, PERSON[1] + PERSON[3] * 0.80)
        self.assertLessEqual(y + h, PERSON[1] + PERSON[3])

    def test_every_region_stays_inside_the_person_box(self):
        for kind in ('helmet', 'mask', 'vest', 'gloves', 'shoes'):
            x, y, w, h = ppe_region(PERSON, kind)
            self.assertGreaterEqual(x, PERSON[0] - 1e-6, kind)
            self.assertGreaterEqual(y, PERSON[1] - 1e-6, kind)
            self.assertLessEqual(x + w, PERSON[0] + PERSON[2] + 1e-6, kind)
            self.assertLessEqual(y + h, PERSON[1] + PERSON[3] + 1e-6, kind)

    def test_unknown_kind_falls_back_to_the_whole_person(self):
        self.assertEqual(ppe_region(PERSON, 'unknown'), PERSON)


class ContainingPersonBoxTests(unittest.TestCase):
    people = [[800.0, 400.0, 100.0, 300.0], [300.0, 400.0, 100.0, 300.0]]

    def test_detection_above_the_head_still_maps_to_that_person(self):
        # Exactly the real drift: a "No Gloves" box floating above the head.
        self.assertEqual(containing_person_box([815.0, 380.0, 40.0, 40.0], self.people),
                         self.people[0])

    def test_detection_beside_the_body_maps_to_the_nearest_person(self):
        self.assertEqual(containing_person_box([290.0, 500.0, 30.0, 30.0], self.people),
                         self.people[1])

    def test_far_away_detection_maps_to_nobody(self):
        self.assertIsNone(containing_person_box([1500.0, 900.0, 30.0, 30.0], self.people))

    def test_lone_person_is_used_when_the_box_is_slightly_outside(self):
        self.assertEqual(containing_person_box([700.0, 380.0, 40.0, 40.0], [self.people[0]]),
                         self.people[0])

    def test_missing_geometry_returns_none(self):
        self.assertIsNone(containing_person_box([], self.people))
        self.assertIsNone(containing_person_box([800.0, 400.0, 100.0, 300.0], []))


if __name__ == '__main__':
    unittest.main()
