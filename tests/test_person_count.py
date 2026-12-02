import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
os.environ.setdefault('JWT_SECRET', 'test-secret-' * 4)
os.environ.setdefault('ADMIN_PASSWORD', 'test-password-12345')
runtime_dir = Path(__file__).resolve().parents[1] / 'runtime'
runtime_dir.mkdir(exist_ok=True)
if 'DATA_DIR' not in os.environ:
    os.environ['DATA_DIR'] = tempfile.mkdtemp(prefix='edge-tests-', dir=runtime_dir)
os.environ['DB_URL'] = ''
os.environ['CONFIG_PATH'] = str(Path(__file__).resolve().parents[1] / 'config/default_config.yaml')

from app.events.engine import distinct_person_boxes


class DistinctPersonBoxTests(unittest.TestCase):
    """person_count must describe people, not tracks.

    An auxiliary model that also emits "Person" used to be tracked alongside
    the primary detector, so two people in frame counted as four.
    """

    def test_same_body_from_two_models_counts_once(self):
        primary = [100.0, 100.0, 50.0, 150.0]
        secondary = [103.0, 102.0, 48.0, 148.0]
        self.assertEqual(len(distinct_person_boxes([primary, secondary])), 1)

    def test_two_people_stay_two(self):
        left = [100.0, 100.0, 50.0, 150.0]
        right = [400.0, 120.0, 60.0, 160.0]
        self.assertEqual(len(distinct_person_boxes([left, right])), 2)

    def test_partial_overlap_between_neighbours_is_not_merged(self):
        near = [100.0, 100.0, 50.0, 150.0]
        neighbour = [130.0, 100.0, 50.0, 150.0]
        self.assertEqual(len(distinct_person_boxes([near, neighbour])), 2)

    def test_malformed_boxes_are_ignored(self):
        self.assertEqual(distinct_person_boxes([[1.0, 2.0], [], None]), [])
        self.assertEqual(len(distinct_person_boxes([[1.0, 2.0, 3.0, 4.0], []])), 1)

    def test_empty_input(self):
        self.assertEqual(distinct_person_boxes(None), [])
        self.assertEqual(distinct_person_boxes([]), [])


if __name__ == '__main__':
    unittest.main()
