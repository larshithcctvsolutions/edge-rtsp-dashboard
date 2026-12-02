"""Tests for crowd event alerts, unknown face clustering threshold, and unknown face deletion."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
os.environ.setdefault('JWT_SECRET', 'test-secret-' * 4)
os.environ.setdefault('ADMIN_PASSWORD', 'test-password-12345')
runtime_dir = Path(__file__).resolve().parents[1] / 'runtime'
runtime_dir.mkdir(exist_ok=True)
if 'DATA_DIR' not in os.environ:
    os.environ['DATA_DIR'] = tempfile.mkdtemp(prefix='edge-tests-', dir=runtime_dir)
os.environ['DB_URL'] = ''
os.environ['CONFIG_PATH'] = str(Path(__file__).resolve().parents[1] / 'config/default_config.yaml')

from app.ai.unknown_clusters import cluster_face_vectors
from app.events.engine import EventEngine, EventState


class TestCrowdClusteringDelete(unittest.TestCase):
    def test_clustering_threshold_separates_dissimilar_faces(self):
        """Faces with ~0.20 similarity must NOT be clustered together under default 0.32 threshold,
        while multi-angle faces (~0.40 similarity) of the same person are merged."""
        # Create base vector
        rng = np.random.RandomState(42)
        v1 = rng.randn(512).astype(np.float32)
        v1 = v1 / np.linalg.norm(v1)

        # Create a dissimilar face vector with cosine similarity ~0.20
        noise = rng.randn(512).astype(np.float32)
        noise = noise - (noise @ v1) * v1
        noise = noise / np.linalg.norm(noise)
        v2 = 0.20 * v1 + np.sqrt(1 - 0.20**2) * noise
        v2 = v2 / np.linalg.norm(v2)

        actual_sim = float(v1 @ v2)
        self.assertAlmostEqual(actual_sim, 0.20, places=2)

        entries = [
            {"person_id": "p1", "vector": v1.tolist(), "first_seen": 100, "last_seen": 200},
            {"person_id": "p2", "vector": v2.tolist(), "first_seen": 110, "last_seen": 210},
        ]

        # Under default threshold (0.32), dissimilar faces must NOT be merged into 1 cluster
        clusters = cluster_face_vectors(entries, min_sightings=1)
        self.assertEqual(len(clusters), 2, "Dissimilar faces (~0.20 sim) should be in separate clusters")
        self.assertEqual(clusters[0]["member_count"], 1)
        self.assertEqual(clusters[1]["member_count"], 1)

        # Same person with pose variation (~0.40 similarity) must merge into 1 cluster
        v3 = 0.40 * v1 + np.sqrt(1 - 0.40**2) * noise
        v3 = v3 / np.linalg.norm(v3)
        same_person_entries = [
            {"person_id": "p1", "vector": v1.tolist(), "first_seen": 100, "last_seen": 200},
            {"person_id": "p3", "vector": v3.tolist(), "first_seen": 110, "last_seen": 210},
        ]
        merged = cluster_face_vectors(same_person_entries, min_sightings=1)
        self.assertEqual(len(merged), 1, "Same person multi-angle sightings (~0.40 sim) should merge")
        self.assertEqual(merged[0]["member_count"], 2)

    def test_crowd_alert_trigger(self):
        """When more than 6 persons are tracked simultaneously, a crowd event is generated."""
        engine = EventEngine()
        cam_id = "CAM01"
        engine._init_camera(cam_id)

        # Create 7 tracked persons
        tracked = {}
        for i in range(1, 8):
            tracked[i] = {
                "class_name": "person",
                "disappeared": 0,
                "first_seen": 100.0,
                "last_seen": 105.0,
                "confidence": 0.90,
                "bbox": [100 + i * 20, 100, 50, 120],
                "centroid": [125 + i * 20, 160],
                "max_displacement": 15.0,
            }

        # Frame with fake dimensions
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        # Run confirmation frames and accumulate all emitted events
        all_emitted = []
        for _ in range(engine.confirmation_frames + 1):
            events = engine.process_tracked_objects(cam_id, tracked, frame, model_results={})
            all_emitted.extend(events)

        crowd_events = [e for e in all_emitted if e.get("class_name") == "crowd" or e.get("object_type") == "crowd"]
        self.assertTrue(len(crowd_events) >= 1, "Crowd alert event should be emitted when > 6 persons present")
        crowd = crowd_events[0]
        self.assertEqual(crowd["person_count"], 7)
        self.assertEqual(crowd["state"], EventState.CONFIRMED)
        self.assertTrue(crowd["attributes"].get("crowd_alert"))


if __name__ == "__main__":
    unittest.main()
