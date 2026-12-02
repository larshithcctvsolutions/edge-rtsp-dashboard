"""Garment colour naming: a dark jacket over blue jeans must not read as brown."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))

from app.ai.attributes import clothing_color, dominant_garment_color


def patch(bgr, height=120, width=80):
    rng = np.random.default_rng(7)
    base = np.full((height, width, 3), bgr, dtype=np.int16)
    noise = rng.integers(-6, 7, size=base.shape, dtype=np.int16)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def warm_cast(image):
    """Indoor lighting: less blue, more red, as in the lobby camera."""
    out = image.astype(np.float32)
    out[:, :, 0] *= 0.70
    out[:, :, 1] *= 1.00
    out[:, :, 2] *= 1.20
    return np.clip(out, 0, 255).astype(np.uint8)


class DominantGarmentColorTest(unittest.TestCase):
    def test_plain_swatches(self):
        cases = {
            'black': (25, 25, 25),
            'white': (235, 235, 235),
            'gray': (170, 170, 170),
            'blue': (200, 110, 50),
            'brown': (25, 55, 95),
            'green': (40, 140, 40),
        }
        for expected, bgr in cases.items():
            with self.subTest(expected=expected):
                self.assertEqual(dominant_garment_color(patch(bgr)), expected)

    def test_dark_navy_jeans_are_blue(self):
        self.assertEqual(dominant_garment_color(patch((90, 50, 30))), 'blue')

    def test_warm_cast_keeps_black_black(self):
        self.assertEqual(dominant_garment_color(warm_cast(patch((30, 30, 30)))), 'black')

    def test_warm_cast_keeps_brown_brown(self):
        self.assertEqual(dominant_garment_color(warm_cast(patch((25, 55, 95)))), 'brown')

    def test_empty_or_tiny_crop_returns_none(self):
        self.assertIsNone(dominant_garment_color(None))
        self.assertIsNone(dominant_garment_color(np.zeros((4, 4, 3), np.uint8)))

    def test_hand_only_is_not_reported_as_brown(self):
        color = dominant_garment_color(patch((120, 150, 200)))
        self.assertNotEqual(color, 'brown')
        self.assertNotEqual(color, 'orange')


class ClothingColorTorsoTest(unittest.TestCase):
    def _frame(self, top_bgr, bottom_bgr, height=300, width=140):
        frame = np.zeros((height, width, 3), np.uint8)
        frame[: int(height * 0.55)] = patch(top_bgr, int(height * 0.55), width)
        frame[int(height * 0.55):] = patch(bottom_bgr, height - int(height * 0.55), width)
        return frame

    def test_black_jacket_over_blue_jeans_reads_black(self):
        frame = self._frame((28, 28, 28), (200, 110, 50))
        result = clothing_color(frame, [30, 40, 70, 220])
        self.assertEqual(result.get('clothing_color'), 'black')
        self.assertIn('LAB', result.get('color_method', ''))

    def test_blue_shirt_reads_blue(self):
        frame = self._frame((200, 110, 50), (25, 25, 25))
        result = clothing_color(frame, [30, 40, 70, 220])
        self.assertEqual(result.get('clothing_color'), 'blue')

    def test_invalid_bbox_returns_empty(self):
        self.assertEqual(clothing_color(np.zeros((50, 50, 3), np.uint8), [0, 0, 0, 0]), {})
        self.assertEqual(clothing_color(None, [1, 2, 3, 4]), {})


if __name__ == '__main__':
    unittest.main()
