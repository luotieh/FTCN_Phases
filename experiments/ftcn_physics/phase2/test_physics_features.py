"""Numerical checks for temporal direction, suppression, and rigid compensation."""

from pathlib import Path
import unittest

import cv2
import numpy as np
import yaml

from physics_features import calculate_flow, create_flow, gradient, phase, phase_kernels, physical, residual


CONFIG = yaml.safe_load(Path(__file__).with_name("features.yaml").read_text(encoding="utf-8"))
cv2.setNumThreads(1)


class PhysicsChecks(unittest.TestCase):
    def test_residual_uses_real_predecessor_and_keeps_sign(self):
        rgb = np.zeros((3, 8, 8, 3), np.uint8)
        rgb[:, 4, 4, 0] = [200, 100, 150]
        values = residual(rgb, 1, CONFIG)
        np.testing.assert_allclose(values[:, 4, 4, 0], [-100 / 255, 50 / 255])
        np.testing.assert_allclose(residual(rgb, 0, CONFIG)[0], 0)
        np.testing.assert_array_equal(values[0], residual(rgb[:2], 1, CONFIG)[0])

    def test_gradient_keeps_sobel_difference(self):
        gray = np.zeros((3, 16, 16), np.uint8)
        gray[1, :, 8:] = 150
        values = gradient(gray, 1, CONFIG)
        self.assertGreater(values[0, 8, 7, 0], 0)
        np.testing.assert_array_equal(values[0], -values[1])
        np.testing.assert_allclose(values[..., 1], 0)

    def test_tvl1_direction_and_magnitude(self):
        rng = np.random.default_rng(17)
        source = cv2.GaussianBlur(rng.integers(0, 256, (64, 64), dtype=np.uint8), (5, 5), 0)
        translate = np.float32([[1, 0, 2], [0, 1, -1]])
        target = cv2.warpAffine(source, translate, (64, 64), borderMode=cv2.BORDER_REFLECT_101)
        field = calculate_flow(np.stack([source, target]), 1, create_flow(CONFIG))
        np.testing.assert_allclose(np.median(field[0, 12:-12, 12:-12], axis=(0, 1)), [2, -1, np.sqrt(5)], atol=0.4)

    def test_phase_flat_and_reversed_pairs(self):
        kernels = phase_kernels(CONFIG["phase"])
        values, mask = phase(np.full((2, 32, 32), 127, np.uint8), 1, kernels, CONFIG)
        self.assertFalse(mask.any())
        np.testing.assert_array_equal(values, 0)
        row = np.uint8(127 + 100 * np.cos(np.arange(64) * (2 * np.pi / 8)))
        source = np.broadcast_to(row, (64, 64))
        target = np.roll(source, 3, axis=1)
        forward, forward_mask = phase(np.stack((source, target)), 1, kernels, CONFIG)
        backward, backward_mask = phase(np.stack((target, source)), 1, kernels, CONFIG)
        np.testing.assert_array_equal(forward_mask, backward_mask)
        self.assertTrue(forward_mask.any())
        np.testing.assert_allclose(forward, backward * [1, -1, 1], atol=1e-5)
        extended, _ = phase(np.stack((source, target, target)), 1, kernels, CONFIG)
        np.testing.assert_allclose(extended[0], forward[0], atol=1e-5)

    def test_physical_subtracts_rigid_translation_and_marks_bad_landmarks(self):
        coords = np.asarray([[2, 2], [6, 2], [4, 5], [2, 8], [6, 8]], dtype=np.float32)
        delta = np.float32([2, -1])
        landmarks = np.stack((coords, coords + delta, coords + delta * 2))
        observed = np.broadcast_to(np.float32([2, -1, np.sqrt(5)]), (2, 9, 9, 3))
        field, rigid, quality = physical(observed, landmarks, np.float32([0.9, 0.9, 0]), 1, CONFIG)
        np.testing.assert_allclose(rigid[0], observed[0], atol=1e-5)
        np.testing.assert_allclose(field, 0, atol=1e-5)
        self.assertTrue(quality[0]["valid"])
        self.assertFalse(quality[1]["valid"])
        self.assertEqual(quality[1]["reason"], "missing_or_low_score_landmarks")


if __name__ == "__main__":
    unittest.main(verbosity=2)
