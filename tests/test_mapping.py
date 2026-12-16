"""Unit tests for geometry backprojection, voxel packing, fusion, and metrics."""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from fusion import average_probabilities, majority_vote
from geometry import backproject, camera_to_world, voxel_indices
from hypersim_io import map_hypersim_nyu40, radial_to_z_depth
from metrics import class_iou
from run_mapping import pack_voxel_keys, unpack_voxel_keys


class TestSemanticMapping(unittest.TestCase):
    def test_radial_to_z_and_backproject(self):
        K = torch.eye(3, dtype=torch.float32)
        # Pixel (u=1, v=0) has ray (1, 0, 1) with norm sqrt(2); radial dist sqrt(2) -> z = 1.0
        radial = np.array([[0.0, np.sqrt(2.0), np.inf, np.nan]], dtype=np.float32)
        depth_z = torch.from_numpy(radial_to_z_depth(radial, K))
        pts_cam, uv = backproject(depth_z, K)
        self.assertEqual(pts_cam.shape, (1, 3))
        np.testing.assert_allclose(pts_cam.numpy(), [[1.0, 0.0, 1.0]], atol=1e-5)
        self.assertEqual(uv[0].tolist(), [1, 0])

    def test_camera_to_world_and_negative_voxels(self):
        pts_cam = torch.tensor([[-0.001, 0.01, 0.07], [0.01, 0.01, 0.07]], dtype=torch.float32)
        pts_w = camera_to_world(pts_cam, torch.eye(3), torch.zeros(3))
        idx = voxel_indices(pts_w, 0.05).numpy()
        np.testing.assert_array_equal(idx, [[-1, 0, 1], [0, 0, 1]])
        packed = pack_voxel_keys(idx)
        unpacked = unpack_voxel_keys(packed)
        np.testing.assert_array_equal(unpacked, idx)

    def test_majority_and_probability_fusion(self):
        self.assertEqual(majority_vote([0, 2, 0]), 0)
        self.assertEqual(majority_vote([0, 2]), -1)  # tie -> -1
        self.assertEqual(majority_vote([]), -1)

        probs = torch.tensor([
            [0.55, 0.00, 0.45],
            [0.55, 0.00, 0.45],
            [0.10, 0.00, 0.90],
        ], dtype=torch.float32)
        avg = average_probabilities(probs)
        self.assertEqual(int(torch.argmax(avg).item()), 2)

    def test_nyu40_mapping_and_class_iou(self):
        raw = np.array([[-1, 0, 1, 40, 41]], dtype=np.int32)
        mapped = map_hypersim_nyu40(raw)
        np.testing.assert_array_equal(mapped, [[255, 255, 0, 39, 255]])

        gt = torch.tensor([[0, 0, 1, 255]], dtype=torch.int64)
        pred = torch.tensor([[0, -1, 1, 0]], dtype=torch.int64)
        valid = (gt >= 0) & (gt < 2)
        inter0, union0, iou0 = class_iou(pred, gt, valid, 0)
        self.assertEqual((inter0, union0), (1, 2))
        self.assertAlmostEqual(iou0, 0.5)


if __name__ == "__main__":
    unittest.main()
