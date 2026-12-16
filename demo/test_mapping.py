"""Run with python -m unittest -v inside demo/."""
import unittest
import numpy as np

from mapping import aggregate, backproject, centers, fuse, voxel_keys
from run import DATA, accumulate, scores


class MappingTests(unittest.TestCase):
    def test_radial_depth_and_two_cameras(self):
        # Pixel u=1 at range sqrt(2) and u=0 at range 1 see the same point.
        a, uv = backproject(np.array([[0., np.sqrt(2), np.inf, np.nan]]),
                            np.eye(3), np.eye(3), np.zeros(3))
        b, _ = backproject(np.ones((1, 1)), np.eye(3), np.eye(3), np.array([1., 0., 0.]))
        np.testing.assert_allclose(a, b, atol=1e-6)
        np.testing.assert_array_equal(uv[1], [1])

    def test_signed_cells(self):
        pts = np.array([[-0.001, 0.01, 0.07], [0.01, 0.01, 0.07]])
        keys = voxel_keys(pts, 0.05)
        np.testing.assert_allclose(centers(keys, 0.05), [[-0.025, 0.025, 0.075],
                                                        [0.025, 0.025, 0.075]])
        with self.assertRaises(ValueError):
            voxel_keys(pts, 0.)
        with self.assertRaises(ValueError):
            voxel_keys(np.array([[2**20, 0, 0]]), 1.)

    def test_equal_frame_weight_and_ties(self):
        def frame(n, p):
            prob = np.tile(p, (n, 1))
            return aggregate(np.full(n, 7), prob.argmax(1), prob, np.zeros((n, 3)))
        grid = fuse([frame(9, [6, 4]), frame(1, [1, 9])])
        pred, hit = grid.lookup(np.array([2, 7, 9]))
        self.assertEqual(hit.tolist(), [False, True, False])
        self.assertEqual(pred['majority'].tolist(), [-1, -1, -1])
        self.assertEqual(pred['probability'].tolist(), [-1, 1, -1])
        self.assertEqual(pred['pixel_weighted'].tolist(), [-1, 0, -1])
        self.assertEqual(grid.counts.tolist(), [2])

    def test_unknowns_are_misses(self):
        totals = {}
        y = np.array([0, 0, 1, 255])
        pred = dict(majority=np.array([0, -1, 1, 0]))
        accumulate(totals, y, pred, np.array([True, False, True, True]), 2)
        stats = scores(totals)
        self.assertEqual(stats['all_valid']['majority']['miou_pct'], 75.)
        self.assertEqual(stats['covered_valid']['majority']['miou_pct'], 100.)

    def test_sample_geometry(self):
        with np.load(DATA / 'ai_001_001.npz', allow_pickle=False) as d:
            self.assertFalse(set(d['map_ids']) & set(d['holdout_ids']))
            i = len(d['map_ids']) + d['holdout_ids'].tolist().index(10)
            world, uv = backproject(d['radius'][i], d['K'], d['rotation'][i], d['translation'][i])
            error = np.linalg.norm(world - d['position'][1][uv], axis=1)
            self.assertLess(np.nanmean(error), 0.002)
            # Original pixel (333, 526) sampled at stride 4 with offset (1, 2).
            point = world[(uv[0] == 131) & (uv[1] == 83)]
            np.testing.assert_array_equal(np.floor(point / 0.05), [[21, -38, 9]])


if __name__ == '__main__':
    unittest.main()
