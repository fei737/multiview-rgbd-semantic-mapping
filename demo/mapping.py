"""Back-project RGB-D observations and fuse per-frame predictions in world space."""
from dataclasses import dataclass
import numpy as np


def backproject(radius, K, rotation, translation):
    """Return world XYZ in meters and corresponding row/column indices."""
    v, u = np.nonzero(np.isfinite(radius) & (radius > 0))
    x = (u.astype(np.float32) - K[0, 2]) / K[0, 0]
    y = (v.astype(np.float32) - K[1, 2]) / K[1, 1]
    z = radius[v, u].astype(np.float32) / np.sqrt(1 + x*x + y*y)
    camera = np.column_stack((x*z, y*z, z))
    world = camera @ rotation.T + translation
    return world, (v, u)


def voxel_keys(xyz, size):
    """Encode three signed 21-bit voxel indices into one sortable integer."""
    if not np.isfinite(size) or size <= 0:
        raise ValueError('Voxel size must be finite and positive')
    q = np.floor(xyz / size)
    if not np.isfinite(q).all() or (q < -(1 << 20)).any() or (q >= (1 << 20)).any():
        raise ValueError('Voxel index outside the signed 21-bit range')
    x, y, z = (q.astype(np.int64) + (1 << 20)).T
    return (x << 42) | (y << 21) | z


def centers(keys, size):
    q = (keys[:, None] >> np.array([42, 21, 0])) & ((1 << 21) - 1)
    return (q - (1 << 20) + 0.5) * size


def votes(group, labels, num_groups, classes):
    hist = np.zeros((num_groups, classes), dtype=np.int32)
    valid = labels >= 0
    np.add.at(hist, (group[valid], labels[valid]), 1)
    top = hist.max(axis=1, keepdims=True)
    winner = hist.argmax(axis=1)
    winner[((hist == top).sum(axis=1) > 1) | (top[:, 0] == 0)] = -1
    return winner


def mean_by_group(group, values, counts):
    sums = np.zeros((len(counts), values.shape[1]), dtype=np.float64)
    np.add.at(sums, group, values)
    return sums / counts[:, None]


@dataclass
class Frame:
    keys: np.ndarray
    hard: np.ndarray
    prob: np.ndarray
    rgb: np.ndarray
    pixels: np.ndarray


def aggregate(keys, labels, prob, rgb):
    unique, group, pixels = np.unique(keys, return_inverse=True, return_counts=True)
    # The demo stores round(255 * p). Restore a unit sum for every pixel.
    p = prob.astype(np.float32)
    norm = p.sum(axis=1, keepdims=True)
    if np.any(norm <= 0):
        raise ValueError('Missing class probabilities')
    return Frame(unique, votes(group, labels, len(unique), p.shape[1]),
                 mean_by_group(group, p / norm, pixels),
                 mean_by_group(group, rgb, pixels), pixels)


@dataclass
class VoxelMap:
    keys: np.ndarray
    counts: np.ndarray
    rgb: np.ndarray
    hard: np.ndarray
    soft: np.ndarray
    pixel: np.ndarray

    def lookup(self, keys):
        idx = np.searchsorted(self.keys, keys)
        hit = idx < len(self.keys)
        hit[hit] = self.keys[idx[hit]] == keys[hit]
        predictions = {}
        for name, labels in [('majority', self.hard), ('probability', self.soft),
                             ('pixel_weighted', self.pixel)]:
            out = np.full(len(keys), -1, dtype=np.int32)
            out[hit] = labels[idx[hit]]
            predictions[name] = out
        return predictions, hit


def fuse(frames):
    """Each frame contributes once per cell. Also compute a pixel-weighted control."""
    keys, group, counts = np.unique(np.concatenate([f.keys for f in frames]),
                                    return_inverse=True, return_counts=True)
    probs = np.concatenate([f.prob for f in frames])
    mean_p = mean_by_group(group, probs, counts)
    hard = votes(group, np.concatenate([f.hard for f in frames]), len(keys), probs.shape[1])
    rgb = mean_by_group(group, np.concatenate([f.rgb for f in frames]), counts)
    # A common denominator doesn't affect argmax.
    pixel_sum = np.zeros_like(mean_p)
    n = np.concatenate([f.pixels for f in frames])
    np.add.at(pixel_sum, group, probs * n[:, None])
    return VoxelMap(keys, counts, np.rint(rgb).astype(np.uint8), hard,
                    mean_p.argmax(axis=1), pixel_sum.argmax(axis=1))
