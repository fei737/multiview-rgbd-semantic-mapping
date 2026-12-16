"""Run the offline RGB-D demo. Requires only NumPy and the supplied observations."""
import argparse
import json
from pathlib import Path
import numpy as np

from mapping import aggregate, backproject, centers, fuse, voxel_keys
from viewer import palette, write_viewer

DATA = Path(__file__).resolve().parent / 'data'


def write_ply(path, xyz, colors, label, counts):
    header = ['ply', 'format binary_little_endian 1.0', f'element vertex {len(xyz)}']
    header.extend('property float ' + c for c in 'xyz')
    header.extend('property uchar ' + c for c in ['red', 'green', 'blue', 'label', 'views'])
    header.append('end_header')
    points = np.empty(len(xyz), dtype=[('xyz', '<f4', 3), ('rgb', 'u1', 3),
                                       ('label', 'u1'), ('views', 'u1')])
    points['xyz'], points['rgb'] = xyz, colors
    points['label'], points['views'] = label, counts
    with path.open('wb') as fp:
        fp.write(('\n'.join(header) + '\n').encode('ascii'))
        points.tofile(fp)


def accumulate(totals, gt, predictions, hit, classes):
    valid = (gt >= 0) & (gt < classes)
    for region, mask in [('all_valid', valid), ('covered_valid', valid & hit),
                         ('certain', valid & (predictions['majority'] >= 0))]:
        y = gt[mask]
        g = np.bincount(y, minlength=classes)
        for name, labels in predictions.items():
            p = labels[mask]
            intersection = np.bincount(y[p == y], minlength=classes)
            union = g + np.bincount(p[p >= 0], minlength=classes) - intersection
            stats = totals.setdefault(region, {}).setdefault(name, np.zeros((3, classes), np.int64))
            stats += np.stack([g, intersection, union])


def scores(totals):
    result = {}
    for region, methods in totals.items():
        result[region] = {}
        for method, (g, i, u) in methods.items():
            present = g > 0
            result[region][method] = dict(
                pixels=int(g.sum()), classes=int(present.sum()),
                miou_pct=round(float(np.mean(i[present] / u[present]) * 100), 4) if present.any() else None,
                accuracy_pct=round(float(i.sum() / g.sum() * 100), 4) if g.sum() else None)
    return result


def run_scene(file, size, dest, totals):
    with np.load(file, allow_pickle=False) as src:
        data = {key: src[key] for key in src.files}
    ids = data['map_ids'].tolist() + data['holdout_ids'].tolist()
    n = len(data['map_ids'])
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate frame or hold-out leakage')
    names = data['names'].tolist()
    errors = {}

    def project(i):
        world, uv = backproject(data['radius'][i], data['K'], data['rotation'][i],
                                data['translation'][i])
        if ids[i] in (0, 10):
            ref = data['position'][int(ids[i] == 10)][uv]
            good = np.isfinite(ref).all(axis=1)
            err = np.linalg.norm(world[good] - ref[good], axis=1)
            errors[str(ids[i])] = float(err.mean() * 1000)
        return voxel_keys(world, size), uv

    frames = []
    for i in range(n):
        keys, uv = project(i)
        p = data['prob'][i].transpose(1, 2, 0)[uv]
        frames.append(aggregate(keys, data['pred'][i][uv], p, data['rgb'][i][uv]))
    voxels = fuse(frames)
    del frames
    # The held-out images never contribute to a map update.
    valid = covered = 0
    local = {}
    for i in range(n, len(ids)):
        keys, uv = project(i)
        pred, hit = voxels.lookup(keys)
        pred['single'] = data['pred'][i][uv]
        pred['abstain_filled'] = np.where(pred['majority'] >= 0, pred['majority'], pred['probability'])
        valid += len(keys)
        covered += int(hit.sum())
        for stats in (local, totals):
            accumulate(stats, data['gt'][i-n][uv], pred, hit, len(names))

    dest.mkdir(parents=True, exist_ok=True)
    xyz = centers(voxels.keys, size)
    write_viewer(dest / 'index.html', xyz, voxels.rgb, voxels.soft, voxels.counts, names)
    write_ply(dest / 'rgb.ply', xyz, voxels.rgb, voxels.soft, voxels.counts)
    write_ply(dest / 'semantic.ply', xyz, palette(len(names))[voxels.soft], voxels.soft, voxels.counts)
    return dict(voxels=len(xyz), map_frames=ids[:n], holdout_frames=ids[n:],
                depth_valid=valid, covered=covered, alignment_mm=errors, metrics=scores(local))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    files = {p.stem: p for p in sorted(DATA.glob('ai_*.npz'))}
    parser.add_argument('--scene', choices=list(files))
    parser.add_argument('--voxel-size', type=float, default=0.05, help='voxel side in meters')
    parser.add_argument('--out', type=Path, default=Path('outputs'))
    args = parser.parse_args()
    if not files or not np.isfinite(args.voxel_size) or args.voxel_size <= 0:
        parser.error('Expected data/*.npz and a positive finite voxel size')
    scenes, totals = {}, {}
    for name in ([args.scene] if args.scene else files):
        dest = args.out / name
        scenes[name] = run_scene(files[name], args.voxel_size, dest, totals)
        print(name, scenes[name]['voxels'], 'voxels |', dest / 'index.html')
    coverage = sum(r['covered'] for r in scenes.values()) / sum(r['depth_valid'] for r in scenes.values())
    errors = [e for r in scenes.values() for e in r['alignment_mm'].values()]
    report = dict(voxel_m=args.voxel_size, coverage_pct=round(coverage*100, 4),
                  mean_alignment_mm=round(float(np.mean(errors)), 5),
                  metrics=scores(totals), scenes=scenes)
    path = args.out / 'summary.json'
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(f'Coverage {coverage:.2%} | geometry {np.mean(errors):.3f} mm | {path}')
    for name, score in report['metrics']['all_valid'].items():
        print(f"{name:18} mIoU {score['miou_pct']}%")


if __name__ == '__main__':
    main()
