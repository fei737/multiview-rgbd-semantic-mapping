"""Download a minimal multi-view subset of Apple Hypersim scenes via HTTP Range requests."""

import argparse
import io
from pathlib import Path
import urllib.request
import zipfile


BASE_URL = "https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes"


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url: str):
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=20) as resp:
            self.size = int(resp.headers["Content-Length"])
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, size=-1):
        if size is None or size < 0:
            end = self.size - 1
        else:
            end = min(self.pos + size - 1, self.size - 1)
        if self.pos > end:
            return b""
        req = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.pos}-{end}"}
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        self.pos += len(data)
        return data


def download_scene(scene: str, out_root: Path, cam: str, frame_ids: list[int], pos_frames: set[int]):
    url = f"{BASE_URL}/{scene}.zip"
    print(f"\n=== Scene {scene} ===", flush=True)
    rf = HTTPRangeFile(url)
    with zipfile.ZipFile(rf) as zf:
        available = set(zf.namelist())
        wanted = [
            f"{scene}/_detail/metadata_scene.csv",
            f"{scene}/_detail/metadata_cameras.csv",
            f"{scene}/_detail/{cam}/metadata_camera.csv",
            f"{scene}/_detail/{cam}/camera_keyframe_frame_indices.hdf5",
            f"{scene}/_detail/{cam}/camera_keyframe_positions.hdf5",
            f"{scene}/_detail/{cam}/camera_keyframe_orientations.hdf5",
        ]
        for fid in frame_ids:
            tag = f"frame.{fid:04d}"
            wanted.extend([
                f"{scene}/images/scene_{cam}_final_preview/{tag}.tonemap.jpg",
                f"{scene}/images/scene_{cam}_geometry_hdf5/{tag}.depth_meters.hdf5",
                f"{scene}/images/scene_{cam}_geometry_hdf5/{tag}.semantic.hdf5",
            ])
            if fid in pos_frames:
                wanted.append(
                    f"{scene}/images/scene_{cam}_geometry_hdf5/{tag}.position.hdf5"
                )

        total_bytes = 0
        downloaded = 0
        for member in wanted:
            if member not in available:
                print(f"  [skip missing] {member}", flush=True)
                continue
            dst = out_root / member
            if dst.is_file() and dst.stat().st_size > 0:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            data = zf.read(member)
            dst.write_bytes(data)
            total_bytes += len(data)
            downloaded += 1
        print(
            f"  Done {scene}: downloaded {downloaded} files ({total_bytes / 1024**2:.1f} MB)",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=["ai_001_001", "ai_001_002", "ai_001_003"],
    )
    parser.add_argument("--cam", default="cam_00")
    parser.add_argument(
        "--frames",
        type=int,
        nargs="+",
        default=[0, 2, 4, 6, 8, 10, 12, 14, 16, 18],
    )
    parser.add_argument(
        "--pos-frames",
        type=int,
        nargs="+",
        default=[0, 10],
        help="Frames for which to download position.hdf5 for 3D alignment verification",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/data/pengfei/DFormer/datasets/Hypersim_subset"),
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pos_set = set(args.pos_frames)

    for scene in args.scenes:
        download_scene(scene, args.out_dir, args.cam, args.frames, pos_set)


if __name__ == "__main__":
    main()
