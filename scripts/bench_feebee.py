"""Reproducible Feebee benchmark script on the ex3a Tri3 plate-with-hole scene."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

import pyvale.data as dataset
from pyvale.feebee.rtcamera import Camera
from pyvale.feebee.rtmesh import simdata_to_rtmesh
from pyvale.render import Feebee, FeebeeConfig, Scene3D


def build_shared_mesh() -> tuple[object, dict[str, object]]:
    """Load and position the ex3a Tri3 mesh and compute manifest metadata."""
    data_path = dataset.render_mechanical_3d_path()
    plate_mesh = simdata_to_rtmesh(
        data_path,
        target_size=0.4,
        size_axis="Y",
        world_position=np.array([0.0, 0.0, -1.5]),
        anchor="CENTER",
    )
    plate_mesh.node_coords_over_time = np.ascontiguousarray(
        plate_mesh.node_coords_over_time[:1], dtype=np.float64
    )
    plate_mesh.timestep_count = 1
    coords = np.ascontiguousarray(plate_mesh.node_coords, dtype=np.float64)
    conn = np.ascontiguousarray(plate_mesh.connectivity, dtype=np.uint64)
    assert conn.ndim == 2 and conn.shape[1] == 3, f"Expected Tri3, got {conn.shape}"

    manifest = {
        "example_source": "src/pyvale/examples/render3d/ex3a_feebee_basic_scene.py",
        "dataset_path": str(data_path),
        "element_type": "TRI3",
        "node_count": int(coords.shape[0]),
        "face_count": int(conn.shape[0]),
        "coords_sha256": hashlib.sha256(coords.tobytes()).hexdigest(),
        "connectivity_sha256": hashlib.sha256(conn.tobytes()).hexdigest(),
        "foreground_rgb": [0.25, 0.42, 0.62],
        "background_rgb": [0.7, 0.7, 0.7],
        "camera_center": [0.0, 0.0, 0.0],
        "camera_target": [0.0, 0.0, -1.0],
        "vertical_fov_deg": 20.0,
    }
    return plate_mesh, manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--spp", type=int, default=16)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--tag", type=str, default="feebee_original")
    parser.add_argument("--out-dir", type=Path, default=Path("out"))
    args = parser.parse_args()

    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t_setup_start = time.perf_counter()
    plate_mesh, manifest = build_shared_mesh()
    plate_mesh.set_colour(
        np.array(manifest["foreground_rgb"], dtype=np.float64),
        material_type="UNLIT",
    )
    camera = Camera(
        image_width=args.width,
        image_height=args.height,
        camera_center=np.array(manifest["camera_center"], dtype=np.float64),
        point_camera_target=np.array(manifest["camera_target"], dtype=np.float64),
        angle_vertical_view=float(manifest["vertical_fov_deg"]),
    )
    scene = Scene3D(cameras=[camera], meshes=[plate_mesh])
    config = FeebeeConfig(
        background_colour=np.array(manifest["background_rgb"], dtype=np.float64),
        antialiasing_samples=args.spp,
        min_samples=args.spp,
        adaptive_error_threshold=0.0,
        shading="FLAT",
        max_depth=1,
        output_dir=args.out_dir / f"img_{args.tag}",
        print_level=0,
    )
    renderer = Feebee(
        config,
        frame_index=args.frame_index,
        omp_thread_count=args.threads,
    )
    t_setup_s = time.perf_counter() - t_setup_start

    # Save shared mesh arrays and manifest for Blender
    np.savez(
        args.out_dir / "shared_tri3_mesh.npz",
        node_coords=np.ascontiguousarray(plate_mesh.node_coords, dtype=np.float64),
        connectivity=np.ascontiguousarray(plate_mesh.connectivity, dtype=np.uint64),
    )
    (args.out_dir / "scene_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )

    # Warm-up render
    _ = renderer.render(scene)

    render_times: list[float] = []
    last_img = None
    frame_count = 1
    for _ in range(args.repeats):
        t0 = time.perf_counter()
        result = renderer.render(scene)
        t1 = time.perf_counter()
        render_times.append(t1 - t0)
        frame_count = int(result.images.shape[0])
        last_img = result.images[0]

    # Save last image as npy for silhouette/pixel comparison
    img_arr = np.asarray(last_img, dtype=np.float64)
    np.save(args.out_dir / f"{args.tag}_t{args.threads}.npy", img_arr)

    median_s = float(np.median(render_times))
    total_rays = frame_count * args.width * args.height * args.spp
    rays_per_s = total_rays / median_s

    summary = {
        "tag": args.tag,
        "threads": args.threads,
        "frames": frame_count,
        "width": args.width,
        "height": args.height,
        "spp": args.spp,
        "repeats": args.repeats,
        "setup_s": t_setup_s,
        "render_times_s": render_times,
        "median_render_s": median_s,
        "min_render_s": float(min(render_times)),
        "max_render_s": float(max(render_times)),
        "primary_rays_per_s": rays_per_s,
        "image_shape": list(img_arr.shape),
        "image_mean": float(img_arr.mean()),
        "image_min": float(img_arr.min()),
        "image_max": float(img_arr.max()),
    }
    out_json = args.out_dir / f"timing_{args.tag}_t{args.threads}.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
