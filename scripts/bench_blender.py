"""Reproducible Blender Cycles CPU benchmark on the exact shared Tri3 mesh."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import bpy
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--spp", type=int, default=16)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--tag", type=str, default="blender_cycles_cpu")
    parser.add_argument("--out-dir", type=Path, default=Path("out"))
    args = parser.parse_args()

    manifest = json.loads((args.out_dir / "scene_manifest.json").read_text())
    mesh_data = np.load(args.out_dir / "shared_tri3_mesh.npz")
    coords = np.ascontiguousarray(mesh_data["node_coords"], dtype=np.float64)
    conn = np.ascontiguousarray(mesh_data["connectivity"], dtype=np.uint64)

    assert conn.ndim == 2 and conn.shape[1] == 3
    assert hashlib.sha256(coords.tobytes()).hexdigest() == manifest["coords_sha256"]
    assert hashlib.sha256(conn.tobytes()).hexdigest() == manifest["connectivity_sha256"]

    t_setup_start = time.perf_counter()

    # Reset scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = args.spp
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 0
    scene.cycles.diffuse_bounces = 0
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 0
    scene.cycles.sample_clamp_direct = 0.0
    scene.cycles.sample_clamp_indirect = 0.0
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.filter_width = 1.0

    scene.render.threads_mode = "FIXED"
    scene.render.threads = args.threads
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = 1.0
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.view_settings.view_transform = "Raw"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    # World background (constant emission)
    world = bpy.data.worlds.new("BenchWorld")
    scene.world = world
    world.use_nodes = True
    bg_node = world.node_tree.nodes.get("Background")
    bg_rgb = manifest["background_rgb"]
    bg_node.inputs[0].default_value = (bg_rgb[0], bg_rgb[1], bg_rgb[2], 1.0)
    bg_node.inputs[1].default_value = 1.0

    # Build exact Tri3 mesh without modifying connectivity
    mesh = bpy.data.meshes.new("PlateTri3")
    mesh.from_pydata(coords.tolist(), [], conn.tolist())
    mesh.update()
    obj = bpy.data.objects.new("PlateObj", mesh)
    scene.collection.objects.link(obj)

    # Constant unlit/emission material
    mat = bpy.data.materials.new("UnlitEmission")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    out_node = nodes.new("ShaderNodeOutputMaterial")
    em_node = nodes.new("ShaderNodeEmission")
    fg_rgb = manifest["foreground_rgb"]
    em_node.inputs[0].default_value = (fg_rgb[0], fg_rgb[1], fg_rgb[2], 1.0)
    em_node.inputs[1].default_value = 1.0
    links.new(em_node.outputs[0], out_node.inputs[0])
    obj.data.materials.append(mat)

    # Pinhole camera matching Feebee: at (0,0,0) looking down -Z, vertical FOV = 20 deg
    cam_data = bpy.data.cameras.new("BenchCam")
    cam_data.type = "PERSP"
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = 24.0
    cam_data.angle_y = math.radians(float(manifest["vertical_fov_deg"]))
    cam_data.clip_start = 1e-4
    cam_data.clip_end = 1000.0
    cam_data.dof.use_dof = False
    cam_obj = bpy.data.objects.new("BenchCam", cam_data)
    cam_obj.location = tuple(manifest["camera_center"])
    cam_obj.rotation_euler = (0.0, 0.0, 0.0)  # Blender default camera looks along -Z, +Y up
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    # Output to memory (Render Result) via write_still=False
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "32"
    t_setup_s = time.perf_counter() - t_setup_start

    # Warm-up
    bpy.ops.render.render(write_still=False)

    render_times: list[float] = []
    for _ in range(args.repeats):
        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=False)
        t1 = time.perf_counter()
        render_times.append(t1 - t0)

    # Extract rendered pixels from Viewer/Render Result via temporary EXR outside timed loop
    tmp_exr = args.out_dir / f"{args.tag}_t{args.threads}.exr"
    scene.render.filepath = str(tmp_exr)
    bpy.data.images["Render Result"].save_render(str(tmp_exr))

    img = bpy.data.images.load(str(tmp_exr))
    pixels = np.array(img.pixels[:], dtype=np.float64).reshape(args.height, args.width, 4)[:, :, :3]
    pixels = np.flipud(pixels)  # Blender bottom-up -> top-down
    np.save(args.out_dir / f"{args.tag}_t{args.threads}.npy", pixels)

    median_s = float(np.median(render_times))
    total_rays = args.width * args.height * args.spp
    rays_per_s = total_rays / median_s

    summary = {
        "tag": args.tag,
        "blender_version": bpy.app.version_string,
        "threads": args.threads,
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
        "image_shape": list(pixels.shape),
        "image_mean": float(pixels.mean()),
        "image_min": float(pixels.min()),
        "image_max": float(pixels.max()),
    }
    out_json = args.out_dir / f"timing_{args.tag}_t{args.threads}.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
