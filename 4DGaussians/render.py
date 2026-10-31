#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import concurrent.futures
import csv
import glob
import json
import os
import shutil
import sys
from argparse import ArgumentParser
from time import time

import imageio
import numpy as np
import torch
import torchvision
from tqdm import tqdm

import threedgrt_tracer
from arguments import ModelParams, PipelineParams, get_combined_args, ModelHiddenParams, add_3dgrt_params, build_tracer_cfg
from gaussian_renderer import GaussianModel, render_grut
from scene import Scene
from utils.depth_vis import depth_visualizer
from utils.dof_utils import DoFWrapper
from utils.general_utils import safe_state
from utils.traj_utils import generate_views


class AsyncRenderWriter:
    """Writes PNG/NPY outputs on worker threads so rendering does not wait on disk."""

    def __init__(self, enabled=True, max_workers=4, max_pending=16):
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) if enabled else None
        self.max_pending = max_pending
        self.pending = []

    def _submit(self, fn, *args):
        if self.executor is None:
            fn(*args)
            return
        while len(self.pending) >= self.max_pending:
            self.pending.pop(0).result()
        self.pending.append(self.executor.submit(fn, *args))

    def save_image(self, image, path):
        self._submit(torchvision.utils.save_image, image.detach().cpu(), path)

    def save_uint8(self, image, path):
        self._submit(imageio.imwrite, path, image)

    def save_npy(self, array, path):
        self._submit(np.save, path, array)

    def close(self):
        try:
            while self.pending:
                self.pending.pop(0).result()
        finally:
            if self.executor is not None:
                self.executor.shutdown(wait=True)


def write_video(render_dir, out_path, fps):
    frames = [imageio.imread(f) for f in sorted(glob.glob(os.path.join(render_dir, "*.png")))]
    if frames:
        imageio.mimwrite(out_path, frames, fps=fps, codec="libx264", pixelformat="yuv420p", macro_block_size=2)
        print(f"Saved {len(frames)}-frame video to {out_path}")


def compute_aperture_radius_from_fstop(fstop, sensor_width_mm, fovx_rad):
    """Thin-lens aperture radius (m) for an f-number, with the focal length implied by the sensor width and FoVx."""
    if fstop is None or fstop <= 0:
        raise ValueError(f"fstop must be positive, got {fstop}.")
    focal_m = (sensor_width_mm / 1000.0) / (2.0 * np.tan(fovx_rad * 0.5))
    return focal_m / (2.0 * fstop)


# ---------------------------------------------------------------------------
# Camera-effect parameters of the 4D-GRT synthetic dataset (data/self/effect_params.csv)

# Fallback mapping from dataset folder names to effect_params.csv rows when no manifest is present.
EFFECT_SCENE_NAMES = {
    "ball": "warehouse_balls",
    "cube": "warehouse_cubes",
    "basketball_1": "basketball_court",
    "basketball_2": "basketball_court_bouncing",
    "lego": "livingroom_lego",
    "cat": "livingroom_cat",
    "plant": "bathroom_plant",
    "box": "bathroom_box",
}

EFFECT_DATASET_SUFFIXES = ("_pinhole_50cams", "_fisheye_50cams", "_dof_50cams", "_rollingshutter_50cams")
EFFECT_DATASET_NAMES = {"fisheye": "fisheye", "dof": "dof", "rolling_shutter": "rollingshutter"}


def is_effect_dataset(source_path):
    return os.path.basename(os.path.normpath(source_path)).endswith(EFFECT_DATASET_SUFFIXES)


def find_upwards(source_path, filename):
    current = os.path.abspath(source_path)
    while True:
        candidate = os.path.join(current, filename)
        if os.path.isfile(candidate):
            return candidate
        parent = os.path.dirname(current)
        if parent == current:
            return None
        current = parent


def resolve_effect_scene_name(source_path):
    name = os.path.basename(os.path.normpath(source_path))
    for suffix in EFFECT_DATASET_SUFFIXES:
        if name.endswith(suffix):
            name = name[:-len(suffix)]
    manifest_path = find_upwards(source_path, "self_dataset_manifest.json")
    if manifest_path:
        with open(manifest_path, "r", encoding="utf-8") as f:
            scene_info = json.load(f).get("scenes", {}).get(name)
        if isinstance(scene_info, dict) and scene_info.get("effect_param_scene"):
            return scene_info["effect_param_scene"]
    return EFFECT_SCENE_NAMES.get(name, name)


def load_effect_params(csv_path, scene_name):
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if not row or row[0] != scene_name:
                continue
            value = lambda index: float(row[index])
            return {
                "sensor_size_mm": value(3),
                "dof_focus_z": value(5),
                "dof_fstop": value(6),
                "rolling_num_frames": int(round(value(11))),
                "rolling_fps": int(round(value(13))),
                "fisheye_radial_coeffs": [-value(i) for i in range(15, 20)],
                "fisheye_fov": value(20),
            }
    raise ValueError(f"Scene {scene_name} was not found in effect params CSV: {csv_path}")


def apply_effect_defaults(args, explicit_args):
    """Turn --effect into renderer settings. Flags given on the command line always win."""
    if args.effect == "none":
        return

    def set_default(key, value):
        if key not in explicit_args:
            setattr(args, key, value)
            explicit_args.add(key)

    # Models are trained on <scene>_pinhole_50cams; take the ground truth of an effect from its sibling dataset.
    source_path = os.path.normpath(args.source_path)
    if source_path.endswith("_pinhole_50cams"):
        effect_source = source_path[:-len("_pinhole_50cams")] + "_" + EFFECT_DATASET_NAMES[args.effect] + "_50cams"
        if os.path.isdir(effect_source):
            print(f"Using the ground truth of {effect_source}")
            args.source_path = effect_source
    if not args.output_postfix:
        args.output_postfix = "_" + args.effect

    effect_params = None
    if is_effect_dataset(args.source_path):
        csv_path = args.effect_params_csv or find_upwards(args.source_path, "effect_params.csv")
        if csv_path:
            scene_name = resolve_effect_scene_name(args.source_path)
            effect_params = load_effect_params(csv_path, scene_name)
            print(f"Using effect parameters for {scene_name} from {csv_path}.")
        else:
            print("WARNING: no effect_params.csv was found; using built-in effect defaults.")

    if args.effect == "fisheye":
        set_default("trace_cam_type", "fisheye")
        if effect_params is not None:
            set_default("radial_coeffs", effect_params["fisheye_radial_coeffs"])
            set_default("fisheye_fov", effect_params["fisheye_fov"])
            set_default("sensor_width_mm", effect_params["sensor_size_mm"])
            set_default("sensor_height_mm", effect_params["sensor_size_mm"])
    elif args.effect == "rolling_shutter":
        set_default("use_rolling_shutter", True)
        set_default("shutter_type", "rolling_tb")
        if effect_params is not None:
            set_default("rolling_shutter_num_frames", effect_params["rolling_num_frames"])
            set_default("rolling_shutter_fps", effect_params["rolling_fps"])
    elif args.effect == "dof":
        set_default("use_dof", True)
        if effect_params is not None:
            set_default("dof_focus_z", effect_params["dof_focus_z"])
            set_default("dof_fstop", effect_params["dof_fstop"])
            set_default("sensor_width_mm", effect_params["sensor_size_mm"])
            set_default("sensor_height_mm", effect_params["sensor_size_mm"])


# ---------------------------------------------------------------------------

def render_set(model_path, name, iteration, views, gaussians, background, cam_type, tracer,
               trace_cam_type="pinhole", radial_coeffs=[0.0, 1.0, 0.03, 0.001, 0.0], fisheye_fov=180.0,
               sensor_width_mm=36.0, sensor_height_mm=36.0, shutter_type="global",
               rolling_shutter_cfg=None, dof_cfg=None, render_depth=False, composite_video=False, composite_fps=30,
               fps_test_render=False, fps_warmup_frames=5, fps_num_frames=50):
    if fps_test_render and fps_warmup_frames + fps_num_frames > len(views):
        raise ValueError("--fps_warmup_frames + --fps_num_frames must not exceed the number of rendered views")

    # DoF: the aperture follows the f-number (optionally swept over the sequence), the focus distance the focus sweep
    dof = None
    current_fstop = None
    if dof_cfg is not None:
        dof = DoFWrapper(
            spp=dof_cfg["spp"],
            aperture_size_sweep=(0.0, 0.0),
            focus_z_sweep=dof_cfg["focus_z_sweep"],
            num_frames=len(views),
        )
        current_fstop = dof_cfg["fstop_sweep"][0]

    output_root = os.path.join(model_path, name, "ours_{}".format(iteration))
    render_path = os.path.join(output_root, "renders")
    gts_path = os.path.join(output_root, "gt")
    depth_path = os.path.join(output_root, "depths")
    depth_raw_path = os.path.join(output_root, "depth_raw")
    has_gt = name.startswith("train") or name.startswith("test")

    if fps_test_render:
        print("FPS test render mode: no images are written.")
    else:
        for path in (render_path, gts_path):
            if os.path.exists(path):
                shutil.rmtree(path)
        for path in (render_path, gts_path, depth_path, depth_raw_path):
            os.makedirs(path, exist_ok=True)
    writer = AsyncRenderWriter(enabled=not fps_test_render)

    print("point nums:", gaussians._xyz.shape[0])
    time1 = time()
    timed_start = None
    timed_frames = 0
    try:
        for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
            if fps_test_render and idx >= fps_warmup_frames + fps_num_frames:
                break
            if fps_test_render and idx == fps_warmup_frames:
                torch.cuda.synchronize()
                timed_start = time()

            gaussians._deformation.deformation_net.zero_flag = True
            if dof is not None:
                dof.set_aperture_size(compute_aperture_radius_from_fstop(current_fstop, sensor_width_mm, view.FoVx))
            rendering_pkg = render_grut(
                view, gaussians, tracer, bg_color=background, cam_type=cam_type,
                trace_cam_type=trace_cam_type, radial_coeffs=radial_coeffs, fisheye_fov=fisheye_fov,
                sensor_width_mm=sensor_width_mm, sensor_height_mm=sensor_height_mm,
                shutter_type=shutter_type, dof=dof,
                use_rolling_shutter=rolling_shutter_cfg is not None, rolling_shutter_cfg=rolling_shutter_cfg,
                dof_spp_chunk_size=0 if dof_cfg is None else dof_cfg["spp_chunk_size"],
            )

            if not fps_test_render:
                rendering = torch.clamp(rendering_pkg["render"], 0, 1).cpu()
                writer.save_image(rendering, os.path.join(render_path, '{0:05d}'.format(idx) + ".png"))
                if has_gt:
                    writer.save_image(view.original_image[0:3, :, :], os.path.join(gts_path, '{0:05d}'.format(idx) + ".png"))
                if render_depth:
                    depth = rendering_pkg["depth"]
                    depth_np = depth.reshape(depth.shape[1], depth.shape[2]).detach().cpu().numpy()
                    opacity = rendering_pkg["opacity"]
                    opacity_np = opacity.reshape(opacity.shape[1], opacity.shape[2]).detach().cpu().numpy()
                    depth_vis = (depth_visualizer(depth_np, opacity_np) * 255).astype(np.uint8)
                    writer.save_uint8(depth_vis, os.path.join(depth_path, '{0:05d}'.format(idx) + ".png"))
                    writer.save_npy(depth_np.astype(np.float32), os.path.join(depth_raw_path, '{0:05d}'.format(idx) + ".npy"))

            if dof is not None:
                if dof.can_advance():
                    dof.advance()
                else:
                    dof.reset_all()
                start_fstop, end_fstop = dof_cfg["fstop_sweep"]
                current_fstop = (end_fstop - start_fstop) * dof.current_frame / dof.num_frames + start_fstop

            if fps_test_render and idx >= fps_warmup_frames:
                timed_frames += 1
    finally:
        writer.close()

    if fps_test_render:
        torch.cuda.synchronize()
        elapsed = max(time() - timed_start, 1e-8)
        print(f"BENCHMARK_FPS frames={timed_frames} elapsed_sec={elapsed:.6f} fps={timed_frames / elapsed:.3f}")
        return
    print("FPS:", (len(views) - 1) / max(time() - time1, 1e-8))

    if composite_video:
        write_video(render_path, os.path.join(output_root, "video_rgb.mp4"), composite_fps)
        if render_depth:
            write_video(depth_path, os.path.join(output_root, "video_depth.mp4"), composite_fps)


def render_sets(dataset : ModelParams, hyperparam, iteration : int, skip_train : bool, skip_test : bool, skip_video: bool, skip_custom: bool,
                tracer_cfg, output_postfix="", custom_render_cfg=None, rolling_shutter_cfg=None,
                skip_load_train=False, skip_load_test=False, skip_load_video=False, **render_kwargs):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree, hyperparam)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False,
                      load_train=(not skip_load_train), load_test=(not skip_load_test), load_video=(not skip_load_video))
        cam_type = scene.dataset_type
        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        tracer = threedgrt_tracer.Tracer(tracer_cfg)

        if rolling_shutter_cfg is not None:
            # exposure time of one frame in the [0, 1] time range of the scene
            real_shutter_time = rolling_shutter_cfg["nframe_per_shutter"] / rolling_shutter_cfg["shutter_fps"]
            rolling_shutter_cfg["shutter_time"] = real_shutter_time / scene.maxtime
            rolling_shutter_cfg["maxtime"] = scene.maxtime

        def run(name, views):
            render_set(dataset.model_path, f"{name}{output_postfix}", scene.loaded_iter, views, gaussians, background, cam_type, tracer,
                       rolling_shutter_cfg=rolling_shutter_cfg, **render_kwargs)

        if not skip_train:
            print("Rendering train set...")
            run("train", scene.getTrainCameras())
        if not skip_test:
            print("Rendering test set...")
            run("test", scene.getTestCameras())
        if not skip_video:
            print("Rendering video set...")
            run("video", scene.getVideoCameras())
        if not skip_custom:
            # a camera trajectory starting from the first test view; under rolling shutter, consecutive views
            # are one exposure apart and each view remembers the previous pose for in-exposure camera motion
            views = generate_views(
                first_view_cam=scene.getTestCameras()[0],
                num_views=custom_render_cfg["num_views"],
                mode=custom_render_cfg["mode"],
                maxtime=scene.maxtime,
                spiral_cfg=custom_render_cfg["spiral_cfg"],
                linear_cfg=custom_render_cfg["linear_cfg"],
                rotation_cfg=custom_render_cfg["rotation_cfg"],
                rolling_shutter_cfg=rolling_shutter_cfg,
            )
            print("Rendering custom trajectory...")
            run("custom", views)


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    hyperparam = ModelHiddenParams(parser)
    add_3dgrt_params(parser)

    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--skip_video", action="store_true")
    parser.add_argument("--skip_load_train", action="store_true", help="Skip loading training cameras")
    parser.add_argument("--skip_load_test", action="store_true", help="Skip loading test cameras")
    parser.add_argument("--skip_load_video", action="store_true", help="Skip loading video cameras")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--configs", type=str)
    parser.add_argument("--output_postfix", type=str, default="", help="Postfix for the output split folders (default: _<effect>, e.g. test_fisheye).")
    parser.add_argument("--effect", type=str, default="none", choices=["none", "fisheye", "rolling_shutter", "dof"],
                        help="Camera-effect preset. On the 4D-GRT synthetic dataset its parameters are read from effect_params.csv.")
    parser.add_argument("--effect_params_csv", type=str, default=None, help="Effect parameter CSV (default: the effect_params.csv above --source_path).")

    # custom camera trajectories, starting from the first test view
    parser.add_argument("--render_custom", action="store_true", help="Render a custom camera trajectory.")
    parser.add_argument("--num_custom_views", type=int, default=100, help="Number of custom views to render.")
    parser.add_argument("--custom_view_mode", type=str, default="spiral", choices=["spiral", "linear", "rotation"])
    parser.add_argument("--custom_linear_direction", type=str, default="horizontal", choices=["horizontal", "vertical", "dolly"])
    parser.add_argument("--custom_linear_distance", type=float, default=1.0, help="Peak-to-peak distance of the linear trajectory.")
    parser.add_argument("--custom_linear_n_cycles", type=int, default=1, help="Back-and-forth cycles of the linear trajectory.")
    parser.add_argument("--custom_spiral_n_rotations", type=int, default=2, help="Rotations of the spiral trajectory.")
    parser.add_argument("--custom_rotation_axis", type=str, default="y", choices=["x", "y", "z"], help="Camera-space axis of the rotation trajectory.")
    parser.add_argument("--custom_rotation_degrees", type=int, default=360, help="Peak-to-peak angle of the rotation trajectory.")
    parser.add_argument("--custom_rotation_n_cycles", type=int, default=1, help="Back-and-forth cycles of the rotation trajectory.")

    # fisheye
    parser.add_argument("--trace_cam_type", type=str, default="pinhole", choices=["pinhole", "fisheye"])
    parser.add_argument("--fisheye_fov", type=float, default=180.0, help="Fisheye field of view in degrees.")
    parser.add_argument('--radial_coeffs', nargs=5, type=float, metavar=('k0', 'k1', 'k2', 'k3', 'k4'), default=[0.0, 1.0, 0.03, 0.001, 0.0],
                        help='Blender lens polynomial coefficients k0..k4 (degrees, mm-domain).')
    parser.add_argument("--sensor_width_mm", type=float, default=36.0, help="Sensor width in millimeters (fisheye rays and DoF aperture).")
    parser.add_argument("--sensor_height_mm", type=float, default=36.0, help="Sensor height in millimeters.")

    # depth of field
    parser.add_argument("--use_dof", action="store_true", help="Render depth of field.")
    parser.add_argument("--dof_spp", type=int, default=16, help="Lens samples per pixel.")
    parser.add_argument("--dof_spp_chunk_size", type=int, default=0, help="Trace the lens samples in chunks of this size to reduce memory; 0 traces all at once.")
    parser.add_argument("--dof_fstop", type=float, default=0.5, help="F-number; the aperture radius follows from the sensor width and FoVx.")
    parser.add_argument("--dof_focus_z", type=float, default=1.0, help="Focus distance.")
    parser.add_argument('--dof_fstop_sweep', nargs=2, type=float, metavar=('START', 'END'), default=None,
                        help='Sweep the f-number linearly over the rendered sequence.')
    parser.add_argument('--dof_focus_z_sweep', nargs=2, type=float, metavar=('START', 'END'), default=None,
                        help='Sweep the focus distance linearly over the rendered sequence.')

    # rolling shutter
    parser.add_argument("--use_rolling_shutter", action="store_true", help="Render rolling shutter.")
    parser.add_argument("--shutter_type", type=str, default="global", choices=["global", "rolling_tb", "rolling_bt", "rolling_lr", "rolling_rl"],
                        help="Readout direction: top-to-bottom, bottom-to-top, left-to-right or right-to-left.")
    parser.add_argument("--rolling_shutter_fps", type=int, default=24, help="Frame rate of the scene time in frames per second.")
    parser.add_argument("--rolling_shutter_num_frames", type=int, default=5, help="Readout time of one image, in frames.")
    parser.add_argument("--rolling_shutter_row_chunk_size", type=int, default=1, help="Rows (or columns) traced together at one time.")
    parser.add_argument("--rolling_shutter_rebuild_every", type=int, default=1, help="Rebuild the BVH every N row chunks.")
    parser.add_argument("--rolling_shutter_state_batch_size", type=int, default=1, help="Deform the Gaussians for this many row times at once.")

    # outputs
    parser.add_argument("--render_depth", action="store_true", help="Also write depth maps (PNG visualizations and raw .npy).")
    parser.add_argument("--composite_video", action="store_true", help="Also write video_rgb.mp4 from the rendered frames.")
    parser.add_argument("--composite_fps", type=int, default=30, help="Frame rate of the composite video.")
    parser.add_argument("--fps_test_render", action="store_true", help="Measure rendering FPS only; no images are written.")
    parser.add_argument("--fps_warmup_frames", type=int, default=5, help="Frames excluded from the FPS timing.")
    parser.add_argument("--fps_num_frames", type=int, default=50, help="Frames timed for the FPS measurement.")

    args = get_combined_args(parser)
    for action in parser._actions:  # get_combined_args drops options whose default is None
        if not hasattr(args, action.dest):
            setattr(args, action.dest, action.default)
    from utils.params_utils import collect_explicit_cli_args
    explicit_args = collect_explicit_cli_args(parser, sys.argv[1:])
    apply_effect_defaults(args, explicit_args)

    if args.configs and not os.path.isfile(args.configs):
        raise FileNotFoundError(f"Training config {args.configs} (from cfg_args) not found; pass it with --configs.")
    if args.configs:
        import mmcv
        from utils.params_utils import merge_hparams
        config = mmcv.Config.fromfile(args.configs)
        args = merge_hparams(args, config, explicit_args=explicit_args)

    tracer_cfg = build_tracer_cfg(args)

    dof_cfg = None
    if args.use_dof:
        dof_cfg = {
            "spp": args.dof_spp,
            "spp_chunk_size": args.dof_spp_chunk_size,
            "fstop_sweep": tuple(args.dof_fstop_sweep) if args.dof_fstop_sweep else (args.dof_fstop, args.dof_fstop),
            "focus_z_sweep": tuple(args.dof_focus_z_sweep) if args.dof_focus_z_sweep else (args.dof_focus_z, args.dof_focus_z),
        }
        print(f"Depth of field: f-number {dof_cfg['fstop_sweep']}, focus distance {dof_cfg['focus_z_sweep']}, {args.dof_spp} spp")

    rolling_shutter_cfg = None
    if args.use_rolling_shutter:
        print(f"Rolling shutter: {args.shutter_type}, readout of {args.rolling_shutter_num_frames} frames at {args.rolling_shutter_fps} FPS")
        rolling_shutter_cfg = {
            "shutter_fps": args.rolling_shutter_fps,
            "nframe_per_shutter": args.rolling_shutter_num_frames,
            "row_chunk_size": args.rolling_shutter_row_chunk_size,
            "rebuild_every": args.rolling_shutter_rebuild_every,
            "state_batch_size": args.rolling_shutter_state_batch_size,
        }

    custom_view_cfgs = None
    if args.render_custom:
        custom_view_cfgs = {
            "num_views": args.num_custom_views,
            "mode": args.custom_view_mode,
            "spiral_cfg": {"n_rotations": args.custom_spiral_n_rotations},
            "linear_cfg": {
                "direction": args.custom_linear_direction,
                "distance": args.custom_linear_distance,
                "n_cycles": args.custom_linear_n_cycles,
            },
            "rotation_cfg": {
                "axis": args.custom_rotation_axis,
                "degrees": args.custom_rotation_degrees,
                "n_cycles": args.custom_rotation_n_cycles,
            },
        }

    print("Rendering " , args.model_path)
    # Initialize system state (RNG)
    safe_state(args.quiet)
    render_sets(model.extract(args), hyperparam.extract(args), args.iteration, args.skip_train, args.skip_test, args.skip_video,
                skip_custom=(not args.render_custom), tracer_cfg=tracer_cfg, output_postfix=args.output_postfix,
                custom_render_cfg=custom_view_cfgs, rolling_shutter_cfg=rolling_shutter_cfg,
                skip_load_train=args.skip_load_train, skip_load_test=args.skip_load_test, skip_load_video=args.skip_load_video,
                trace_cam_type=args.trace_cam_type, radial_coeffs=args.radial_coeffs, fisheye_fov=args.fisheye_fov,
                sensor_width_mm=args.sensor_width_mm, sensor_height_mm=args.sensor_height_mm, shutter_type=args.shutter_type,
                dof_cfg=dof_cfg, render_depth=args.render_depth,
                composite_video=args.composite_video, composite_fps=args.composite_fps,
                fps_test_render=args.fps_test_render, fps_warmup_frames=args.fps_warmup_frames, fps_num_frames=args.fps_num_frames)
