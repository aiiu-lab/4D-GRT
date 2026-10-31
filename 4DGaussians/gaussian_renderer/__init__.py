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

# 4D Gaussian ray tracing through the 3DGRT backend. The camera-effect logic
# (fisheye rays, depth of field, rolling shutter) lives in the forked 3DGRUT
# package (`threedgrut_gaussian_adapter`); this module converts 4DGaussians
# cameras and deformed Gaussians into its inputs.

import torch
from scene.gaussian_model import GaussianModel
from threedgrut_gaussian_adapter.adapters.fourdgs import (
    camera_state_from_fourdgs,
    gaussian_state_from_fourdgs,
    gaussian_states_from_fourdgs,
)
from threedgrut_gaussian_adapter.effects import RenderEffects, RollingShutterConfig
from threedgrut_gaussian_adapter.renderer import render_gaussian_state, render_rolling_shutter


def render_grut(viewpoint_camera, pc : GaussianModel, tracer, bg_color : torch.Tensor = None, stage="fine", cam_type=None, rebuild=True,
                trace_cam_type="pinhole", radial_coeffs=[0.0, 1.0, 0.03, 0.001, 0.0], fisheye_fov=180.0,
                sensor_width_mm=36.0, sensor_height_mm=36.0, shutter_type="global", dof=None, use_rolling_shutter=False, rolling_shutter_cfg=None,
                cache_camera_batches=True, dof_spp_chunk_size=0):
    """Render one view with the 3DGRT tracer.

    trace_cam_type/radial_coeffs/fisheye_fov/sensor_*_mm select pinhole or fisheye rays, `dof` is a
    utils.dof_utils.DoFWrapper (or None), and use_rolling_shutter renders the image in row/column chunks
    whose deformation time (and camera pose, along custom trajectories) follows the shutter.
    """
    camera_state = camera_state_from_fourdgs(viewpoint_camera)
    effects = RenderEffects(
        trace_camera_type=trace_cam_type,
        radial_coeffs=radial_coeffs,
        fisheye_fov_deg=fisheye_fov,
        sensor_width_mm=sensor_width_mm,
        sensor_height_mm=sensor_height_mm,
        dof=dof,
        shutter_type=shutter_type,
        cache_camera_batches=cache_camera_batches,
        dof_spp_chunk_size=dof_spp_chunk_size,
    )
    if use_rolling_shutter:
        rolling_cfg = rolling_shutter_cfg or {}
        rs_cfg = RollingShutterConfig(
            shutter_type=shutter_type,
            shutter_time=rolling_cfg.get("shutter_time", 0.05),
            maxtime=rolling_cfg.get("maxtime", 1.0),
            row_chunk_size=rolling_cfg.get("row_chunk_size", 1),
            rebuild_every=rolling_cfg.get("rebuild_every", 128),
            state_batch_size=rolling_cfg.get("state_batch_size", 1),
        )
        effects.rolling_shutter = rs_cfg
        return render_rolling_shutter(
            tracer,
            lambda time_value: gaussian_state_from_fourdgs(pc, viewpoint_camera, stage=stage, time_value=time_value),
            camera_state,
            effects,
            rs_cfg,
            bg_color=bg_color,
            rebuild=rebuild,
            states_at_times=lambda time_values: gaussian_states_from_fourdgs(pc, viewpoint_camera, stage=stage, time_values=time_values),
        )

    gaussian_state = gaussian_state_from_fourdgs(pc, viewpoint_camera, stage=stage)
    return render_gaussian_state(
        tracer,
        gaussian_state,
        camera_state,
        effects=effects,
        bg_color=bg_color,
        rebuild=rebuild,
    )
