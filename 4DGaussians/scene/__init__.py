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

import os
from utils.system_utils import searchForMaxIteration
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.gaussian_model import GaussianModel
from scene.dataset import FourDGSdataset
from arguments import ModelParams
from scene.dataset_readers import add_points
import numpy as np
from utils.graphics_utils import BasicPointCloud


def _camera_center_from_info(cam_info):
    return -cam_info.R @ cam_info.T


def _camera_look_from_info(cam_info):
    return cam_info.R[:, 2]


def _build_single_point_cloud_from_cameras(scene_info):
    ref_cams = []
    for cam_list in (scene_info.train_cameras, scene_info.test_cameras, scene_info.video_cameras):
        if cam_list:
            ref_cams.extend(cam_list)

    if ref_cams:
        cam_positions = np.asarray([_camera_center_from_info(ci) for ci in ref_cams], dtype=np.float32)
        cam_looks = np.asarray([_camera_look_from_info(ci) for ci in ref_cams], dtype=np.float32)
        cam_center = cam_positions.mean(axis=0)
        mean_look = cam_looks.mean(axis=0)
        mean_look_norm = np.linalg.norm(mean_look)
        if mean_look_norm < 1e-6:
            mean_look = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        else:
            mean_look = mean_look / mean_look_norm
        point = cam_center + mean_look * 5.0
    else:
        print("[WARN] No cameras available while building an empty point cloud fallback; using a default point.")
        point = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    return BasicPointCloud(
        points=point[None, :].astype(np.float32),
        colors=np.ones((1, 3), dtype=np.float32),
        normals=np.zeros((1, 3), dtype=np.float32),
    )


def _ensure_nonempty_point_cloud(scene_info):
    pcd = scene_info.point_cloud
    points = None if pcd is None else np.asarray(pcd.points)
    if points is not None and points.size > 0 and points.shape[0] > 0:
        return scene_info

    print("[WARN] Empty point cloud detected; synthesizing a single camera-derived point for initialization.")
    return scene_info._replace(point_cloud=_build_single_point_cloud_from_cameras(scene_info))


def _compute_safe_aabb(point_cloud, minimum_half_extent=0.5):
    points = np.asarray(point_cloud.points, dtype=np.float32)
    xyz_max = points.max(axis=0)
    xyz_min = points.min(axis=0)

    center = (xyz_max + xyz_min) / 2.0
    half_extent = max(float((xyz_max - xyz_min).max()) / 2.0, minimum_half_extent)
    xyz_min = center - half_extent
    xyz_max = center + half_extent

    extent = xyz_max - xyz_min
    xyz_max = xyz_max + 0.3 * extent
    xyz_min = xyz_min - 0.3 * extent
    return xyz_max, xyz_min


class Scene:

    gaussians : GaussianModel

    def __init__(self, args : ModelParams, gaussians : GaussianModel, load_iteration=None, shuffle=True, resolution_scales=[1.0], load_coarse=False, 
                 load_train=True, load_test=True, load_video=True):
        self.model_path = args.model_path
        self.loaded_iter = None
        self.gaussians = gaussians
        self.args = args
        
        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
            else:
                self.loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(self.loaded_iter))
        self.train_cameras = {}
        self.test_cameras = {}
        self.video_cameras = {}
        
        source_path = os.path.abspath(args.source_path)
        args.source_path = source_path
        if not os.path.isdir(source_path):
            raise FileNotFoundError(f"Dataset source path does not exist: {source_path}")

        if os.path.exists(os.path.join(source_path, "poses_bounds.npy")):
            print("Found poses_bounds.npy file, assuming DyNeRF data set!")
            scene_info = sceneLoadTypeCallbacks["dynerf"](source_path, args.white_background, args.eval)
            dataset_type="dynerf"
        elif os.path.exists(os.path.join(source_path, "transforms_train.json")):
            print("Found transforms_train.json file, assuming Blender data set!")
            scene_info = sceneLoadTypeCallbacks["Blender"](source_path, args.white_background, args.eval, args.extension, load_train=load_train, load_test=load_test, load_video=load_video)
            dataset_type="blender"
        else:
            raise ValueError(
                "Could not recognize scene type for source path "
                f"{source_path}. Expected transforms_train.json (4D-GRT synthetic) or poses_bounds.npy (DyNeRF)."
            )
        scene_info = _ensure_nonempty_point_cloud(scene_info)
        self.maxtime = scene_info.maxtime
        self.dataset_type = dataset_type
        self.cameras_extent = scene_info.nerf_normalization["radius"]
        if load_train:
            print("Loading Training Cameras")
            self.train_camera = FourDGSdataset(scene_info.train_cameras, args, dataset_type)
        else:
            print("Skipping Training Cameras")
            self.train_camera = None
        if load_test:
            print("Loading Test Cameras")
            self.test_camera = FourDGSdataset(scene_info.test_cameras, args, dataset_type)
        else:
            print("Skipping Test Cameras")
            self.test_camera = None
        if load_video:
            print("Loading Video Cameras")
            self.video_camera = FourDGSdataset(scene_info.video_cameras, args, dataset_type)
        else:
            print("Skipping Video Cameras")
            self.video_camera = None

        xyz_max, xyz_min = _compute_safe_aabb(scene_info.point_cloud)
        
        if args.add_points:
            print("add points.")
            scene_info = scene_info._replace(point_cloud=add_points(scene_info.point_cloud, xyz_max=xyz_max, xyz_min=xyz_min))
        self.gaussians._deformation.deformation_net.set_aabb(xyz_max,xyz_min)
        
        if self.loaded_iter:
            self.gaussians.load_ply(os.path.join(self.model_path,
                                                           "point_cloud",
                                                           "iteration_" + str(self.loaded_iter),
                                                           "point_cloud.ply"))
            self.gaussians.load_model(os.path.join(self.model_path,
                                                    "point_cloud",
                                                    "iteration_" + str(self.loaded_iter),
                                                   ))
        else:
            self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent, self.maxtime)

    def save(self, iteration, stage):
        if stage == "coarse":
            point_cloud_path = os.path.join(self.model_path, "point_cloud/coarse_iteration_{}".format(iteration))

        else:
            point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))
        self.gaussians.save_deformation(point_cloud_path)
    def getTrainCameras(self, scale=1.0):
        return self.train_camera

    def getTestCameras(self, scale=1.0):
        return self.test_camera
    def getVideoCameras(self, scale=1.0):
        return self.video_camera
