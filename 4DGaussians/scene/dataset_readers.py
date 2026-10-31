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
from PIL import Image

from typing import NamedTuple
import torchvision.transforms as transforms
from utils.graphics_utils import getWorld2View2, focal2fov, fov2focal
import numpy as np
import torch
import json
from pathlib import Path
from plyfile import PlyData, PlyElement
from utils.sh_utils import SH2RGB
from scene.gaussian_model import BasicPointCloud
from utils.general_utils import PILtoTorch
from tqdm import tqdm

class CameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    image: np.array
    image_path: str
    image_name: str
    width: int
    height: int
    time : float
    mask: np.array
   
class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    video_cameras: list
    nerf_normalization: dict
    ply_path: str
    maxtime: int


def getNerfppNorm(cam_info):
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []

    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1

    translate = -center
    # breakpoint()
    return {"translate": translate, "radius": radius}

def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
    normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    return BasicPointCloud(points=positions, colors=colors, normals=normals)

def storePly(path, xyz, rgb):
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('red', 'f4'), ('green', 'f4'), ('blue', 'f4')]
    
    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    # breakpoint()
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)


def generateCamerasFromTransforms(path, template_transformsfile, extension, maxtime):
    trans_t = lambda t : torch.Tensor([
    [1,0,0,0],
    [0,1,0,0],
    [0,0,1,t],
    [0,0,0,1]]).float()

    rot_phi = lambda phi : torch.Tensor([
        [1,0,0,0],
        [0,np.cos(phi),-np.sin(phi),0],
        [0,np.sin(phi), np.cos(phi),0],
        [0,0,0,1]]).float()

    rot_theta = lambda th : torch.Tensor([
        [np.cos(th),0,-np.sin(th),0],
        [0,1,0,0],
        [np.sin(th),0, np.cos(th),0],
        [0,0,0,1]]).float()
    def pose_spherical(theta, phi, radius):
        c2w = trans_t(radius)
        c2w = rot_phi(phi/180.*np.pi) @ c2w
        c2w = rot_theta(theta/180.*np.pi) @ c2w
        c2w = torch.Tensor(np.array([[-1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1]])) @ c2w
        return c2w
    cam_infos = []
    # generate render poses and times
    render_poses = torch.stack([pose_spherical(angle, -30.0, 4.0) for angle in np.linspace(-180,180,160+1)[:-1]], 0)
    render_times = torch.linspace(0,maxtime,render_poses.shape[0])
    with open(os.path.join(path, template_transformsfile)) as json_file:
        template_json = json.load(json_file)
        try:
            fovx = template_json["camera_angle_x"]
        except:
            fovx = focal2fov(template_json["fl_x"], template_json['w'])
    # breakpoint()
    # load a single image to get image info.
    for idx, frame in enumerate(template_json["frames"]):
        cam_name = os.path.join(path, frame["file_path"] + extension)
        image_path = os.path.join(path, cam_name)
        image_name = Path(cam_name).stem
        image = Image.open(image_path)
        im_data = np.array(image.convert("RGBA"))
        # 使用原始圖像尺寸而不是硬編碼的800*800
        image = PILtoTorch(image, None)
        break
    # format information
    for idx, (time, poses) in enumerate(zip(render_times,render_poses)):
        time = time/maxtime
        matrix = np.linalg.inv(np.array(poses))
        R = -np.transpose(matrix[:3,:3])
        R[:,0] = -R[:,0]
        T = -matrix[:3, 3]
        fovy = focal2fov(fov2focal(fovx, image.shape[1]), image.shape[2])
        FovY = fovy 
        FovX = fovx
        cam_infos.append(CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX, image=image,
                            image_path=None, image_name=None, width=image.shape[1], height=image.shape[2],
                            time = time, mask=None))
    return cam_infos

def convert_w2c_blender_to_opencv(m_w2c_blender):
    """
    Converts a World-to-Camera (w2c) matrix from Blender's coordinate system
    to OpenCV's coordinate system.

    Args:
        m_w2c_blender (np.ndarray): A 4x4 w2c matrix from Blender.

    Returns:
        np.ndarray: The corresponding 4x4 w2c matrix in the OpenCV coordinate system.
    """
    # 步驟一: Blender w2c -> Blender c2w
    # 這一步是將相機的姿態從相對於世界，變為世界中的絕對姿態
    m_c2w_blender = np.linalg.inv(m_w2c_blender)

    # 步驟二: Blender c2w -> OpenCV c2w
    # 定義座標系轉換矩陣，將Blender的(X, Y_fwd, Z_up)對齊到OpenCV的(X, Y_down, Z_fwd)
    conversion_matrix = np.array([
        [1, 0,  0, 0],
        [0, -1, 0, 0],
        [0, 0, -1, 0],
        [0, 0,  0, 1]
    ], dtype=m_w2c_blender.dtype)
    
    m_c2w_opencv = m_c2w_blender @ conversion_matrix

    # 步驟三: OpenCV c2w -> OpenCV w2c
    # 將在OpenCV世界中的絕對姿態，轉換為OpenCV相機視角的相對姿態
    m_w2c_opencv = np.linalg.inv(m_c2w_opencv)
    
    return m_w2c_opencv

def convert_blender_ply_to_opencv_ascii(input_path, output_path):
    print("正在轉換 Blender PLY 檔案到 OpenCV 座標系...")
    print(f"正在讀取檔案: {input_path}")
    try:
        plydata = PlyData.read(input_path)
    except Exception as e:
        print(f"讀取失敗: {e}")
        return

    vertex_element = plydata['vertex']
    
    # --- 核心修正點 ---

    # 1. 為了安全地進行軸交換，先將原始數據複製出來
    pos_x_orig = vertex_element['x'].copy()
    pos_y_orig = vertex_element['y'].copy()
    pos_z_orig = vertex_element['z'].copy()
    
    norm_x_orig = vertex_element['nx'].copy()
    norm_y_orig = vertex_element['ny'].copy()
    norm_z_orig = vertex_element['nz'].copy()
    
    # 應用於位置
    vertex_element['x'] = pos_x_orig
    vertex_element['y'] = -pos_y_orig
    vertex_element['z'] = pos_z_orig
    
    # 應用於法向量
    vertex_element['nx'] = norm_x_orig
    vertex_element['ny'] = -norm_y_orig
    vertex_element['nz'] = norm_z_orig

    # ---------------------
    
    plydata.write(output_path)
    print("✅ 轉換完成！")

def readCamerasFromTransforms_self(path, transformsfile, white_background, extension=".png", mapper = {}):
    cam_infos = []

    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)
        try:
            fovx = contents["camera_angle_x"]
        except:
            fovx = focal2fov(contents['fl_x'],contents['w'])
        frames = contents["frames"]
        for idx, frame in tqdm(enumerate(frames)):
            cam_name = os.path.join(path, frame["file_path"] + extension)
            time = mapper[frame["time"]]
            c2w_matrix_blender = np.array(frame["transform_matrix"])
            w2c_matrix_blender = np.linalg.inv(c2w_matrix_blender)
            w2c_matrix_opencv = convert_w2c_blender_to_opencv(w2c_matrix_blender)
            matrix = w2c_matrix_opencv
            # R = -np.transpose(matrix[:3,:3])
            # R[:,0] = -R[:,0]
            # T = -matrix[:3, 3]
            R = np.transpose(matrix[:3,:3])
            T = matrix[:3, 3]

            image_path = os.path.join(path, cam_name)
            image_name = Path(cam_name).stem
            image = Image.open(image_path)

            im_data = np.array(image.convert("RGBA"))

            bg = np.array([1,1,1]) if white_background else np.array([0, 0, 0])

            norm_data = im_data / 255.0
            arr = norm_data[:,:,:3] * norm_data[:, :, 3:4] + bg * (1 - norm_data[:, :, 3:4])
            image = Image.fromarray(np.array(arr*255.0, dtype=np.byte), "RGB")
            # 使用原始圖像尺寸而不是硬編碼的800*800
            image = PILtoTorch(image, None)
            fovy = focal2fov(fov2focal(fovx, image.shape[1]), image.shape[2])
            FovY = fovy 
            FovX = fovx

            cam_infos.append(CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX, image=image,
                            image_path=image_path, image_name=image_name, width=image.shape[1], height=image.shape[2],
                            time = time, mask=None))
            
    return cam_infos

def read_timeline(path):
    with open(os.path.join(path, "transforms_train.json")) as json_file:
        train_json = json.load(json_file)
    with open(os.path.join(path, "transforms_test.json")) as json_file:
        test_json = json.load(json_file)  
    time_line = [frame["time"] for frame in train_json["frames"]] + [frame["time"] for frame in test_json["frames"]]
    time_line = set(time_line)
    time_line = list(time_line)
    time_line.sort()
    timestamp_mapper = {}
    max_time_float = max(time_line)
    for index, time in enumerate(time_line):
        timestamp_mapper[time] = time/max_time_float

    return timestamp_mapper, max_time_float

def readNerfSyntheticInfo_self(path, white_background, eval, extension=".png", 
                               load_train=True, load_test=True, load_video=True):
    timestamp_mapper, max_time = read_timeline(path)
    if load_train:
        print("Reading Training Transforms")
        train_cam_infos = readCamerasFromTransforms_self(path, "transforms_train.json", white_background, extension, timestamp_mapper)
    else:
        train_cam_infos = []
    if load_test:
        print("Reading Test Transforms")
    # if os.path.join(path, "transforms_test.json") not in os.listdir(path):
    #     print("No transforms_test.json found, using transforms_train.json for testing.")
    #     test_cam_infos = []
    # else:
        test_cam_infos = readCamerasFromTransforms_self(path, "transforms_test.json", white_background, extension, timestamp_mapper)
    else:
        test_cam_infos = []
    if load_video:
        print("Generating Video Transforms")
        video_cam_infos = generateCamerasFromTransforms(path, "transforms_train.json", extension, max_time)
    else:
        video_cam_infos = []
        
    if not eval:
        train_cam_infos.extend(test_cam_infos)
        test_cam_infos = []

    if len(train_cam_infos) == 0:
        assert len(test_cam_infos) > 0, "No cameras found in the dataset. Please check the transforms files."
        nerf_normalization = getNerfppNorm(test_cam_infos)
    else:
        nerf_normalization = getNerfppNorm(train_cam_infos)

    blender_ply_path = os.path.join(path, "points3d.ply")
    colmap_ply_path = os.path.join(path, "points3d_opencv.ply")
    if os.path.exists(blender_ply_path) and not os.path.exists(colmap_ply_path):
        print(f"[INFO] Converting Blender PLY to OpenCV PLY at {colmap_ply_path}...")
        convert_blender_ply_to_opencv_ascii(blender_ply_path, colmap_ply_path)
    ply_path = colmap_ply_path if os.path.exists(colmap_ply_path) else blender_ply_path
    if not os.path.exists(ply_path):
        # Since this data set has no colmap data, we start with random points
        num_pts = 20000
        print(f"[INFO] Generating random point cloud ({num_pts})...")

        # We create random points inside the bounds of the synthetic Blender scenes
        xyz = np.random.random((num_pts, 3)) * 10 - 5
        shs = np.random.random((num_pts, 3)) / 255.0
        pcd = BasicPointCloud(points=xyz, colors=SH2RGB(shs), normals=np.zeros((num_pts, 3)))
    # storePly(ply_path, xyz, SH2RGB(shs) * 255)
    else:
        print(f"[INFO] Reading point cloud from {ply_path}...")
        pcd = fetchPly(ply_path)
        # xyz = -np.array(pcd.points)
        # pcd = pcd._replace(points=xyz)


    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           video_cameras=video_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path,
                           maxtime=max_time
                           )
    return scene_info

def format_infos(dataset,split):
    # loading
    cameras = []
    image = dataset[0][0]
    if split == "train":
        for idx in tqdm(range(len(dataset))):
            image_path = None
            image_name = f"{idx}"
            time = dataset.image_times[idx]
            # matrix = np.linalg.inv(np.array(pose))
            R,T = dataset.load_pose(idx)
            FovX = focal2fov(dataset.focal[0], image.shape[1])
            FovY = focal2fov(dataset.focal[0], image.shape[2])
            cameras.append(CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX, image=image,
                                image_path=image_path, image_name=image_name, width=image.shape[2], height=image.shape[1],
                                time = time, mask=None))

    return cameras


def format_render_poses(poses,data_infos):
    cameras = []
    tensor_to_pil = transforms.ToPILImage()
    len_poses = len(poses)
    times = [i/len_poses for i in range(len_poses)]
    image = data_infos[0][0]
    for idx, p in tqdm(enumerate(poses)):
        # image = None
        image_path = None
        image_name = f"{idx}"
        time = times[idx]
        pose = np.eye(4)
        pose[:3,:] = p[:3,:]
        # matrix = np.linalg.inv(np.array(pose))
        R = pose[:3,:3]
        R = - R
        R[:,0] = -R[:,0]
        T = -pose[:3,3].dot(R)
        FovX = focal2fov(data_infos.focal[0], image.shape[2])
        FovY = focal2fov(data_infos.focal[0], image.shape[1])
        cameras.append(CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX, image=image,
                            image_path=image_path, image_name=image_name, width=image.shape[2], height=image.shape[1],
                            time = time, mask=None))
    return cameras

def add_points(pointsclouds, xyz_min, xyz_max):
    add_points = (np.random.random((100000, 3)))* (xyz_max-xyz_min) + xyz_min
    add_points = add_points.astype(np.float32)
    addcolors = np.random.random((100000, 3)).astype(np.float32)
    addnormals = np.random.random((100000, 3)).astype(np.float32)
    # breakpoint()
    new_points = np.vstack([pointsclouds.points,add_points])
    new_colors = np.vstack([pointsclouds.colors,addcolors])
    new_normals = np.vstack([pointsclouds.normals,addnormals])
    pointsclouds=pointsclouds._replace(points=new_points)
    pointsclouds=pointsclouds._replace(colors=new_colors)
    pointsclouds=pointsclouds._replace(normals=new_normals)
    return pointsclouds
    # breakpoint()
    # new_
def readdynerfInfo(datadir,use_bg_points,eval):
    # loading all the data follow hexplane format
    # ply_path = os.path.join(datadir, "points3D_dense.ply")
    ply_path = os.path.join(datadir, "points3D_downsample2.ply")
    from scene.neural_3D_dataset_NDC import Neural3D_NDC_Dataset
    train_dataset = Neural3D_NDC_Dataset(
    datadir,
    "train",
    1.0,
    time_scale=1,
    scene_bbox_min=[-2.5, -2.0, -1.0],
    scene_bbox_max=[2.5, 2.0, 1.0],
    eval_index=0,
        )    
    test_dataset = Neural3D_NDC_Dataset(
    datadir,
    "test",
    1.0,
    time_scale=1,
    scene_bbox_min=[-2.5, -2.0, -1.0],
    scene_bbox_max=[2.5, 2.0, 1.0],
    eval_index=0,
        )
    train_cam_infos = format_infos(train_dataset,"train")
    val_cam_infos = format_render_poses(test_dataset.val_poses,test_dataset)
    nerf_normalization = getNerfppNorm(train_cam_infos)

    # xyz = np.load
    pcd = fetchPly(ply_path)
    print("origin points,",pcd.points.shape[0])
    
    print("after points,",pcd.points.shape[0])
    # import pdb; pdb.set_trace()
    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_dataset,
                           test_cameras=test_dataset,
                           video_cameras=val_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path,
                           # maxtime=300
                           maxtime=10 # we take 300 frames, and the fps of dynerf dataset is 30
                           )
    return scene_info

sceneLoadTypeCallbacks = {
    "Blender" : readNerfSyntheticInfo_self,  # 4D-GRT synthetic dataset (Blender transforms)
    "dynerf" : readdynerfInfo,  # Neural 3D Video
}
