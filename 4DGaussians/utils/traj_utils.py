import numpy as np

def normalize(v):
    norm = np.linalg.norm(v)
    if norm < 1e-8:
        raise ValueError("Cannot normalize near-zero vector.")
    return v / norm

def viewmatrix(z, up, pos):
    z = normalize(z)
    x = normalize(np.cross(up, z))
    y = np.cross(z, x)
    # this part matter
    # R = np.stack([-x, y, z], axis=1)
    R = np.stack([x, y, z], axis=1) # change -x to x to make GUT able to render
    return R, pos

def generate_spiral_RTs(
    R, T,
    up_vector=np.array([0, 1, 0]),
    radii=(1.0, 1.0, 1.0),
    focal_length=1.0,
    zdelta=0.0,
    zrate=0.5,
    n_rotations=2,
    n_poses=120
):
    """
    Generate a spiral trajectory starting from a single camera pose (R, T).

    Parameters:
    - R: (3, 3) rotation matrix (camera-to-world)
    - T: (3,) translation vector (camera-to-world)
    - up_vector: (3,) up direction
    - radii: (x, y, z) radius of spiral
    - focal_length: distance to focus point
    - zdelta: vertical step per rotation
    - zrate: z oscillation multiplier
    - n_rotations: number of spiral turns
    - n_poses: number of poses to generate

    Returns:
    - List of (R_i, T_i) tuples
    """
    poses = []

    # Build initial 4x4 pose matrix
    c2w = np.eye(4)
    c2w[:3, :3] = R
    c2w[:3, 3] = T
    radii = np.array(radii + (1.0,))  # make homogeneous

    for theta in np.linspace(0, 2 * np.pi * n_rotations, n_poses, endpoint=False):
        offset = np.array([
            np.cos(theta),
            -np.sin(theta),
            -np.sin(theta * zrate) * zdelta,
            1.0
        ]) * radii

        cam_pos = c2w @ offset
        target = c2w @ np.array([0, 0, -focal_length, 1.0])
        z = normalize(cam_pos[:3] - target[:3])

        R_i, T_i = viewmatrix(z, up_vector, cam_pos[:3])
        poses.append((R_i, T_i))

    return poses

def generate_linear_RTs(
    R, T,
    direction='horizontal',
    distance=1.0,
    n_poses=60,
    n_cycles=1
):
    """
    Generate a linear trajectory along horizontal, vertical, or dolly axis with back-and-forth motion.

    Parameters:
    - R: (3, 3) rotation matrix (camera-to-world)
    - T: (3,) translation vector (camera-to-world)
    - direction: 'horizontal' or 'vertical'
    - distance: total movement span (peak-to-peak)
    - n_poses: total number of poses to generate
    - n_cycles: number of full back-and-forth cycles

    Returns:
    - List of (R_i, T_i) tuples
    """
    poses = []
    if direction == 'horizontal':
        axis = np.array([1, 0, 0])
    elif direction == 'vertical':
        axis = np.array([0, 1, 0])
    elif direction == 'dolly':
        axis = np.array([0, 0, 1])
    axis_world = R @ axis
    print(f"Cycle: {n_cycles}, Axis: {axis_world}, Distance: {distance}")
    for i, alpha in enumerate(np.linspace(0, 1, n_poses)):
        # Create back-and-forth motion using a sine wave
        motion = np.sin(2 * np.pi * n_cycles * alpha)
        offset = motion * (distance / 2) * axis_world
        # offset = axis_world * (distance) * (alpha)
        T_i = T + offset
        poses.append((R.copy(), T_i.copy()))
    
    return poses


def generate_rotation_RTs(
    R, T,
    axis='y',
    n_poses=60,
    degrees=360,
    n_cycles=1
):
    """
    Generate a rotation trajectory around the camera center with oscillation.

    Parameters:
    - R: (3, 3) rotation matrix (camera-to-world)
    - T: (3,) translation vector
    - axis: axis to rotate around ('x', 'y', or 'z') in camera space
    - n_poses: number of views
    - degrees: peak-to-peak rotation angle
    - n_cycles: number of back-and-forth rotation cycles

    Returns:
    - List of (R_i, T_i) tuples
    """
    poses = []
    axis_map = {'x': np.array([1, 0, 0]), 'y': np.array([0, 1, 0]), 'z': np.array([0, 0, 1])}
    local_axis = axis_map[axis.lower()]
    max_radians = np.radians(degrees / 2)  # peak-to-peak split

    for alpha in np.linspace(0, 1, n_poses):
        angle = np.sin(2 * np.pi * n_cycles * alpha) * max_radians

        # Rodrigues' rotation formula
        K = np.array([
            [0, -local_axis[2], local_axis[1]],
            [local_axis[2], 0, -local_axis[0]],
            [-local_axis[1], local_axis[0], 0]
        ])
        R_delta = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)

        R_i = R @ R_delta
        poses.append((R_i, T.copy()))
    
    return poses

from utils.graphics_utils import fov2focal

def generate_views(first_view_cam, num_views,
                   mode="spiral",
                   maxtime=1.0,
                   spiral_cfg=None,
                   linear_cfg=None,
                   rotation_cfg=None,
                   rolling_shutter_cfg=None,):
    cams = []
    
    focal = fov2focal(first_view_cam.FoVx, first_view_cam.image_width)
    
    times = np.linspace(0.0, 1.0, num_views).astype(np.float32)
    if rolling_shutter_cfg is not None:
        fps = rolling_shutter_cfg.get("shutter_fps", 30)
        nframe_per_shutter = rolling_shutter_cfg.get("nframe_per_shutter", 5)
        shutter_time = nframe_per_shutter / fps
        shutter_time /= maxtime
        max_num_views = int(np.floor(1.0 / shutter_time)) + 1
        if num_views > max_num_views:
            print(f"Warning: num_views ({num_views}) exceeds max_num_views ({max_num_views}) due to shutter speed constraints and video length, reducing to max_num_views.")
            num_views = max_num_views
        times = np.linspace(0.0, shutter_time * (num_views - 1), num_views).astype(np.float32)
        assert np.max(times) <= 1.0, "Error: times exceed 1.0. There are some issues in the implementation"
    
    
    if mode == "spiral":
        assert spiral_cfg is not None, "Spiral configuration must be provided."
        views = generate_spiral_RTs(
            first_view_cam.R.transpose(),
            first_view_cam.T,
            up_vector=np.array([0, 1, 0]),
            radii=(1.0, 1.0, 1.0),
            focal_length=focal,
            zdelta=0.2,
            zrate=0.5,
            n_rotations=spiral_cfg.get("n_rotations", 2),
            n_poses=num_views
        )
    elif mode == "linear":
        assert linear_cfg is not None, "Linear configuration must be provided."
        views = generate_linear_RTs(
            first_view_cam.R.transpose(),
            first_view_cam.T,
            direction=linear_cfg.get("direction", "horizontal"),
            distance=linear_cfg.get("distance", 1.0),
            n_poses=num_views,
            n_cycles=linear_cfg.get("n_cycles", 1)
        )
    elif mode == "rotation":
        assert rotation_cfg is not None, "Rotation configuration must be provided."
        views = generate_rotation_RTs(
            first_view_cam.R.transpose(),
            first_view_cam.T,
            axis=rotation_cfg.get("axis", "y"),
            n_poses=num_views,
            degrees=rotation_cfg.get("degrees", 360),
            n_cycles=rotation_cfg.get("n_cycles", 1)
        )
    else:
        raise ValueError(f"Unsupported trajectory mode: {mode}")
    
    for (time, view) in zip(times, views):
        R, T = view
        new_cam = first_view_cam.clone()
        new_cam.R = R.transpose()
        new_cam.T = T
        new_cam.time = time
        new_cam.update_transform()
        if rolling_shutter_cfg is not None:
            new_cam.last_camera = cams[-1] if len(cams) > 0 else new_cam
        cams.append(new_cam)
    
    return cams
