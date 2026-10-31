_base_ = './default.py'

ModelHiddenParams = dict(
    kplanes_config = {
     'grid_dimensions': 2,
     'input_coordinate_dim': 4,
     'output_coordinate_dim': 32,
     'resolution': [64, 64, 64, 150]
    },
    multires = [1, 2, 4, 8],
    net_width = 128,
    # hexplane bounds around the falling and rolling balls instead of the whole point cloud
    deformation_aabb = [[11.0, 10.0, 6.0], [1.0, -5.0, -1.0]],
)

OptimizationParams = dict(
    coarse_iterations = 30000,
    iterations = 50000,
    densify_until_iter = 20000,
    opacity_reset_interval = 6000,
    deformation_lr_init = 0.00032,
    deformation_lr_final = 0.0000016,
    constant_mlp_lr = False,
    # the coarse stage stops at 360k Gaussians, leaving room for the fine stage to grow the balls
    max_gaussians_coarse = 360000,
    max_gaussians = 600000,
)
