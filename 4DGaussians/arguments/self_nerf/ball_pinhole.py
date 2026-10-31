_base_ = './default.py'

ModelHiddenParams = dict(
    kplanes_config = {
     'grid_dimensions': 2,
     'input_coordinate_dim': 4,
     'output_coordinate_dim': 32,
     'resolution': [36, 36, 27, 150]
    },
    multires = [1, 2, 4, 8],
    net_width = 128,
    # hexplane bounds around the moving balls (and their shadows) instead of the whole point cloud
    deformation_aabb = [[10.0, -5.5, 5.0], [2.0, -13.0, -0.5]],
)

OptimizationParams = dict(
    coarse_iterations = 30000,
    iterations = 80000,
    scaling_lr = 0.002,
    deformation_lr_init = 0.0008,
    deformation_lr_final = 0.000008,
    densify_grad_threshold_fine_init = 0.000025,
    densify_grad_threshold_after = 0.0001,
    densify_until_iter = 70_000,
    max_gaussians = 1_000_000,
    lambda_dssim = 0.2,  # recovers the fine floor texture that the L1 loss alone blurs
)
