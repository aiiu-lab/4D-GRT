_base_ = './default.py'

ModelHiddenParams = dict(
    kplanes_config = {
     'grid_dimensions': 2,
     'input_coordinate_dim': 4,
     'output_coordinate_dim': 32,
     'resolution': [128, 128, 128, 150]
    },
    multires = [1, 2, 4, 8],
    net_width = 128,
)

OptimizationParams = dict(
    coarse_iterations = 50000,
    iterations = 80000,
    densify_grad_threshold_fine_init = 0.000025,
    densify_grad_threshold_after = 0.0001,
    densify_until_iter = 70_000,
)
