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
)

OptimizationParams = dict(
    coarse_iterations = 30000,
    iterations = 50000,
)
