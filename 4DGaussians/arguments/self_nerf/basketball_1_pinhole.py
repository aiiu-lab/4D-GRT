_base_ = './default.py'

ModelHiddenParams = dict(
    kplanes_config = {
     'grid_dimensions': 2,
     'input_coordinate_dim': 4,
     'output_coordinate_dim': 32,
     'resolution': [64, 64, 64, 150]
    },
    multires = [1, 2, 4],
    net_width = 64,
)

OptimizationParams = dict(
    coarse_iterations = 20000,
    iterations = 30000,
)
