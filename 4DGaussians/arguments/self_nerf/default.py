# Base config of the 4D-GRT synthetic scenes (data/self/<scene>_pinhole_50cams).
OptimizationParams = dict(
    coarse_iterations = 10000,
    iterations = 20000,
    zerostamp_init = True,  # the coarse stage fits the t=0 frame only
    deformation_lr_init = 0.00016,
    deformation_lr_final = 0.0000016,
    deformation_lr_delay_mult = 0.01,
    constant_mlp_lr = True,
    grid_lr_init = 0.0016,
    grid_lr_final = 0.000016,
    pruning_interval = 8000,
    percent_dense = 0.01,
)

ModelHiddenParams = dict(
    multires = [1, 2],
    defor_depth = 2,
    net_width = 64,
    plane_tv_weight = 0.0001,
    time_smoothness_weight = 0.1,
    l1_time_planes = 0.0001,
    bounds = 1.6,
)
