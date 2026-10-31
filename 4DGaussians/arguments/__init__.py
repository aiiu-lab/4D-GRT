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

from argparse import ArgumentParser, Namespace
import sys
import os

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None 
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._resolution = -1
        self._white_background = True
        self.data_device = "cuda"
        self.eval = True
        self.add_points=False
        self.extension=".png"
        self.llffhold=8
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")
        
class ModelHiddenParams(ParamGroup):
    def __init__(self, parser):
        self.scaling_activation = "sigmoid"
        self.net_width = 64 # width of deformation MLP, larger will increase the rendering quality and decrase the training/rendering speed.
        self.timebase_pe = 4 # useless
        self.defor_depth = 1 # depth of deformation MLP, larger will increase the rendering quality and decrase the training/rendering speed.
        self.posebase_pe = 10 # useless
        self.scale_rotation_pe = 2 # useless
        self.opacity_pe = 2 # useless
        self.timenet_width = 64 # useless
        self.timenet_output = 32 # useless
        self.bounds = 1.5
        self.plane_tv_weight = 0.0001 # TV loss of spatial grid
        self.time_smoothness_weight = 0.01 # TV loss of temporal grid
        self.l1_time_planes = 0.0001  # TV loss of temporal grid
        self.kplanes_config = {
                             'grid_dimensions': 2,
                             'input_coordinate_dim': 4,
                             'output_coordinate_dim': 32,
                             'resolution': [64, 64, 64, 25]  # [64,64,64]: resolution of spatial grid. 25: resolution of temporal grid, better to be half length of dynamic frames
                            }
        self.multires = [1, 2, 4, 8] # multi resolution of voxel grid
        self.no_dx=False # cancel the deformation of Gaussians' position
        self.no_grid=False # cancel the spatial-temporal hexplane.
        self.no_ds=False # cancel the deformation of Gaussians' scaling
        self.no_dr=False # cancel the deformation of Gaussians' rotations
        self.no_do=True # cancel the deformation of Gaussians' opacity
        self.no_dshs=True # cancel the deformation of SH colors.
        self.empty_voxel=False # useless
        self.grid_pe=0 # useless, I was trying to add positional encoding to hexplane's features
        self.static_mlp=False # useless
        self.apply_rotation=False # useless
        self.deformation_aabb = [] # [[x_max, y_max, z_max], [x_min, y_min, z_min]] of the hexplane; empty = point-cloud bounds

        
        super().__init__(parser, "ModelHiddenParams")
        
class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.dataloader=False
        self.zerostamp_init=False
        self.custom_sampler=None
        self.iterations = 30_000
        self.coarse_iterations = 3000
        
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 20_000
        self.deformation_lr_init = 0.00016
        self.deformation_lr_final = 0.000016
        self.deformation_lr_delay_mult = 0.01
        self.constant_mlp_lr = False # keep the deformation-MLP lr at deformation_lr_init instead of the extent-scaled, decaying schedule
        self.grid_lr_init = 0.0016
        self.grid_lr_final = 0.00016

        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.percent_dense = 0.01
        self.lambda_dssim = 0
        
        self.opacity_reset_interval = 3000
        
        self.densification_interval = 300
        self.densify_from_iter = 500
        self.densify_until_iter = 15_000
        self.densify_grad_threshold_coarse = 0.0002
        self.densify_grad_threshold_fine_init = 0.0002
        self.densify_grad_threshold_after = 0.0002
        
        self.pruning_from_iter = 500
        self.pruning_interval = 100
        self.opacity_threshold_coarse = 0.005
        self.opacity_threshold_fine_init = 0.005
        self.opacity_threshold_fine_after = 0.005
        self.max_gaussians = 360000 # densification stops once the Gaussian count reaches this cap
        self.max_gaussians_coarse = 0 # cap for the coarse stage only, leaving the rest of max_gaussians for fine densification; 0 uses max_gaussians
        self.prune_min_gaussians = 200000 # pruning is skipped while the Gaussian count is at or below this
        self.batch_size=1
        super().__init__(parser, "Optimization Parameters")


from argparse import ArgumentTypeError
def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', '0'):
        return False
    else:
        raise ArgumentTypeError('Boolean value expected.')

def add_3dgrt_params(parser: ArgumentParser):
    group = parser.add_argument_group("3DGRT Parameters")

    group.add_argument('--render.method', type=str, default="3dgrt")
    group.add_argument('--render.pipeline_type', type=str, default="reference")
    group.add_argument('--render.backward_pipeline_type', type=str, default="referenceBwd")
    group.add_argument('--render.particle_kernel_degree', type=int, default=4)
    group.add_argument('--render.particle_kernel_density_clamping', type=str2bool, nargs='?', const=True, default=True)
    group.add_argument('--render.particle_kernel_min_response', type=float, default=0.0113)
    group.add_argument('--render.particle_kernel_min_alpha', type=float, default=1.0 / 255.0)
    group.add_argument('--render.particle_kernel_max_alpha', type=float, default=0.99)
    group.add_argument('--render.particle_radiance_sph_degree', type=int, default=3)
    group.add_argument('--render.primitive_type', type=str, default="instances")
    group.add_argument('--render.min_transmittance', type=float, default=0.001)
    group.add_argument('--render.max_consecutive_bvh_update', type=int, default=15)
    group.add_argument('--render.enable_normals', type=str2bool, nargs='?', const=False, default=False)
    group.add_argument('--render.enable_hitcounts', type=str2bool, nargs='?', const=True, default=True)
    group.add_argument('--render.enable_kernel_timings', type=str2bool, nargs='?', const=False, default=False)


def build_tracer_cfg(args):
    """Collect the --render.* arguments into the config that threedgrt_tracer.Tracer expects."""
    from omegaconf import OmegaConf
    render_args = {k.replace("render.", ""): v for k, v in vars(args).items() if k.startswith("render.")}
    return OmegaConf.create({"render": {**render_args, "splat": None}})


def get_combined_args(parser : ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k,v in vars(args_cmdline).items():
        if v != None: 
            merged_dict[k] = v
    return Namespace(**merged_dict)
