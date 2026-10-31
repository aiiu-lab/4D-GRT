import torch

from threedgrut_playground.utils.depth_of_field import DepthOfField


class RayBundle:
    def __init__(self, rays_o: torch.Tensor, rays_d: torch.Tensor, pixel_x: torch.Tensor, pixel_y: torch.Tensor):
        self.rays_ori = rays_o
        self.rays_dir = rays_d
        self.pixel_x = pixel_x
        self.pixel_y = pixel_y


class DoFWrapper:
    """Sweep-friendly wrapper around 3DGRUT's DepthOfField helper."""

    def __init__(self, spp=64, aperture_size_sweep=None, focus_z_sweep=None, num_frames=2):
        if num_frames <= 1:
            raise ValueError("Number of frames for DoF sweep must be greater than 1.")
        self.aperture_size_sweep = aperture_size_sweep if aperture_size_sweep else (0.1, 0.1)
        self.focus_z_sweep = focus_z_sweep if focus_z_sweep else (1.0, 1.0)
        self.current_aperture_size = self.aperture_size_sweep[0]
        self.current_focus_z = self.focus_z_sweep[0]
        self.dof = DepthOfField(spp=spp, aperture_size=self.current_aperture_size, focus_z=self.current_focus_z)
        self.num_frames = num_frames
        self.current_frame = 0

    def get_spp(self):
        return self.dof.spp

    def set_aperture_size(self, aperture_size):
        self.current_aperture_size = aperture_size
        if hasattr(self.dof, "set_aperture_size"):
            self.dof.set_aperture_size(aperture_size)
        else:
            self.dof.aperture_size = aperture_size

    def set_focus_distance(self, focus_z):
        self.current_focus_z = focus_z
        if hasattr(self.dof, "set_focus_distance"):
            self.dof.set_focus_distance(focus_z)
        else:
            self.dof.focus_z = focus_z

    def reset_accumulation(self):
        self.dof.reset_accumulation()

    def has_more_to_accumulate(self):
        return self.dof.has_more_to_accumulate()

    def __call__(self, camera_R, rays):
        return self.dof(camera_R, rays)

    def can_advance(self):
        return self.current_frame < self.num_frames

    def reset_all(self):
        self.current_frame = 0
        self.current_aperture_size = self.aperture_size_sweep[0]
        self.current_focus_z = self.focus_z_sweep[0]
        self.set_aperture_size(self.current_aperture_size)
        self.set_focus_distance(self.current_focus_z)
        self.dof.reset_accumulation()

    def advance(self):
        if self.current_frame >= self.num_frames:
            raise ValueError("No more frames to advance.")
        self.current_frame += 1
        progress = self.current_frame / self.num_frames
        self.current_aperture_size = (
            (self.aperture_size_sweep[1] - self.aperture_size_sweep[0]) * progress
            + self.aperture_size_sweep[0]
        )
        self.current_focus_z = (
            (self.focus_z_sweep[1] - self.focus_z_sweep[0]) * progress
            + self.focus_z_sweep[0]
        )
        self.set_aperture_size(self.current_aperture_size)
        self.set_focus_distance(self.current_focus_z)
