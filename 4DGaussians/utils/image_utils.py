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

import torch

def mse(img1, img2):
    return (((img1 - img2)) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)
@torch.no_grad()
def psnr(img1, img2, mask=None):
    if mask is not None:
        # img1, img2: [B, C, H, W]
        # mask: [B, H, W] or [B, 1, H, W]
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)  # [B, 1, H, W]
        mask = mask.expand(-1, img1.shape[1], -1, -1)  # [B, C, H, W]
        valid = mask > 0
        diff = (img1 - img2)[valid]
        if diff.numel() == 0:
            mse = torch.tensor(float('nan'), device=img1.device).view(1, 1)
        else:
            mse = (diff ** 2).mean().view(1, 1)
    else:
        mse = (((img1 - img2)) ** 2).reshape(img1.shape[0], -1).mean(1, keepdim=True)
    psnr = 20 * torch.log10(1.0 / torch.sqrt(mse.float()))
    if mask is not None:
        if torch.isinf(psnr).any():
            print(mse.mean(),psnr.mean())
            psnr = 20 * torch.log10(1.0 / torch.sqrt(mse.float()))
            psnr = psnr[~torch.isinf(psnr)]
        
    return psnr
