# 4D-GRT

**Every Camera Effect, Every Time, All at Once: 4D Gaussian Ray Tracing for Physics-based Camera Effect Data Generation** (WACV 2027)

[Yi-Ruei Liu](https://shigon255.github.io/)<sup>1,3\*</sup>,
[You-Zhe Xie](https://www.youzhexie.me/)<sup>1,3\*</sup>,
Yu-Hsiang Hsu<sup>2,3\*</sup>,
[Jing-En Huang](https://jing-en-huang.github.io/)<sup>1</sup>,
[I-Sheng Fang](https://ishengfang.github.io/)<sup>3†</sup>,
[Yu-Lun Liu](https://yulunalexliu.github.io/)<sup>1</sup>,
[Jun-Cheng Chen](https://homepage.citi.sinica.edu.tw/pages/pullpull/index_en.html)<sup>3</sup>

<sup>1</sup>Department of Computer Science, National Yang Ming Chiao Tung University,
<sup>2</sup>National Taiwan University,
<sup>3</sup>Research Center for Information Technology Innovation, Academia Sinica

<sup>\*</sup>Equal contribution. Work done at Academia Sinica as intern. <sup>†</sup>Internship mentor.

[Project Page](https://shigon255.github.io/4DGRT-project-page/) | [arXiv](https://arxiv.org/abs/2509.10759) | [Dataset](https://huggingface.co/datasets/Shigon/CamVFX-4D)

![4D-GRT teaser](assets/teaser.jpg)

4D-GRT reconstructs a dynamic scene from multi-view videos with 4D Gaussian Splatting, then renders it with
Gaussian ray tracing under physically based camera effects: fisheye lenses, depth of field, and rolling shutter.

## Installation

Requirements: Linux, an NVIDIA RTX GPU, CUDA 11.8, and GCC/G++ 11. The 3DGRT kernels are compiled on
their first use, so keep `CC`/`CXX` pointing to GCC 11 whenever you install or run the code.

```bash
git clone --recursive https://github.com/aiiu-lab/4D-GRT.git
cd 4D-GRT
export CC=gcc-11 CXX=g++-11

conda create -n 4dgrt python=3.11 -y
conda activate 4dgrt
conda install -y cuda-toolkit cmake ninja -c nvidia/label/cuda-11.8.0
conda install -y pytorch==2.1.2 torchvision==0.16.2 pytorch-cuda=11.8 "numpy<2.0" "mkl=2023.2.0" \
  -c pytorch -c nvidia/label/cuda-11.8.0 -c conda-forge
conda install -y -c conda-forge mesa-libgl-devel-cos7-x86_64
pip install setuptools==71.1.0

# 3DGRT ray tracer (our fork of 3DGRUT)
pip install --no-build-isolation -r submodules/3dgrut/requirements.txt
pip install --no-build-isolation -e submodules/3dgrut

pip install --no-build-isolation submodules/simple-knn
pip install --no-build-isolation -r 4DGaussians/requirements.txt
```

## Data

### CamVFX-4D (synthetic)

8 dynamic scenes (`ball`, `basketball_1`, `basketball_2`, `box`, `cat`, `cube`, `lego`, `plant`), each rendered
from 50 cameras over 50 frames under four camera models: pinhole, fisheye, depth of field, and rolling shutter.
Download the scenes from [Hugging Face](https://huggingface.co/datasets/Shigon/CamVFX-4D) and unzip them in the
repository root:

```bash
pip install -U huggingface_hub   # provides the hf command
hf download Shigon/CamVFX-4D ball.zip --repo-type dataset --local-dir .
unzip ball.zip
```

```text
data/self/
  effect_params.csv              # camera-effect parameters of every scene
  ball_pinhole_50cams/           # training data
  ball_fisheye_50cams/           # ground truth of each effect
  ball_dof_50cams/
  ball_rollingshutter_50cams/
```

### Neural 3D Video (DyNeRF)

Download a scene from the [Neural 3D Video dataset](https://github.com/facebookresearch/Neural_3D_Video) to
`data/dynerf/<scene>`, then extract the frames and build the initial point cloud (requires [COLMAP](https://colmap.github.io/)):

```bash
python 4DGaussians/scripts/preprocess_dynerf.py --datadir data/dynerf/coffee_martini
bash 4DGaussians/colmap.sh data/dynerf/coffee_martini llff
python 4DGaussians/scripts/downsample_point.py \
  data/dynerf/coffee_martini/colmap/dense/workspace/fused.ply \
  data/dynerf/coffee_martini/points3D_downsample2.ply
```

## Training

Models are trained on the pinhole videos. Each scene has a config in `4DGaussians/arguments/`.

```bash
python 4DGaussians/train.py -s data/self/ball_pinhole_50cams \
  --configs 4DGaussians/arguments/self_nerf/ball_pinhole.py --model_path output/ball
python 4DGaussians/train.py -s data/dynerf/coffee_martini \
  --configs 4DGaussians/arguments/dynerf/coffee_martini.py --model_path output/coffee_martini
```

## Rendering camera effects

`--effect` selects `fisheye`, `dof`, or `rolling_shutter`. On CamVFX-4D, the effect parameters are read from
`effect_params.csv` and the ground truth from the matching effect dataset; renders are written to
`output/ball/test_<effect>/ours_<iteration>/{renders,gt}`.

```bash
python 4DGaussians/render.py -s data/self/ball_pinhole_50cams --model_path output/ball \
  --skip_train --skip_video                      # pinhole -> output/ball/test
python 4DGaussians/render.py -s data/self/ball_pinhole_50cams --model_path output/ball \
  --skip_train --skip_video --effect fisheye     # -> output/ball/test_fisheye
```

Any effect parameter can also be set directly, for example:

| Effect | Options |
|---|---|
| Fisheye | `--trace_cam_type fisheye --fisheye_fov 180 --radial_coeffs k0 k1 k2 k3 k4 --sensor_width_mm 36` |
| Depth of field | `--use_dof --dof_fstop 0.5 --dof_focus_z 4.0 --dof_spp 16`, sweeps with `--dof_fstop_sweep A B` / `--dof_focus_z_sweep A B` |
| Rolling shutter | `--use_rolling_shutter --shutter_type rolling_tb --rolling_shutter_num_frames 5 --rolling_shutter_fps 24`; `--rolling_shutter_row_chunk_size N` traces N rows at one time, which is faster with almost the same quality |

To render a new camera trajectory starting from the first test view, add `--render_custom --skip_test` with
`--custom_view_mode spiral|linear|rotation` (see `python 4DGaussians/render.py -h`). Under rolling shutter, the
camera also moves during the readout of each frame:

```bash
python 4DGaussians/render.py -s data/dynerf/coffee_martini --model_path output/coffee_martini \
  --skip_train --skip_test --skip_video --render_custom --effect rolling_shutter \
  --custom_view_mode linear --custom_linear_distance 10.0 --num_custom_views 30 --composite_video
```

Other outputs: `--render_depth` writes depth maps and `--fps_test_render` measures the rendering speed.

## Evaluation

```bash
python 4DGaussians/metrics.py --model-path output/ball --split test
python 4DGaussians/metrics.py --model-path output/ball --split test_fisheye --fisheye-circle
```

`metrics.py` reports PSNR, SSIM, and LPIPS (AlexNet and VGG) in `<model_path>/<split>/results.json`.
`--fisheye-circle` evaluates fisheye renders only inside the central circle seen by the training cameras.

## Citation

```bibtex
@inproceedings{liu2027every,
  title     = {Every Camera Effect, Every Time, All at Once: 4D Gaussian Ray Tracing
               for Physics-based Camera Effect Data Generation},
  author    = {Liu, Yi-Ruei and Xie, You-Zhe and Hsu, Yu-Hsiang and Huang, Jing-En
               and Fang, I-Sheng and Liu, Yu-Lun and Chen, Jun-Cheng},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of
               Computer Vision (WACV)},
  year      = {2027}
}
```

## Acknowledgements

This code builds on [4DGaussians](https://github.com/hustvl/4DGaussians) (`4DGaussians/`) and
[3DGRUT](https://github.com/nv-tlabs/3dgrut) (`submodules/3dgrut`). It is released under the
[Apache License 2.0](LICENSE).

This research was supported in part by the National Science and Technology Council (NSTC), Taiwan, under
Grants NSTC 115-2628-E-001-001-MY2, 114-2634-F-002-004, 115-2634-F-001-007, 115-2218-E-001-003,
115-2628-E-A49-007-, and 115-2634-F-A49-011-, and by Academia Sinica under Grant AS-IAIA-114-M10. We thank the
National Center for High-performance Computing (NCHC) of National Applied Research Laboratories (NARLabs) in
Taiwan for providing computational and storage resources, and Google, NVIDIA, and MediaTek Inc. for their
generous donations. Yu-Lun Liu acknowledges the Yushan Young Fellow Program by the MOE in Taiwan.
