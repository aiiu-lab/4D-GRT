"""Colormapped depth visualizations (adapted from mip-NeRF)."""

import matplotlib.cm as cm
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def sinebow(h):
    """A cyclic and uniform colormap, see http://basecase.org/env/on-rainbows."""
    f = lambda x: np.sin(np.pi * x) ** 2
    return np.stack([f(3 / 6 - h), f(5 / 6 - h), f(7 / 6 - h)], -1)


def matte(vis, acc, dark=0.8, light=1.0, width=8):
    """Set non-accumulated pixels to a Photoshop-esque checker pattern."""
    bg_mask = np.logical_xor(
        (np.arange(acc.shape[0]) % (2 * width) // width)[:, None],
        (np.arange(acc.shape[1]) % (2 * width) // width)[None, :],
    )
    bg = np.where(bg_mask, light, dark)
    return vis * acc[:, :, None] + (bg * (1 - acc))[:, :, None]


def weighted_percentile(x, w, ps, assume_sorted=False):
    """Compute the weighted percentile(s) of a single vector."""
    x = x.reshape([-1])
    w = w.reshape([-1])
    if not assume_sorted:
        sortidx = np.argsort(x)
        x, w = x[sortidx], w[sortidx]
    acc_w = np.cumsum(w)
    return np.interp(np.array(ps) * (acc_w[-1] / 100), acc_w, x)


def visualize_cmap(
    value,
    weight,
    colormap,
    lo=None,
    hi=None,
    percentile=99.0,
    curve_fn=lambda x: x,
    modulus=None,
    matte_background=True,
):
    """Visualize a 1D image and a 1D weighting according to some colormap.
    from mipnerf

    Args:
      value: A 1D image.
      weight: A weight map, in [0, 1].
      colormap: A colormap function.
      lo: The lower bound to use when rendering, if None then use a percentile.
      hi: The upper bound to use when rendering, if None then use a percentile.
      percentile: What percentile of the value map to crop to when automatically
        generating `lo` and `hi`. Depends on `weight` as well as `value'.
      curve_fn: A curve function that gets applied to `value`, `lo`, and `hi`
        before the rest of visualization. Good choices: x, 1/(x+eps), log(x+eps).
      modulus: If not None, mod the normalized value by `modulus`. Use (0, 1]. If
        `modulus` is not None, `lo`, `hi` and `percentile` will have no effect.
      matte_background: If True, matte the image over a checkerboard.

    Returns:
      A colormap rendering.
    """
    # Identify the values that bound the middle of `value' according to `weight`.
    if lo is None or hi is None:
        lo_auto, hi_auto = weighted_percentile(
            value, weight, [50 - percentile / 2, 50 + percentile / 2]
        )
        # If `lo` or `hi` are None, use the automatically-computed bounds above.
        eps = np.finfo(np.float32).eps
        lo = lo or (lo_auto - eps)
        hi = hi or (hi_auto + eps)

    # Curve all values.
    value, lo, hi = [curve_fn(x) for x in [value, lo, hi]]

    # Wrap the values around if requested.
    if modulus:
        value = np.mod(value, modulus) / modulus
    else:
        # Otherwise, just scale to [0, 1].
        value = np.nan_to_num(
            np.clip((value - np.minimum(lo, hi)) / np.abs(hi - lo), 0, 1)
        )
    if weight is not None:
        value *= weight
    else:
        weight = np.ones_like(value)
    if colormap:
        colorized = colormap(value)[..., :3]
    else:
        assert len(value.shape) == 3 and value.shape[-1] == 3
        colorized = value

    return matte(colorized, weight) if matte_background else colorized


def visualize_depth(
    x, acc=None, lo=None, hi=None, depth_curve_fn=lambda x: -np.log(x + 1e-6)
):
    """Visualizes depth maps."""
    return visualize_cmap(
        x,
        acc,
        cm.get_cmap("turbo"),
        curve_fn=depth_curve_fn,
        lo=lo,
        hi=hi,
        matte_background=False,
    )


def append_depth_colorbar(vis, lo, hi, depth_curve_fn=lambda x: -np.log(x + 1e-6), ticks=5, pad=10, bar_width=28, label_width=108):
    h = vis.shape[0]
    curve_lo = float(depth_curve_fn(np.array(lo, dtype=np.float32)))
    curve_hi = float(depth_curve_fn(np.array(hi, dtype=np.float32)))
    values = np.linspace(curve_hi, curve_lo, h, dtype=np.float32)[:, None]
    denom = max(abs(curve_hi - curve_lo), 1e-8)
    normalized = np.clip((values - min(curve_lo, curve_hi)) / denom, 0.0, 1.0)
    bar = cm.get_cmap("turbo")(normalized)[..., :3]
    bar = np.repeat(bar, bar_width, axis=1).astype(np.float32)

    canvas = np.ones((h, pad + bar_width + label_width, 3), dtype=np.float32)
    canvas[:, pad:pad + bar_width, :] = bar

    image = Image.fromarray((canvas * 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    font_size = max(18, h // 28)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()
    tick_values = np.linspace(hi, lo, ticks)
    x0 = pad + bar_width
    for tick_value in tick_values:
        t = 0.0 if hi == lo else (hi - tick_value) / (hi - lo)
        y = int(round(t * (h - 1)))
        draw.line((x0 - 5, y, x0 + 3, y), fill=(0, 0, 0), width=2)
        draw.text((x0 + 8, max(0, y - font_size // 2)), f"{tick_value:.2f}", fill=(0, 0, 0), font=font)

    return np.concatenate([vis, np.asarray(image).astype(np.float32) / 255.0], axis=1)


def depth_visualizer(frame, opacity):
    curve_fn = lambda x: -np.log(x + 1e-6)
    valid_mask = np.isfinite(frame) & (frame > 0)
    if opacity is not None:
        valid_mask &= opacity > 0
    if np.any(valid_mask):
        lo = float(np.min(frame[valid_mask]))
        hi = float(np.max(frame[valid_mask]))
    else:
        lo = 0.0
        hi = 1.0
    if hi <= lo + 1e-8:
        hi = lo + 1e-6
    vis = visualize_depth(
        frame,
        opacity,
        lo=lo,
        hi=hi,
        depth_curve_fn=curve_fn,
    )
    return append_depth_colorbar(vis, lo=lo, hi=hi, depth_curve_fn=curve_fn)
