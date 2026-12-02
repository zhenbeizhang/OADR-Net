"""Rasterize center targets as the maximum of truncated Gaussian kernels."""

import torch


def points_to_heatmap(points, height, width, sigma, device="cpu"):
    """Return a single peak-normalized target on the output pixel grid."""
    output = torch.zeros((height, width), device=device)
    size = int(6 * sigma + 1)
    axis = torch.arange(size, device=device) - size // 2
    line = torch.exp(-axis.square() / (2 * sigma**2))
    weights = line[:, None] * line[None, :]
    weights = weights / weights.amax()
    offsets_y, offsets_x = torch.meshgrid(axis, axis, indexing="ij")
    for y, x in torch.as_tensor(points).reshape(-1, 2).to(torch.int64).tolist():
        if not (0 <= y < height and 0 <= x < width):
            continue
        yy, xx = y + offsets_y, x + offsets_x
        keep = (yy >= 0) & (yy < height) & (xx >= 0) & (xx < width)
        y_valid, x_valid = yy[keep], xx[keep]
        output[y_valid, x_valid] = torch.maximum(output[y_valid, x_valid], weights[keep])
    return output[None, None]
