from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .density import _center_heatmaps, _output_mask, _scaled_points_yx


INPUT_SIZE = 384
POINT_SIZE = 128


def _standard_offset_targets(
    owned_points_yx: list[torch.Tensor],
    output_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build subpixel y/x targets from owned centers only."""

    batch_size = len(owned_points_yx)
    offset_sum = torch.zeros((batch_size, 2, output_size, output_size), device=device)
    point_count = torch.zeros((batch_size, 1, output_size, output_size), device=device)
    scale = float(output_size) / float(INPUT_SIZE)
    for batch_index, points in enumerate(owned_points_yx):
        if len(points) == 0:
            continue
        scaled = points * scale
        cells = torch.floor(scaled).long()
        rows = cells[:, 0].clamp(0, output_size - 1)
        cols = cells[:, 1].clamp(0, output_size - 1)
        offsets = scaled - (cells.to(scaled.dtype) + 0.5)
        for point_index in range(len(points)):
            row = int(rows[point_index])
            col = int(cols[point_index])
            offset_sum[batch_index, :, row, col] += offsets[point_index]
            point_count[batch_index, 0, row, col] += 1.0
    return offset_sum / point_count.clamp_min(1.0), point_count


def centernet_focal_loss(
    probability: torch.Tensor,
    target: torch.Tensor,
    alpha: float = 2.0,
    beta: float = 4.0,
) -> torch.Tensor:
    """CenterNet focal loss for the architecture-matched control."""

    positive = target.eq(1).float()
    negative = target.lt(1).float()
    negative_weight = (1.0 - target).pow(beta)
    probability = probability.clamp(1e-6, 1.0 - 1e-6)
    positive_loss = (
        -torch.log(probability) * (1.0 - probability).pow(alpha) * positive
    )
    negative_loss = (
        -torch.log(1.0 - probability)
        * probability.pow(alpha)
        * negative_weight
        * negative
    )
    positive_count = positive.sum()
    if float(positive_count.detach()) == 0.0:
        return negative_loss.sum()
    return (positive_loss.sum() + negative_loss.sum()) / positive_count


def compute_matched_center_point_losses(
    outputs: dict[str, torch.Tensor],
    targets: dict[str, Any],
    loss_settings: dict[str, Any],
) -> dict[str, torch.Tensor]:
    output_mask = _output_mask(targets, POINT_SIZE)
    center_target = _center_heatmaps(
        _scaled_points_yx(targets, POINT_SIZE),
        POINT_SIZE,
        sigma=loss_settings["center_sigma_cells"],
        device=outputs["center_logits"].device,
    ) * output_mask
    probability = torch.sigmoid(outputs["center_logits"]) * output_mask
    center_loss = centernet_focal_loss(probability, center_target)

    offset_target, point_count = _standard_offset_targets(
        targets["owned_points_yx"],
        POINT_SIZE,
        outputs["center_logits"].device,
    )
    point_mask = (point_count > 0).float() * output_mask
    offset_map = F.smooth_l1_loss(
        outputs["offsets"],
        offset_target,
        reduction="none",
    )
    offset_mask = point_mask.expand(-1, 2, -1, -1)
    offset_loss = (offset_map * offset_mask).sum() / offset_mask.sum().clamp_min(1.0)
    objective = center_loss + loss_settings["offset_weight"] * offset_loss
    return {
        "center": center_loss,
        "offset": offset_loss,
        "point": objective,
        "center_probability_mean": probability.mean(),
    }
