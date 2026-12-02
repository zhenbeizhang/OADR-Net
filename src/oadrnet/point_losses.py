from __future__ import annotations


import math


from typing import Any


import torch


import torch.nn.functional as F


from .density import _center_heatmaps, _gaussian_density, _output_mask, _scaled_points_yx


INPUT_SIZE = 384


DENSITY_SIZE = 64


POINT_SIZE = 128


def _point_mass_map(points_yx: list[torch.Tensor], size: int, device: torch.device) -> torch.Tensor:
    output = torch.zeros((len(points_yx), 1, size, size), device=device)
    for batch_index, points in enumerate(points_yx):
        if len(points) == 0:
            continue
        cells = torch.floor(points * (float(size) / float(INPUT_SIZE))).long()
        rows = cells[:, 0].clamp(0, size - 1)
        cols = cells[:, 1].clamp(0, size - 1)
        output[batch_index, 0].index_put_(
            (rows, cols),
            torch.ones_like(rows, dtype=output.dtype),
            accumulate=True,
        )
    return output


def _disk_sum(point_mass: torch.Tensor, radius_cells: float) -> torch.Tensor:
    extent = max(int(math.ceil(radius_cells)), 1)
    coords = torch.arange(-extent, extent + 1, device=point_mass.device, dtype=point_mass.dtype)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    kernel = ((yy.square() + xx.square()) <= radius_cells**2).to(point_mass.dtype)[None, None]
    return F.conv2d(point_mass, kernel, padding=extent)


def _local_crowding_map(targets: dict[str, Any], output_size: int = POINT_SIZE) -> torch.Tensor:
    visible_mass = _point_mass_map(targets["visible_points_yx"], output_size, targets["loss_mask"].device)
    owned_mass = _point_mass_map(targets["owned_points_yx"], output_size, targets["loss_mask"].device)
    metres_per_cell = float(targets["gsd_m"][0]) * float(INPUT_SIZE) / float(output_size)
    radius_cells = 8.0 / metres_per_cell
    local_count = _disk_sum(visible_mass, radius_cells)
    other_count = (local_count - owned_mass).clamp_min(0.0)
    return (torch.log1p(other_count) / math.log(8.0)).clamp(0.0, 1.0)


def _point_regression_targets(
    targets: dict[str, Any],
    output_size: int = POINT_SIZE,
) -> dict[str, torch.Tensor]:
    device = targets["loss_mask"].device
    batch_size = len(targets["owned_points_yx"])
    offset_sum = torch.zeros((batch_size, 2, output_size, output_size), device=device)
    observability_sum = torch.zeros((batch_size, 1, output_size, output_size), device=device)
    point_count = torch.zeros((batch_size, 1, output_size, output_size), device=device)
    scale = float(output_size) / float(INPUT_SIZE)

    for batch_index, (owned_points, visible_points, owned_areas) in enumerate(
        zip(
            targets["owned_points_yx"],
            targets["visible_points_yx"],
            targets["owned_area_m2"],
        )
    ):
        gsd_m = float(targets["gsd_m"][batch_index])
        scaled_points = owned_points * scale
        cells = torch.floor(scaled_points).long()
        rows = cells[:, 0].clamp(0, output_size - 1).detach().cpu().tolist()
        cols = cells[:, 1].clamp(0, output_size - 1).detach().cpu().tolist()

        if len(visible_points) <= 1:
            nearest_values = [6.0] * len(owned_points)
        else:
            distances = torch.linalg.vector_norm(
                visible_points.unsqueeze(0) - owned_points.unsqueeze(1),
                dim=2,
            ) * gsd_m
            self_indices = torch.argmin(distances, dim=1)
            distances[
                torch.arange(len(owned_points), device=device),
                self_indices,
            ] = torch.inf
            nearest_values = (
                torch.min(distances, dim=1).values.clamp_max(6.0).detach().cpu().tolist()
            )
        area_values = owned_areas.detach().cpu().tolist()

        for point_index in range(len(owned_points)):
            scaled = scaled_points[point_index]
            cell = cells[point_index]
            row = int(rows[point_index])
            col = int(cols[point_index])
            cell_center = cell.to(scaled.dtype) + 0.5
            offset_sum[batch_index, :, row, col] += scaled - cell_center

            nearest_m = float(nearest_values[point_index])
            spacing_visibility = min(max((nearest_m - 1.5) / 4.5, 0.0), 1.0)
            area_m2 = float(area_values[point_index])
            size_visibility = min(max((area_m2 - 3.0) / 9.0, 0.0), 1.0)
            observability = 0.6 * spacing_visibility + 0.4 * size_visibility
            observability_sum[batch_index, 0, row, col] += observability
            point_count[batch_index, 0, row, col] += 1.0

    normalizer = point_count.clamp_min(1.0)
    return {
        "offset": offset_sum / normalizer,
        "observability": observability_sum / normalizer,
        "point_count": point_count,
        "point_mask": (point_count > 0).float(),
    }


def density_asymmetric_centernet_focal(
    center_logits: torch.Tensor,
    center_target: torch.Tensor,
    point_mask: torch.Tensor,
    crowding: torch.Tensor,
    output_mask: torch.Tensor,
) -> torch.Tensor:
    probability = torch.sigmoid(center_logits).clamp(1e-5, 1.0 - 1e-5)
    positive = point_mask * output_mask
    negative = (1.0 - positive) * output_mask
    positive_weight = 1.0 + 1.5 * crowding
    negative_region_weight = 1.0 + (1.0 - crowding)
    gaussian_negative_weight = (1.0 - center_target).pow(4)

    positive_loss = -torch.log(probability) * (1.0 - probability).pow(2) * positive_weight * positive
    negative_loss = (
        -torch.log(1.0 - probability)
        * probability.pow(2)
        * gaussian_negative_weight
        * negative_region_weight
        * negative
    )
    positive_count = positive.sum()
    if float(positive_count.detach()) > 0:
        return (positive_loss.sum() + negative_loss.sum()) / positive_count
    return negative_loss.sum() / negative.sum().clamp_min(1.0)


def _masked_point_regression_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    point_count: torch.Tensor,
    output_mask: torch.Tensor,
) -> torch.Tensor:
    mask = (point_count > 0).float() * output_mask
    loss = F.smooth_l1_loss(prediction, target, reduction="none")
    if loss.shape[1] != mask.shape[1]:
        mask = mask.expand(-1, loss.shape[1], -1, -1)
    return (loss * mask).sum() / mask.sum().clamp_min(1.0)


def local_mass_consistency_loss(
    center_logits: torch.Tensor,
    density: torch.Tensor,
    point_output_mask: torch.Tensor,
    density_output_mask: torch.Tensor,
    density_scale: float,
) -> torch.Tensor:
    probability = torch.sigmoid(center_logits) * point_output_mask
    soft_point_mass = probability.pow(8)
    point_cells = F.adaptive_avg_pool2d(soft_point_mass, (8, 8)) * (POINT_SIZE // 8) ** 2
    density_count_mass = (density.detach() / density_scale) * density_output_mask
    density_cells = F.adaptive_avg_pool2d(density_count_mass, (8, 8)) * (DENSITY_SIZE // 8) ** 2
    valid_cells = (F.adaptive_avg_pool2d(point_output_mask, (8, 8)) > 0.5).float()
    return (torch.abs(point_cells - density_cells) * valid_cells).sum() / valid_cells.sum().clamp_min(1.0)


def compute_point_losses(
    outputs: dict[str, torch.Tensor],
    targets: dict[str, Any],
    loss_settings: dict[str, Any],
    density_scale: float,
) -> dict[str, torch.Tensor]:
    device = outputs["density"].device
    density_mask = _output_mask(targets, DENSITY_SIZE)
    point_mask_output = _output_mask(targets, POINT_SIZE)

    center_target = _center_heatmaps(
        _scaled_points_yx(targets, POINT_SIZE),
        POINT_SIZE,
        sigma=loss_settings["center_sigma_cells"],
        device=device,
    ) * point_mask_output
    regression_targets = _point_regression_targets(targets, POINT_SIZE)
    crowding = _local_crowding_map(targets, POINT_SIZE) * point_mask_output
    center_loss = density_asymmetric_centernet_focal(
        outputs["center_logits"],
        center_target,
        regression_targets["point_mask"],
        crowding,
        point_mask_output,
    )
    offset_loss = _masked_point_regression_loss(
        outputs["offsets"],
        regression_targets["offset"],
        regression_targets["point_count"],
        point_mask_output,
    )
    observability_loss = _masked_point_regression_loss(
        torch.sigmoid(outputs["observability_logits"]),
        regression_targets["observability"],
        regression_targets["point_count"],
        point_mask_output,
    )
    consistency_loss = local_mass_consistency_loss(
        outputs["center_logits"],
        outputs["density"],
        point_mask_output,
        density_mask,
        density_scale,
    )
    point_loss = center_loss + offset_loss + 0.25 * observability_loss + 0.1 * consistency_loss
    return {
        "center": center_loss,
        "offset": offset_loss,
        "observability": observability_loss,
        "consistency": consistency_loss,
        "point": point_loss,
        "center_probability_mean": (torch.sigmoid(outputs["center_logits"]) * point_mask_output).mean(),
        "observability_mean": torch.sigmoid(outputs["observability_logits"]).mean(),
    }
