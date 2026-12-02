from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .density import _output_mask
from .suppression import INPUT_SIZE, POINT_SIZE, _greedy_dynamic_radius_nms


@torch.no_grad()
def decode_matched_center_points(
    outputs: dict[str, torch.Tensor],
    targets: dict[str, Any],
    threshold: float = 0.5,
    nms_radius_m: float = 2.5,
) -> list[np.ndarray]:
    """Fixed CenterNet decoding followed by post-offset owned-core filtering."""

    output_mask = _output_mask(targets, POINT_SIZE).bool()
    center = torch.sigmoid(outputs["center_logits"])
    masked_center = center * output_mask
    pooled = F.max_pool2d(masked_center, kernel_size=3, stride=1, padding=1)
    candidates = (
        (masked_center >= pooled)
        & (masked_center >= float(threshold))
        & output_mask
    )
    input_mask = targets["loss_mask"].bool()
    scale = float(INPUT_SIZE) / float(POINT_SIZE)
    decoded: list[np.ndarray] = []
    for batch_index in range(center.shape[0]):
        rows, cols = torch.nonzero(candidates[batch_index, 0], as_tuple=True)
        if len(rows) == 0:
            decoded.append(np.zeros((0, 2), dtype=np.float32))
            continue
        scores = center[batch_index, 0, rows, cols]
        offsets = outputs["offsets"][batch_index, :, rows, cols].transpose(0, 1)
        coordinates = (
            torch.stack([rows.float() + 0.5, cols.float() + 0.5], dim=1)
            + offsets
        ) * scale

        input_rows = torch.floor(coordinates[:, 0]).long()
        input_cols = torch.floor(coordinates[:, 1]).long()
        inside = (
            (input_rows >= 0)
            & (input_rows < INPUT_SIZE)
            & (input_cols >= 0)
            & (input_cols < INPUT_SIZE)
        )
        safe_rows = input_rows.clamp(0, INPUT_SIZE - 1)
        safe_cols = input_cols.clamp(0, INPUT_SIZE - 1)
        inside &= input_mask[batch_index, 0, safe_rows, safe_cols]
        coordinates = coordinates[inside]
        scores = scores[inside]
        if len(scores) == 0:
            decoded.append(np.zeros((0, 2), dtype=np.float32))
            continue

        coordinates_np = coordinates.detach().cpu().numpy().astype(np.float32)
        scores_np = scores.detach().cpu().numpy().astype(np.float32)
        order = np.argsort(-scores_np, kind="stable")
        radii_m = np.full(len(scores_np), float(nms_radius_m), dtype=np.float32)
        kept = _greedy_dynamic_radius_nms(
            coordinates_np,
            radii_m,
            order,
            float(targets["gsd_m"][batch_index]),
        )
        decoded.append(
            coordinates_np[np.asarray(kept, dtype=np.int64)].reshape(-1, 2)
        )
    return decoded
