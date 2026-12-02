from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .density import _output_mask
from .suppression import INPUT_SIZE, POINT_SIZE, _greedy_dynamic_radius_nms




@torch.no_grad()
def extract_candidates(
    outputs: dict[str, torch.Tensor],
    targets: dict[str, Any],
    minimum_score: float = 0.05,
) -> list[dict[str, np.ndarray]]:
    output_mask = _output_mask(targets, POINT_SIZE).bool()
    center = torch.sigmoid(outputs["center_logits"])
    pooled = F.max_pool2d(center * output_mask, kernel_size=3, stride=1, padding=1)
    candidate_mask = (center >= pooled) & (center >= float(minimum_score)) & output_mask
    observability = torch.sigmoid(outputs["observability_logits"])
    crowding = (torch.log1p(outputs["local_density_mass"]) / np.log(9.0)).clamp(0.0, 1.0)
    scale = float(INPUT_SIZE) / float(POINT_SIZE)
    candidates = []
    for batch_index in range(center.shape[0]):
        rows, cols = torch.nonzero(candidate_mask[batch_index, 0], as_tuple=True)
        scores = center[batch_index, 0, rows, cols]
        offsets = outputs["offsets"][batch_index, :, rows, cols].transpose(0, 1)
        coordinates = (
            torch.stack([rows.float() + 0.5, cols.float() + 0.5], dim=1) + offsets
        ) * scale
        candidates.append(
            {
                "points_yx": coordinates.detach().cpu().numpy().astype(np.float32, copy=False),
                "scores": scores.detach().cpu().numpy().astype(np.float32, copy=False),
                "observability": observability[
                    batch_index, 0, rows, cols
                ].detach().cpu().numpy().astype(np.float32, copy=False),
                "crowding": crowding[
                    batch_index, 0, rows, cols
                ].detach().cpu().numpy().astype(np.float32, copy=False),
            }
        )
    return candidates


@torch.no_grad()
def decode_points(
    outputs: dict[str, torch.Tensor],
    targets: dict[str, Any],
    decoder_config: dict[str, Any],
) -> list[np.ndarray]:
    candidates = extract_candidates(
        outputs,
        targets,
        minimum_score=decoder_config["minimum_candidate_score"],
    )
    decoded = []
    for batch_index, candidate in enumerate(candidates):
        scores = candidate["scores"]
        if len(scores) == 0:
            decoded.append(np.zeros((0, 2), dtype=np.float32))
            continue
        threshold = np.clip(
            float(decoder_config["threshold_base"])
            + float(decoder_config["threshold_observability_coefficient"])
            * candidate["observability"]
            - float(decoder_config["threshold_crowding_coefficient"])
            * candidate["crowding"],
            float(decoder_config["threshold_clip"][0]),
            float(decoder_config["threshold_clip"][1]),
        )
        eligible = np.flatnonzero(scores >= threshold)
        if len(eligible) == 0:
            decoded.append(np.zeros((0, 2), dtype=np.float32))
            continue
        radii_m = np.clip(
            float(decoder_config["radius_base_m"])
            + float(decoder_config["radius_observability_coefficient"])
            * candidate["observability"]
            - float(decoder_config["radius_crowding_coefficient"])
            * candidate["crowding"],
            float(decoder_config["radius_clip_m"][0]),
            float(decoder_config["radius_clip_m"][1]),
        )
        order = eligible[np.argsort(-scores[eligible], kind="stable")]
        kept = _greedy_dynamic_radius_nms(
            candidate["points_yx"],
            radii_m,
            order,
            float(targets["gsd_m"][batch_index]),
        )
        points = candidate["points_yx"][np.asarray(kept, dtype=np.int64)]
        decoded.append(points.astype(np.float32, copy=False).reshape(-1, 2))
    return decoded
