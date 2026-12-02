from typing import Any
import torch

def move_oadr_batch(
    batch: tuple[torch.Tensor, dict[str, Any]],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any]]:
    images, targets = batch
    moved = dict(targets)
    for key in (
        "eval_count",
        "point_map",
        "semantic_visible_ge3m2",
        "valid_mask",
        "core_mask",
        "loss_mask",
    ):
        moved[key] = targets[key].to(device, non_blocking=True)
    for key in ("owned_points_yx", "visible_points_yx", "owned_area_m2", "visible_area_m2"):
        moved[key] = [value.to(device, non_blocking=True) for value in targets[key]]
    return images.to(device, non_blocking=True), moved
