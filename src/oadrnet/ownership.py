from __future__ import annotations
import copy
import math
from typing import Any, Mapping, Sequence
import numpy as np

DEPLOYMENT_VERSION = "model.1_deployment_fix"


DEFAULT_OWNER_CORE_BBOX_XYXY = (64.0, 64.0, 320.0, 320.0)


def _points_array(value: Any, name: str) -> np.ndarray:
    points = np.asarray(value, dtype=np.float64)
    if points.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"{name} must have shape (N, 2), got {points.shape}")
    return points


def _validated_bbox(bbox_xyxy: Sequence[float]) -> tuple[float, float, float, float]:
    if len(bbox_xyxy) != 4:
        raise ValueError("owner-core bbox must contain four values")
    xmin, ymin, xmax, ymax = (float(value) for value in bbox_xyxy)
    if not all(math.isfinite(value) for value in (xmin, ymin, xmax, ymax)):
        raise ValueError("owner-core bbox must be finite")
    if not xmin < xmax or not ymin < ymax:
        raise ValueError("owner-core bbox must have positive width and height")
    return xmin, ymin, xmax, ymax


def owner_core_keep_mask(
    points_yx: Any,
    bbox_xyxy: Sequence[float] = DEFAULT_OWNER_CORE_BBOX_XYXY,
) -> np.ndarray:
    """Return membership in [xmin, xmax) x [ymin, ymax) for input-pixel points."""

    points = _points_array(points_yx, "points_yx")
    xmin, ymin, xmax, ymax = _validated_bbox(bbox_xyxy)
    if len(points) == 0:
        return np.zeros(0, dtype=bool)
    rows = points[:, 0]
    cols = points[:, 1]
    return (
        np.isfinite(points).all(axis=1)
        & (cols >= xmin)
        & (cols < xmax)
        & (rows >= ymin)
        & (rows < ymax)
    )


def filter_prediction_to_owner_core(
    prediction: Mapping[str, Any],
    bbox_xyxy: Sequence[float] = DEFAULT_OWNER_CORE_BBOX_XYXY,
) -> dict[str, Any]:
    """Filter offset-refined points while preserving input/metric coordinate alignment."""

    points_yx = _points_array(prediction.get("points_yx_input", []), "points_yx_input")
    points_xy_m = _points_array(prediction.get("points_xy_m", []), "points_xy_m")
    if len(points_yx) != len(points_xy_m):
        raise ValueError(
            "points_yx_input and points_xy_m must remain one-to-one before deployment filtering"
        )
    keep = owner_core_keep_mask(points_yx, bbox_xyxy)
    keep &= np.isfinite(points_xy_m).all(axis=1)
    fixed = copy.deepcopy(dict(prediction))
    fixed["points_yx_input"] = points_yx[keep].tolist()
    fixed["points_xy_m"] = points_xy_m[keep].tolist()
    fixed["owner_core_bbox_xyxy"] = list(_validated_bbox(bbox_xyxy))
    fixed["owner_unique_by_construction"] = True
    fixed["owner_filter"] = {
        "version": DEPLOYMENT_VERSION,
        "boundary_convention": "half_open_[xmin,xmax)_x_[ymin,ymax)",
        "points_before_owner_filter": int(len(points_yx)),
        "points_after_owner_filter": int(keep.sum()),
        "points_removed_outside_owner_core": int((~keep).sum()),
    }
    return fixed
