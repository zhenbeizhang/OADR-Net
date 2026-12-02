from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from .dataset import ManifestContractError


def _points_yx_to_metres(points_yx: np.ndarray, transform: tuple[float, ...]) -> np.ndarray:
    a, b, c, d, e, f = [float(value) for value in transform]
    points = np.asarray(points_yx, dtype=np.float64).reshape(-1, 2)
    if len(points) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    rows, cols = points[:, 0], points[:, 1]
    eastings = a * cols + b * rows + c
    northings = d * cols + e * rows + f
    return np.stack([eastings, northings], axis=1)


def ground_truth_rows_from_batch(targets: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for index, window_id in enumerate(targets["window_id"]):
        points_yx = targets["owned_points_yx"][index].detach().cpu().numpy()
        points_xy_m = _points_yx_to_metres(points_yx, targets["transform"][index])
        rows.append(
            {
                "window_id": window_id,
                "scene_id": targets["scene_id"][index],
                "target_count": int(round(float(targets["eval_count"][index].detach().cpu()))),
                "target_points_xy_m": points_xy_m.tolist(),
                "crs": targets["crs"][index],
            }
        )
    return rows


def validate_prediction_rows(
    predictions: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    pred_ids = [row.get("window_id") for row in predictions]
    gt_ids = [row["window_id"] for row in ground_truth]
    if len(pred_ids) != len(set(pred_ids)):
        failures.append({"check": "duplicate_prediction_window_id"})
    if set(pred_ids) != set(gt_ids):
        failures.append(
            {
                "check": "window_id_set",
                "missing": sorted(set(gt_ids) - set(pred_ids)),
                "unexpected": sorted(set(pred_ids) - set(gt_ids)),
            }
        )
    gt_by_id = {row["window_id"]: row for row in ground_truth}
    for prediction in predictions:
        window_id = prediction.get("window_id")
        if window_id not in gt_by_id:
            continue
        expected = gt_by_id[window_id]
        try:
            raw_count = float(prediction["raw_count"])
        except Exception:
            failures.append({"window_id": window_id, "check": "raw_count_numeric"})
            continue
        if not math.isfinite(raw_count) or raw_count < 0:
            failures.append({"window_id": window_id, "check": "raw_count_finite_nonnegative", "value": raw_count})
        if int(prediction.get("target_count", -1)) != int(expected["target_count"]):
            failures.append(
                {
                    "window_id": window_id,
                    "check": "target_count",
                    "prediction": prediction.get("target_count"),
                    "expected": expected["target_count"],
                }
            )
        points = np.asarray(prediction.get("points_xy_m", []), dtype=np.float64).reshape(-1, 2)
        if not np.isfinite(points).all():
            failures.append({"window_id": window_id, "check": "points_finite"})
        if prediction.get("crs") != expected["crs"]:
            failures.append({"window_id": window_id, "check": "crs"})
    target_sum_prediction = sum(int(row.get("target_count", 0)) for row in predictions)
    target_sum_ground_truth = sum(int(row["target_count"]) for row in ground_truth)
    if target_sum_prediction != target_sum_ground_truth:
        failures.append(
            {
                "check": "aggregate_target_count",
                "prediction": target_sum_prediction,
                "expected": target_sum_ground_truth,
            }
        )
    return {
        "status": "PASS" if not failures else "FAIL",
        "windows": len(ground_truth),
        "target_count": target_sum_ground_truth,
        "failures": failures,
    }


def _count_metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    errors = prediction - target
    mae = float(np.mean(np.abs(errors))) if len(errors) else 0.0
    rmse = float(np.sqrt(np.mean(errors ** 2))) if len(errors) else 0.0
    denominator = float(np.mean(target)) if len(target) else 0.0
    ss_res = float(np.sum(errors ** 2))
    ss_tot = float(np.sum((target - target.mean()) ** 2)) if len(target) else 0.0
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {
        "mae": mae,
        "rmse": rmse,
        "nmae": float(mae / denominator) if denominator > 0 else float("nan"),
        "r2": r2,
        "total_bias": float(errors.sum()),
        "target_total": float(target.sum()),
        "prediction_total": float(prediction.sum()),
    }


def _match_points(prediction: np.ndarray, target: np.ndarray, threshold_m: float) -> tuple[int, int, int]:
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1, 2)
    target = np.asarray(target, dtype=np.float64).reshape(-1, 2)
    if len(prediction) == 0:
        return 0, 0, len(target)
    if len(target) == 0:
        return 0, len(prediction), 0
    distances = np.linalg.norm(prediction[:, None, :] - target[None, :, :], axis=2)
    pred_indices, target_indices = linear_sum_assignment(distances)
    true_positive = int(np.sum(distances[pred_indices, target_indices] <= threshold_m))
    return true_positive, len(prediction) - true_positive, len(target) - true_positive


def evaluate_predictions(
    predictions: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    localization_thresholds_m: tuple[float, ...] = (1.5, 2.5, 4.0),
) -> dict[str, Any]:
    validation = validate_prediction_rows(predictions, ground_truth)
    if validation["status"] != "PASS":
        raise ManifestContractError(f"Prediction schema validation failed: {validation['failures'][:3]}")
    prediction_by_id = {row["window_id"]: row for row in predictions}
    ordered_predictions = [prediction_by_id[row["window_id"]] for row in ground_truth]
    target_counts = np.asarray([row["target_count"] for row in ground_truth], dtype=np.float64)
    predicted_counts = np.asarray([row["raw_count"] for row in ordered_predictions], dtype=np.float64)
    result: dict[str, Any] = {
        "count": _count_metrics(target_counts, predicted_counts),
        "localization": {},
        "schema_validation": validation,
    }
    # Hungarian assignments do not depend on the reporting threshold. Compute
    # each window assignment once and reuse it for all thresholds.
    thresholds = tuple(float(value) for value in localization_thresholds_m)
    counters = {
        threshold: {"tp": 0, "fp": 0, "fn": 0} for threshold in thresholds
    }
    for prediction, target in zip(ordered_predictions, ground_truth):
        predicted_points = np.asarray(
            prediction.get("points_xy_m", []), dtype=np.float64
        ).reshape(-1, 2)
        target_points = np.asarray(
            target.get("target_points_xy_m", []), dtype=np.float64
        ).reshape(-1, 2)
        if len(predicted_points) == 0 or len(target_points) == 0:
            matched_distances = np.empty(0, dtype=np.float64)
        else:
            distances = np.linalg.norm(
                predicted_points[:, None, :] - target_points[None, :, :], axis=2
            )
            pred_indices, target_indices = linear_sum_assignment(distances)
            matched_distances = distances[pred_indices, target_indices]
        for threshold in thresholds:
            true_positive = int(np.sum(matched_distances <= threshold))
            counters[threshold]["tp"] += true_positive
            counters[threshold]["fp"] += len(predicted_points) - true_positive
            counters[threshold]["fn"] += len(target_points) - true_positive

    for threshold in thresholds:
        true_positive = counters[threshold]["tp"]
        false_positive = counters[threshold]["fp"]
        false_negative = counters[threshold]["fn"]
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
        result["localization"][f"f1_at_{threshold:g}m"] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": true_positive,
            "fp": false_positive,
            "fn": false_negative,
        }
    by_scene: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(ground_truth):
        by_scene[row["scene_id"]].append(index)
    result["per_scene_count"] = {}
    for scene_id, indices in sorted(by_scene.items()):
        idx = np.asarray(indices, dtype=np.int64)
        result["per_scene_count"][scene_id] = _count_metrics(target_counts[idx], predicted_counts[idx])
    return result


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
