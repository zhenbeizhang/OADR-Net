from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset


PRIMARY_SCOPE = "ge3m2"


class ManifestContractError(RuntimeError):
    """Raised when a frozen label, manifest row, and adapter target disagree."""


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _mask_to_box(mask: np.ndarray) -> list[float]:
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    return [float(cols.min()), float(rows.min()), float(cols.max() + 1), float(rows.max() + 1)]


def _annotation_mask(annotation: dict[str, Any], height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    for polygon in annotation.get("segmentation", []):
        coords = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
        if len(coords) < 3:
            continue
        coords[:, 0] = np.clip(coords[:, 0], 0.0, width - 1.0)
        coords[:, 1] = np.clip(coords[:, 1], 0.0, height - 1.0)
        points = np.rint(coords).astype(np.int32)
        cv2.fillPoly(mask, [points], 1)
    return mask.astype(bool)


def _normalise_image(
    image: np.ndarray,
    valid: np.ndarray,
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
) -> np.ndarray:
    """Per-window robust scaling shared by every baseline.

    Statistics are derived only from valid pixels in the current input, so no
    validation or outer-test distribution is used to fit preprocessing state.
    """
    image = image.astype(np.float32, copy=False)
    output = np.zeros_like(image, dtype=np.float32)
    valid_bool = valid.astype(bool)
    for channel in range(image.shape[0]):
        values = image[channel][valid_bool]
        if values.size == 0:
            continue
        low, high = np.percentile(values, [lower_percentile, upper_percentile])
        if not np.isfinite(low) or not np.isfinite(high) or high <= low:
            low = float(values.min())
            high = float(values.max())
        scale = max(float(high - low), 1.0)
        output[channel] = np.clip((image[channel] - float(low)) / scale, 0.0, 1.0)
        output[channel][~valid_bool] = 0.0
    return output


def _normalise_image_with_stats(
    image: np.ndarray,
    valid: np.ndarray,
    mean: tuple[float, ...],
    std: tuple[float, ...],
) -> np.ndarray:
    image = image.astype(np.float32, copy=False)
    mean_array = np.asarray(mean, dtype=np.float32).reshape(-1, 1, 1)
    std_array = np.asarray(std, dtype=np.float32).reshape(-1, 1, 1)
    if len(mean_array) != image.shape[0] or len(std_array) != image.shape[0]:
        raise ManifestContractError(
            f"Normalisation stats have {len(mean_array)} channels for an image with {image.shape[0]} channels"
        )
    output = (image - mean_array) / np.maximum(std_array, 1e-6)
    output[:, ~valid.astype(bool)] = 0.0
    return output.astype(np.float32, copy=False)


def _transform_points(
    points: np.ndarray,
    size: int,
    rotations: int,
    flip_horizontal: bool,
    flip_vertical: bool,
) -> np.ndarray:
    output = np.asarray(points, dtype=np.float32).reshape(-1, 2).copy()
    for _ in range(rotations % 4):
        if len(output):
            old_rows = output[:, 0].copy()
            old_cols = output[:, 1].copy()
            output[:, 0] = size - 1.0 - old_cols
            output[:, 1] = old_rows
    if flip_horizontal and len(output):
        output[:, 1] = size - 1.0 - output[:, 1]
    if flip_vertical and len(output):
        output[:, 0] = size - 1.0 - output[:, 0]
    return output


def _transform_raster(
    array: np.ndarray,
    rotations: int,
    flip_horizontal: bool,
    flip_vertical: bool,
) -> np.ndarray:
    output = np.rot90(array, k=rotations % 4, axes=(-2, -1))
    if flip_horizontal:
        output = np.flip(output, axis=-1)
    if flip_vertical:
        output = np.flip(output, axis=-2)
    return np.ascontiguousarray(output)


class BenchmarkIndex:
    """Immutable in-memory index over the frozen acquisition-group benchmark."""

    def __init__(
        self,
        data_root: str | Path,
        split_root: str | Path,
        *,
        expected_freeze_id: str,
        expected_split_sha256: str,
    ) -> None:
        self.data_root = Path(data_root).resolve()
        self.split_root = Path(split_root).resolve()
        self.expected_freeze_id = expected_freeze_id
        self.expected_split_sha256 = expected_split_sha256
        self.accessed_manifests: list[str] = []
        self._verify_frozen_protocol()

        self.windows = {row["window_id"]: row for row in _read_csv(self.data_root / "windows.csv")}
        self.references: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in _read_csv(self.data_root / "window_reference_points.csv"):
            self.references[row["window_id"]].append(row)

        with (self.data_root / "instances_coco.json").open("r", encoding="utf-8") as handle:
            coco = json.load(handle)
        self.coco_images = {item["id"]: item for item in coco["images"]}
        self.image_by_window = {item["window_id"]: item for item in coco["images"]}
        self.annotations: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for annotation in coco["annotations"]:
            window_id = self.coco_images[annotation["image_id"]]["window_id"]
            self.annotations[window_id].append(annotation)

        if len(self.windows) != 720 or len(self.image_by_window) != 720:
            raise ManifestContractError(
                f"Frozen index expected 720 windows, found windows={len(self.windows)}, "
                f"COCO images={len(self.image_by_window)}"
            )

    def _verify_frozen_protocol(self) -> None:
        with (self.data_root / "FROZEN.json").open("r", encoding="utf-8") as handle:
            frozen = json.load(handle)
        with (self.split_root / "AUDIT_SUMMARY.json").open("r", encoding="utf-8") as handle:
            split_audit = json.load(handle)
        if frozen.get("freeze_id") != self.expected_freeze_id:
            raise ManifestContractError(
                f"Freeze mismatch: expected {self.expected_freeze_id}, got {frozen.get('freeze_id')}"
            )
        if not frozen.get("benchmark_frozen", False):
            raise ManifestContractError("Benchmark release is not marked frozen")
        if split_audit.get("audit_status") != "PASS":
            raise ManifestContractError("Nested scene split audit is not PASS")
        if split_audit.get("dataset_freeze_id") != self.expected_freeze_id:
            raise ManifestContractError("Split references a different dataset freeze")
        if split_audit.get("split_sha256") != self.expected_split_sha256:
            raise ManifestContractError(
                f"Split mismatch: expected {self.expected_split_sha256}, "
                f"got {split_audit.get('split_sha256')}"
            )
        if not split_audit.get("hash_check", {}).get("matches", False):
            raise ManifestContractError("Split hash recomputation did not pass")

    def read_manifest(self, manifest_path: str | Path) -> list[dict[str, str]]:
        path = Path(manifest_path).resolve()
        try:
            path.relative_to(self.split_root)
        except ValueError as exc:
            raise ManifestContractError(f"Manifest is outside frozen split root: {path}") from exc
        rows = _read_csv(path)
        self.accessed_manifests.append(str(path))
        if not rows:
            raise ManifestContractError(f"Manifest is empty: {path}")
        window_ids = [row["window_id"] for row in rows]
        if len(window_ids) != len(set(window_ids)):
            raise ManifestContractError(f"Duplicate window_id in manifest: {path}")
        missing = sorted(set(window_ids) - set(self.windows))
        if missing:
            raise ManifestContractError(f"Unknown windows in manifest {path}: {missing[:5]}")
        return rows

    def primary_annotations(self, window_id: str, owned_only: bool) -> list[dict[str, Any]]:
        annotations = [
            annotation
            for annotation in self.annotations[window_id]
            if _as_bool(annotation.get("reliable_ge3m2"))
        ]
        if owned_only:
            annotations = [annotation for annotation in annotations if _as_bool(annotation.get("is_owned"))]
        return annotations

    def audit_manifest(self, manifest_path: str | Path) -> dict[str, Any]:
        path = Path(manifest_path).resolve()
        rows = self.read_manifest(path)
        failures: list[dict[str, Any]] = []
        totals = {
            "windows": len(rows),
            "scenes": len({row["scene_id"] for row in rows}),
            "manifest_count_ge3m2": 0,
            "manifest_count_all": 0,
            "coco_owned_ge3m2": 0,
            "reference_owned_ge3m2": 0,
            "coco_visible_ge3m2": 0,
            "empty_ge3m2": 0,
            "point_pixel_collisions": 0,
            "max_reference_transform_error_m": 0.0,
        }
        required_dirs = ("images", "valid_masks", "core_masks")
        for row in rows:
            window_id = row["window_id"]
            master = self.windows[window_id]
            manifest_count = int(row["count_ge3m2"])
            manifest_all = int(row["count_all"])
            owned_annotations = self.primary_annotations(window_id, owned_only=True)
            visible_annotations = self.primary_annotations(window_id, owned_only=False)
            owned_references = [
                ref
                for ref in self.references[window_id]
                if _as_bool(ref["is_owned"]) and _as_bool(ref["reliable_ge3m2"])
            ]
            references_by_crown = {ref["crown_id"]: ref for ref in owned_references}
            totals["manifest_count_ge3m2"] += manifest_count
            totals["manifest_count_all"] += manifest_all
            totals["coco_owned_ge3m2"] += len(owned_annotations)
            totals["reference_owned_ge3m2"] += len(owned_references)
            totals["coco_visible_ge3m2"] += len(visible_annotations)
            totals["empty_ge3m2"] += int(manifest_count == 0)

            rounded_points = [
                (int(round(float(ann["reference_row"]))), int(round(float(ann["reference_col"]))))
                for ann in owned_annotations
            ]
            totals["point_pixel_collisions"] += len(rounded_points) - len(set(rounded_points))
            transform = json.loads(master["input_transform"])
            a, b, c, d, e, f = [float(value) for value in transform]
            for annotation in owned_annotations:
                crown_id = annotation["canonical_crown_id"]
                reference = references_by_crown.get(crown_id)
                if reference is None:
                    failures.append({"window_id": window_id, "check": "missing_reference_crown", "crown_id": crown_id})
                    continue
                col = float(annotation["reference_col"])
                row_value = float(annotation["reference_row"])
                easting = a * col + b * row_value + c
                northing = d * col + e * row_value + f
                error_m = float(
                    np.hypot(
                        easting - float(reference["reference_easting_m"]),
                        northing - float(reference["reference_northing_m"]),
                    )
                )
                totals["max_reference_transform_error_m"] = max(
                    totals["max_reference_transform_error_m"], error_m
                )
                if error_m > 1e-5:
                    failures.append(
                        {
                            "window_id": window_id,
                            "check": "reference_transform_error_m",
                            "crown_id": crown_id,
                            "error_m": error_m,
                        }
                    )
            checks = {
                "manifest_vs_master_ge3m2": (manifest_count, int(master["count_ge3m2"])),
                "manifest_vs_coco_owned_ge3m2": (manifest_count, len(owned_annotations)),
                "manifest_vs_reference_owned_ge3m2": (manifest_count, len(owned_references)),
                "manifest_vs_master_all": (manifest_all, int(master["count_all"])),
            }
            for check, (left, right) in checks.items():
                if left != right:
                    failures.append({"window_id": window_id, "check": check, "left": left, "right": right})
            if row["scene_id"] != master["scene_id"]:
                failures.append(
                    {
                        "window_id": window_id,
                        "check": "scene_id",
                        "left": row["scene_id"],
                        "right": master["scene_id"],
                    }
                )
            for directory in required_dirs:
                raster_path = self.data_root / directory / f"{window_id}.tif"
                if not raster_path.exists():
                    failures.append(
                        {"window_id": window_id, "check": f"missing_{directory}", "left": str(raster_path), "right": "exists"}
                    )

        totals["target_count_consistent"] = (
            totals["manifest_count_ge3m2"]
            == totals["coco_owned_ge3m2"]
            == totals["reference_owned_ge3m2"]
        )
        return {
            "status": "PASS" if not failures and totals["target_count_consistent"] else "FAIL",
            "manifest": str(path),
            "dataset_freeze_id": self.expected_freeze_id,
            "split_sha256": self.expected_split_sha256,
            "scope": PRIMARY_SCOPE,
            "totals": totals,
            "failures": failures,
        }


class BenchmarkDataset(Dataset):
    """One manifest, one target contract, with core evaluation and halo context."""

    def __init__(
        self,
        index: BenchmarkIndex,
        manifest_path: str | Path,
        window_ids: Iterable[str] | None = None,
        bands: tuple[int, ...] = (0, 1, 2, 3),
        add_valid_channel: bool = True,
        normalization_mean: tuple[float, ...] | None = None,
        normalization_std: tuple[float, ...] | None = None,
        augment: bool = False,
        augmentation_rot90_choices: tuple[int, ...] = (0, 1, 2, 3),
        horizontal_flip_probability: float = 0.5,
        vertical_flip_probability: float = 0.5,
        target_mode: str = "instances",
    ) -> None:
        self.index = index
        self.manifest_path = Path(manifest_path).resolve()
        rows = index.read_manifest(self.manifest_path)
        if window_ids is not None:
            selected = set(window_ids)
            rows = [row for row in rows if row["window_id"] in selected]
            missing = selected - {row["window_id"] for row in rows}
            if missing:
                raise ManifestContractError(f"Requested windows are not in manifest: {sorted(missing)}")
        self.rows = rows
        self.bands = tuple(int(band) for band in bands)
        self.add_valid_channel = bool(add_valid_channel)
        self.normalization_mean = tuple(normalization_mean) if normalization_mean is not None else None
        self.normalization_std = tuple(normalization_std) if normalization_std is not None else None
        if (self.normalization_mean is None) != (self.normalization_std is None):
            raise ManifestContractError("Both normalization_mean and normalization_std must be provided together")
        self.augment = bool(augment)
        self.augmentation_rot90_choices = tuple(int(value) % 4 for value in augmentation_rot90_choices)
        if not self.augmentation_rot90_choices:
            raise ManifestContractError("augmentation_rot90_choices cannot be empty")
        self.horizontal_flip_probability = float(horizontal_flip_probability)
        self.vertical_flip_probability = float(vertical_flip_probability)
        if not 0.0 <= self.horizontal_flip_probability <= 1.0:
            raise ManifestContractError("horizontal_flip_probability must be in [0, 1]")
        if not 0.0 <= self.vertical_flip_probability <= 1.0:
            raise ManifestContractError("vertical_flip_probability must be in [0, 1]")
        self.target_mode = str(target_mode)
        if self.target_mode not in {"points", "semantic", "instances"}:
            raise ManifestContractError(f"Unsupported target_mode: {self.target_mode}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, dict[str, Any]]:
        row = self.rows[item]
        window_id = row["window_id"]
        with rasterio.open(self.index.data_root / "images" / f"{window_id}.tif") as src:
            image_all = src.read().astype(np.float32)
            transform = tuple(src.transform)[:6]
            crs = str(src.crs)
        with rasterio.open(self.index.data_root / "valid_masks" / f"{window_id}.tif") as src:
            valid = src.read(1).astype(bool)
        with rasterio.open(self.index.data_root / "core_masks" / f"{window_id}.tif") as src:
            core = src.read(1).astype(bool)
        if max(self.bands) >= image_all.shape[0]:
            raise ManifestContractError(f"Band selection {self.bands} exceeds {image_all.shape[0]} bands for {window_id}")

        selected_image = image_all[list(self.bands)]
        if self.normalization_mean is None:
            image = _normalise_image(selected_image, valid)
            normalization_mode = "per_window_percentile_1_99"
        else:
            image = _normalise_image_with_stats(
                selected_image,
                valid,
                self.normalization_mean,
                self.normalization_std,
            )
            normalization_mode = "train_manifest_mean_std"
        if self.add_valid_channel:
            image = np.concatenate([image, valid[None].astype(np.float32)], axis=0)
        height, width = valid.shape
        visible_annotations = self.index.primary_annotations(window_id, owned_only=False)
        owned_annotations = [annotation for annotation in visible_annotations if _as_bool(annotation["is_owned"])]
        if len(owned_annotations) != int(row["count_ge3m2"]):
            raise ManifestContractError(
                f"{window_id}: manifest count={row['count_ge3m2']} but owned primary annotations={len(owned_annotations)}"
            )

        if self.target_mode == "points":
            visible_masks_np = np.zeros((0, height, width), dtype=bool)
            owned_masks_np = np.zeros((0, height, width), dtype=bool)
            semantic = np.zeros((height, width), dtype=bool)
        elif self.target_mode == "semantic":
            decoded_masks = [
                _annotation_mask(annotation, height, width)
                for annotation in visible_annotations
            ]
            semantic = (
                np.logical_or.reduce(decoded_masks)
                if decoded_masks
                else np.zeros((height, width), dtype=bool)
            )
            visible_masks_np = np.zeros((0, height, width), dtype=bool)
            owned_masks_np = np.zeros((0, height, width), dtype=bool)
        else:
            visible_masks_np = np.stack(
                [_annotation_mask(annotation, height, width) for annotation in visible_annotations], axis=0
            ) if visible_annotations else np.zeros((0, height, width), dtype=bool)
            owned_mask_indices = [
                idx for idx, annotation in enumerate(visible_annotations) if _as_bool(annotation["is_owned"])
            ]
            owned_masks_np = (
                visible_masks_np[owned_mask_indices]
                if owned_mask_indices
                else np.zeros((0, height, width), dtype=bool)
            )
            semantic = (
                visible_masks_np.any(axis=0)
                if len(visible_masks_np)
                else np.zeros((height, width), dtype=bool)
            )

        owned_points = np.asarray(
            [[float(annotation["reference_row"]), float(annotation["reference_col"])] for annotation in owned_annotations],
            dtype=np.float32,
        ).reshape(-1, 2)
        visible_points = np.asarray(
            [[float(annotation["reference_row"]), float(annotation["reference_col"])] for annotation in visible_annotations],
            dtype=np.float32,
        ).reshape(-1, 2)
        point_map = np.zeros((height, width), dtype=np.float32)
        if len(owned_points):
            point_rows = np.clip(np.rint(owned_points[:, 0]).astype(np.int64), 0, height - 1)
            point_cols = np.clip(np.rint(owned_points[:, 1]).astype(np.int64), 0, width - 1)
            np.add.at(point_map, (point_rows, point_cols), 1.0)

        loss_mask = valid & core
        if self.augment:
            rotations = int(np.random.choice(self.augmentation_rot90_choices))
            flip_horizontal = bool(np.random.random() < self.horizontal_flip_probability)
            flip_vertical = bool(np.random.random() < self.vertical_flip_probability)
            image = _transform_raster(image, rotations, flip_horizontal, flip_vertical)
            valid = _transform_raster(valid, rotations, flip_horizontal, flip_vertical)
            core = _transform_raster(core, rotations, flip_horizontal, flip_vertical)
            loss_mask = _transform_raster(loss_mask, rotations, flip_horizontal, flip_vertical)
            point_map = _transform_raster(point_map, rotations, flip_horizontal, flip_vertical)
            semantic = _transform_raster(semantic, rotations, flip_horizontal, flip_vertical)
            visible_masks_np = _transform_raster(visible_masks_np, rotations, flip_horizontal, flip_vertical)
            owned_masks_np = _transform_raster(owned_masks_np, rotations, flip_horizontal, flip_vertical)
            owned_points = _transform_points(
                owned_points, height, rotations, flip_horizontal, flip_vertical
            )
            visible_points = _transform_points(
                visible_points, height, rotations, flip_horizontal, flip_vertical
            )

        target = {
            "window_id": window_id,
            "scene_id": row["scene_id"],
            "source_tile_id": row["source_tile_id"],
            "crs": crs,
            "transform": transform,
            "gsd_m": 0.5,
            "normalization_mode": normalization_mode,
            "target_mode": self.target_mode,
            "core_bbox_xyxy": (64, 64, 320, 320),
            "eval_count": torch.tensor(float(len(owned_annotations)), dtype=torch.float32),
            "owned_points_yx": torch.from_numpy(owned_points),
            "visible_points_yx": torch.from_numpy(visible_points),
            "point_map": torch.from_numpy(point_map[None]),
            "semantic_visible_ge3m2": torch.from_numpy(semantic[None].astype(np.float32)),
            "valid_mask": torch.from_numpy(valid[None].astype(np.float32)),
            "core_mask": torch.from_numpy(core[None].astype(np.float32)),
            "loss_mask": torch.from_numpy(loss_mask[None].astype(np.float32)),
            "visible_masks": torch.from_numpy(visible_masks_np.astype(np.uint8)),
            "visible_boxes": torch.tensor([_mask_to_box(mask) for mask in visible_masks_np], dtype=torch.float32).reshape(-1, 4),
            "owned_masks": torch.from_numpy(owned_masks_np.astype(np.uint8)),
            "owned_boxes": torch.tensor([_mask_to_box(mask) for mask in owned_masks_np], dtype=torch.float32).reshape(-1, 4),
            "canonical_crown_ids": [annotation["canonical_crown_id"] for annotation in owned_annotations],
        }
        if int(round(float(target["point_map"].sum()))) != len(owned_annotations):
            raise ManifestContractError(f"{window_id}: point map does not conserve owned target count")
        return torch.from_numpy(image.astype(np.float32)), target


def collate_common(batch: list[tuple[torch.Tensor, dict[str, Any]]]) -> tuple[torch.Tensor, dict[str, Any]]:
    images = torch.stack([item[0] for item in batch], dim=0)
    targets = [item[1] for item in batch]
    stacked_keys = (
        "eval_count",
        "point_map",
        "semantic_visible_ge3m2",
        "valid_mask",
        "core_mask",
        "loss_mask",
    )
    collated: dict[str, Any] = {key: torch.stack([target[key] for target in targets], dim=0) for key in stacked_keys}
    for key in (
        "window_id",
        "scene_id",
        "source_tile_id",
        "crs",
        "transform",
        "gsd_m",
        "normalization_mode",
        "target_mode",
        "core_bbox_xyxy",
        "owned_points_yx",
        "visible_points_yx",
        "visible_masks",
        "visible_boxes",
        "owned_masks",
        "owned_boxes",
        "canonical_crown_ids",
    ):
        collated[key] = [target[key] for target in targets]
    return images, collated
