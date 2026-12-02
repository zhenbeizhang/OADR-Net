from __future__ import annotations

from typing import Any

import torch

from .dataset import BenchmarkDataset, ManifestContractError, collate_common


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


class OADRManifestDataset(BenchmarkDataset):
    """Points-only benchmark view with physical crown areas for observability."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["target_mode"] = "points"
        super().__init__(*args, **kwargs)
        self._area_by_window_crown = {
            window_id: {row["crown_id"]: float(row["area_m2"]) for row in rows}
            for window_id, rows in self.index.references.items()
        }

    def __getitem__(self, item: int) -> tuple[torch.Tensor, dict[str, Any]]:
        image, target = super().__getitem__(item)
        window_id = target["window_id"]
        visible_annotations = self.index.primary_annotations(window_id, owned_only=False)
        owned_annotations = [ann for ann in visible_annotations if _as_bool(ann["is_owned"])]
        area_lookup = self._area_by_window_crown.get(window_id, {})

        def areas_for(annotations: list[dict[str, Any]]) -> torch.Tensor:
            values = []
            for annotation in annotations:
                crown_id = annotation["canonical_crown_id"]
                if crown_id not in area_lookup:
                    raise ManifestContractError(
                        f"{window_id}: missing area_m2 for crown {crown_id}"
                    )
                values.append(area_lookup[crown_id])
            return torch.tensor(values, dtype=torch.float32)

        target["owned_area_m2"] = areas_for(owned_annotations)
        target["visible_area_m2"] = areas_for(visible_annotations)
        if len(target["owned_area_m2"]) != len(target["owned_points_yx"]):
            raise ManifestContractError(f"{window_id}: owned area/point alignment failed")
        if len(target["visible_area_m2"]) != len(target["visible_points_yx"]):
            raise ManifestContractError(f"{window_id}: visible area/point alignment failed")
        return image, target


def collate_oadr(
    batch: list[tuple[torch.Tensor, dict[str, Any]]],
) -> tuple[torch.Tensor, dict[str, Any]]:
    images, targets = collate_common(batch)
    source_targets = [item[1] for item in batch]
    targets["owned_area_m2"] = [target["owned_area_m2"] for target in source_targets]
    targets["visible_area_m2"] = [target["visible_area_m2"] for target in source_targets]
    return images, targets
