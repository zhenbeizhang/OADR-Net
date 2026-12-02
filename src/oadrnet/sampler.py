from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from typing import Any

import torch
from torch.utils.data import Sampler

from .targets import OADRManifestDataset, collate_oadr


def density_bin_id(target_count: int, definitions: list[dict[str, Any]]) -> str:
    for definition in definitions:
        minimum = int(definition["minimum_inclusive"])
        maximum = definition["maximum_inclusive"]
        if target_count >= minimum and (maximum is None or target_count <= int(maximum)):
            return str(definition["id"])
    raise RuntimeError(f"Target count {target_count} is outside the configured density bins")


class SceneDensityBalancedSampler(Sampler[int]):
    """Uniform scene, then uniform available density bin, then uniform window."""

    def __init__(
        self,
        dataset: OADRManifestDataset,
        density_bin_definitions: list[dict[str, Any]],
        seed: int,
    ) -> None:
        self.dataset = dataset
        self.seed = int(seed)
        self.epoch = 0
        grouped: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        for index, row in enumerate(dataset.rows):
            bin_id = density_bin_id(int(row["count_ge3m2"]), density_bin_definitions)
            grouped[str(row["scene_id"])][bin_id].append(index)
        self.scenes = sorted(grouped)
        if not self.scenes:
            raise RuntimeError("Cannot build a balanced sampler for an empty dataset")
        self.indices_by_scene_bin = {
            scene: {bin_id: tuple(indices) for bin_id, indices in sorted(bins.items())}
            for scene, bins in sorted(grouped.items())
        }
        self.bins_by_scene = {
            scene: tuple(sorted(bins)) for scene, bins in self.indices_by_scene_bin.items()
        }

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.dataset)

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch * 1_000_003)
        for _ in range(len(self)):
            scene_index = int(torch.randint(len(self.scenes), (1,), generator=generator).item())
            scene = self.scenes[scene_index]
            bins = self.bins_by_scene[scene]
            bin_index = int(torch.randint(len(bins), (1,), generator=generator).item())
            candidates = self.indices_by_scene_bin[scene][bins[bin_index]]
            candidate_index = int(torch.randint(len(candidates), (1,), generator=generator).item())
            yield int(candidates[candidate_index])


__all__ = [
    "OADRManifestDataset",
    "SceneDensityBalancedSampler",
    "collate_oadr",
    "density_bin_id",
]
