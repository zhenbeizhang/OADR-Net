"""Shared benchmark data, model, and checkpoint operations."""
from __future__ import annotations

import json
import math
import random
from statistics import median

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import BenchmarkIndex, collate_common
from .density import DensityAdapter
from .matched_center_point_adapter import MatchedCenterPointAdapter
from .metrics import evaluate_predictions, validate_prediction_rows
from .point_adapter import OADRNetAdapter
from .protocol import sha256
from .sampler import SceneDensityBalancedSampler
from .targets import OADRManifestDataset, collate_oadr
from .training_helpers import (
    _build_dataset, _compute_train_band_stats, _configure_optimizer, _scene_balanced_sampler,
)

METHODS = ("density", "fpn", "matched-center-point")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload):
    def json_value(v):
        if isinstance(v, float) and not math.isfinite(v):
            return None
        if isinstance(v, dict):
            return {k: json_value(x) for k, x in v.items()}
        if isinstance(v, list):
            return [json_value(x) for x in v]
        return v
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(json_value(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def job_dir(root, method, outer, inner=None, seed=None):
    base = root / method / f"outer_{outer:02d}"
    return base / (f"inner_{inner:02d}" if inner is not None else f"seed_{seed}")


def checked_artifact(path, fingerprint):
    meta = read_json(path / "complete.json")
    if meta["protocol"] != fingerprint or sha256(path / "model.pt") != meta["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint receipt does not match the protocol: {path}")
    return meta


def choose_epoch(args, cfg, protocol):
    results = [checked_artifact(job_dir(args.run_dir, args.method, args.outer, inner=i), protocol)
               for i in cfg["benchmark"]["inner_folds"]]
    return int(median(int(r["epoch"]) for r in results))


def init_index(args, cfg):
    b = cfg["benchmark"]
    return BenchmarkIndex(args.data_root, args.split_root, expected_freeze_id=b["dataset_freeze_id"],
                          expected_split_sha256=b["split_sha256"])


def manifests(args):
    outer = args.split_root / f"outer_{args.outer:02d}"
    if args.inner is not None:
        folder = outer / f"inner_{args.inner:02d}"
        return folder / "train_windows.csv", folder / "val_windows.csv"
    return outer / "outer_train_pool_windows.csv", outer / "outer_test_windows.csv"


def train_stats(index, manifest, cfg):
    values = _compute_train_band_stats(index, manifest, tuple(cfg["input"]["bands_zero_based"]))
    return {k: values[k] for k in ("mean", "std")}


def verify_manifests(args, cfg, *paths):
    expected = cfg["benchmark"]["manifest_sha256"]
    for path in paths:
        key = path.relative_to(args.split_root).as_posix()
        if sha256(path) != expected[key]:
            raise ValueError(f"Manifest does not match the acquisition-group protocol: {key}")


def make_loader(index, path, cfg, stats, method, training=False, seed=0):
    if method == "density":
        density = cfg["density_training"]
        params = density["methods"]["density_regression"]
        dataset = _build_dataset(index, path, density, params, stats, augment=training)
        sampler = _scene_balanced_sampler(dataset, seed) if training else None
        collate = collate_common
        batch_size = params["batch_size"]
    else:
        settings = cfg["input"]
        aug = cfg["optimization"]["augmentation_parameters"]
        dataset = OADRManifestDataset(index=index, manifest_path=path,
            bands=tuple(settings["bands_zero_based"]), add_valid_channel=settings["add_valid_channel"],
            normalization_mean=tuple(stats["mean"]), normalization_std=tuple(stats["std"]),
            augmentation_rot90_choices=tuple(aug["rot90_choices"]),
            horizontal_flip_probability=aug["horizontal_flip_probability"],
            vertical_flip_probability=aug["vertical_flip_probability"],
            augment=training)
        sampler = SceneDensityBalancedSampler(dataset, cfg["density_bins"], seed) if training else None
        collate = collate_oadr
        batch_size = cfg["optimization"]["batch_size"]
    workers = (cfg["density_training"] if method == "density" else cfg["optimization"])["num_workers"]
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, shuffle=False, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), collate_fn=collate)


def make_adapter(args, cfg, fingerprint, device, density_override=None):
    if args.method == "density":
        opt = cfg["density_training"]
        adapter = DensityAdapter(
            in_channels=5, device=device, learning_rate=opt["methods"]["density_regression"]["learning_rate"],
            pretrained=(density_override is None))
        if density_override is None and not adapter.metadata()["pretrained_loaded"]:
            raise RuntimeError("ImageNet initialization is required for density training; make the encoder weights available.")
        _configure_optimizer(adapter, opt)
        return adapter
    base = job_dir(args.run_dir, "density", args.outer, args.inner, args.seed)
    d = checked_artifact(base, fingerprint)
    kwargs = dict(device=device, density_checkpoint_path=base / "model.pt",
                  expected_density_sha256=d["checkpoint_sha256"])
    if args.method == "matched-center-point":
        return MatchedCenterPointAdapter(**kwargs, **cfg["matched_control"])
    return OADRNetAdapter(**kwargs)


def checkpoint(adapter, method, epoch):
    if method == "density":
        return dict(epoch=epoch, model=adapter.model.state_dict(), metadata=adapter.metadata())
    return dict(epoch=epoch, point_branch=adapter.model.point_branch.state_dict(),
                density_sha256=adapter.density_checkpoint_sha256)


def restore(adapter, method, state):
    if method == "density":
        adapter.model.load_state_dict(state["model"], strict=True)
    else:
        if state["density_sha256"] != adapter.density_checkpoint_sha256:
            raise RuntimeError("Point and density checkpoints do not belong to the same training job")
        adapter.model.point_branch.load_state_dict(state["point_branch"], strict=True)
        adapter.assert_count_state_unchanged()


@torch.inference_mode()
def predict(adapter, loader, truth):
    rows = [row for batch in loader for row in adapter.predict(batch)]
    result = validate_prediction_rows(rows, truth)
    if result["status"] != "PASS":
        raise ValueError(f"Prediction schema validation failed: {result['failures'][:3]}")
    return rows, evaluate_predictions(rows, truth)

