"""Evaluate an already selected checkpoint on its designated partition."""
import torch

from .metrics import evaluate_predictions, write_jsonl
from .protocol import sha256
from .training_helpers import _collect_ground_truth
from .workflow import (checked_artifact, init_index, job_dir, load, make_adapter, make_loader,
    manifests, predict, restore, verify_manifests, write_json)


def evaluation(args, cfg, fingerprint):
    inner = args.inner is not None
    base = job_dir(args.run_dir, args.method, args.outer, args.inner, args.seed)
    meta = checked_artifact(base, fingerprint)
    if not inner:
        for outer in cfg["benchmark"]["outer_folds"]:
            for seed in cfg["benchmark"]["seeds"]:
                checked_artifact(job_dir(args.run_dir, args.method, outer, seed=seed), fingerprint)
    index = init_index(args, cfg)
    train, target = manifests(args)
    verify_manifests(args, cfg, train, target)
    if sha256(train) != meta["train_manifest_sha256"]:
        raise ValueError("Training manifest does not match the evaluated checkpoint")
    if inner and sha256(target) != meta["validation_manifest_sha256"]:
        raise ValueError("Validation manifest does not match the evaluated checkpoint")
    loader = make_loader(index, target, cfg, meta["band_statistics"], args.method)
    adapter = make_adapter(args, cfg, fingerprint, torch.device(args.device), density_override=True)
    restore(adapter, args.method, load(base / "model.pt"))
    truth = _collect_ground_truth(loader)
    rows, metrics = predict(adapter, loader, truth)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    write_jsonl(out / "predictions.jsonl", rows)
    write_jsonl(out / "reference.jsonl", truth)
    keys = {r["window_id"]: r["acquisition_group_id"] for r in loader.dataset.rows}
    groups = {}
    for g in sorted(set(keys.values())):
        select = lambda seq: [r for r in seq if keys[r["window_id"]] == g]
        groups[g] = evaluate_predictions(select(rows), select(truth))
    write_json(out / "metrics.json", {"overall": metrics, "per_acquisition_group": groups})

