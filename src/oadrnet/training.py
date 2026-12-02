"""Training and internal checkpoint selection."""
import json
import math
import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR

from .metrics import write_jsonl
from .protocol import sha256
from .training_helpers import (_collect_ground_truth, _count_equivalence,
    _scene_macro_localization, _scene_macro_mae, _selection_improved)
from .workflow import (checked_artifact, checkpoint, choose_epoch, init_index, job_dir, load,
    make_adapter, make_loader, manifests, predict, restore, save, seed_all, train_stats,
    verify_manifests, write_json)


def training(args, cfg, fingerprint):
    inner = args.inner is not None
    is_density = args.method == "density"
    point = cfg["point_selection"]
    density = cfg["density_training"]
    policy = density["selection"] if is_density else point
    if args.device != "cuda":
        raise ValueError("The benchmark training protocol requires CUDA. See the offline test for CPU use.")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch environment is required.")
    root = job_dir(args.run_dir, args.method, args.outer, args.inner, args.seed)
    if (root / "complete.json").is_file():
        checked_artifact(root, fingerprint)
        print(f"Already complete: {root}")
        return
    root.mkdir(parents=True, exist_ok=True)
    index = init_index(args, cfg)
    train, val = manifests(args)
    verify_manifests(args, cfg, *([train,val] if inner else [train]))
    stats = train_stats(index, train, cfg)
    if inner:
        seed = (density["selection_seed"] + 10000 * args.outer if is_density else
                point["seed_base"] + 100 * args.outer + args.inner)
        selection_epochs = policy["max_epochs"] if is_density else policy["maximum_epochs"]
    else:
        selection_epochs = choose_epoch(args, cfg, fingerprint)
        seed = args.seed if is_density else args.seed + 1000 * args.outer
    seed_all(seed)
    tra = make_loader(index, train, cfg, stats, args.method, training=True,
                      seed=seed if inner or is_density else args.seed)
    val_loader = make_loader(index, val, cfg, stats, args.method) if inner else None
    if inner:
        column = "acquisition_group_id"
        if {x[column] for x in tra.dataset.rows} & {x[column] for x in val_loader.dataset.rows}:
            raise RuntimeError("Inner training and validation acquisitions overlap")
    adapter = make_adapter(args, cfg, fingerprint, torch.device(args.device))
    if not is_density:
        density_receipt = checked_artifact(job_dir(args.run_dir, "density", args.outer, args.inner, args.seed), fingerprint)
        if stats != density_receipt["band_statistics"]:
            raise RuntimeError("Frozen density and point stages have different band statistics")
    horizon = policy["scheduler_horizon_epochs"] if is_density else point["maximum_epochs"]
    lr_floor = policy["scheduler_min_lr_fraction"] if is_density else cfg["optimization"]["scheduler_minimum_learning_rate_fraction"]
    sched = CosineAnnealingLR(adapter.optimizer, T_max=horizon,
                              eta_min=adapter.optimizer.param_groups[0]["lr"] * lr_floor)
    truth = _collect_ground_truth(val_loader) if inner else None
    density_reference = None
    if inner and not is_density:
        reference = job_dir(args.run_dir, "density", args.outer, args.inner)
        file = reference / "validation.jsonl"
        if sha256(file) != density_receipt["validation_sha256"]:
            raise RuntimeError("Density validation predictions failed their checkpoint receipt")
        density_reference = {row["window_id"]: row for row in
                             (json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line)}

    recipe = dict(method=args.method, outer=args.outer, inner=args.inner, seed=args.seed,
                  train_manifest_sha256=sha256(train), protocol=fingerprint)
    if inner:
        recipe["validation_manifest_sha256"] = sha256(val)
    resume = root / "resume.pt"
    start, best, stale = 1, None, 0
    if resume.exists():
        state = load(resume)
        if state["recipe"] != recipe:
            raise ValueError("Resume inputs differ from the saved training job")
        restore(adapter, args.method, state["checkpoint"])
        adapter.optimizer.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        start, best, stale = state["checkpoint"]["epoch"] + 1, state["best"], state["stale"]
    interval = policy["validation_interval_epochs"]
    for epoch in range(start, selection_epochs + 1):
        if inner and stale >= policy["early_stopping_patience_evaluations"]:
            break
        seed_all(seed + epoch)
        if is_density:
            tra.sampler.generator.manual_seed(seed + epoch)
        else:
            tra.sampler.set_epoch(epoch)
        losses = []
        for batch in tra:
            loss = float(adapter.train_step(batch)["loss"])
            if not math.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            losses.append(loss)
        sched.step()
        if not is_density:
            adapter.assert_count_state_unchanged()
        if inner and epoch % interval == 0:
            rows, metrics = predict(adapter, val_loader, truth)
            if is_density:
                score = _scene_macro_mae(metrics)
                selection = dict(epoch=epoch, scene_macro_mae=score)
                improved = best is None or score < best["scene_macro_mae"] * (1.0 - policy["minimum_relative_improvement"])
            else:
                equivalence = _count_equivalence(rows, density_reference,
                                               cfg["density_path"]["maximum_validation_count_difference"])
                if equivalence["status"] != "PASS":
                    raise RuntimeError("Point training altered the density count outputs")
                micro = metrics["localization"]["f1_at_2.5m"]
                selection = dict(epoch=epoch, scene_macro_f1_at_2_5m=_scene_macro_localization(rows, truth)["f1"],
                                 feasible=(micro["precision"] >= policy["minimum_micro_precision"]
                                           and micro["recall"] >= policy["minimum_micro_recall"]))
                selection["scene_macro_f1_at_2.5m"] = selection.pop("scene_macro_f1_at_2_5m")
                selection["micro_f1_at_2.5m"] = micro["f1"]
                improved = _selection_improved(selection, best, policy["minimum_f1_improvement"])
            if epoch >= policy["minimum_eligible_epoch"]:
                if improved:
                    best, stale = selection, 0
                    save(root / "model.pt", checkpoint(adapter, args.method, epoch))
                    write_jsonl(root / "validation.jsonl", rows)
                else:
                    stale += 1
        if not inner and epoch == selection_epochs:
            best = dict(epoch=epoch)
            save(root / "model.pt", checkpoint(adapter, args.method, epoch))
        save(resume, dict(recipe=recipe, checkpoint=checkpoint(adapter, args.method, epoch),
                          optimizer=adapter.optimizer.state_dict(), scheduler=sched.state_dict(),
                          best=best, stale=stale))
        print(f"epoch={epoch}/{selection_epochs} loss={float(np.mean(losses)):.6g}", flush=True)
    if best is None:
        raise RuntimeError("No eligible checkpoint was selected")
    if set(index.accessed_manifests) != {str(x.resolve()) for x in ([train, val] if inner else [train])}:
        raise RuntimeError("A manifest outside the allowed training partition was opened")
    receipt = dict(**recipe, epoch=best["epoch"], checkpoint_sha256=sha256(root / "model.pt"),
                   band_statistics=stats, selection=best)
    if inner:
        receipt["validation_sha256"] = sha256(root / "validation.jsonl")
    write_json(root / "complete.json", receipt)
    resume.unlink(missing_ok=True)

