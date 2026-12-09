"""Command-line interface for the acquisition-group benchmark."""
import argparse
import json
from pathlib import Path

from .evaluation import evaluation
from .protocol import load_model_config
from .training import training
from .workflow import METHODS


def _method_name(value):
    """Accept the documented alias without changing existing run directories."""
    return "fpn" if value == "oadrnet" else value


def main(argv=None):
    cfg, lock = load_model_config()
    b = cfg["benchmark"]
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("protocol", help="Display the frozen reproducibility settings")
    for cmd in ("train", "validate", "test"):
        p = sub.add_parser(cmd)
        p.add_argument("--method", required=True, choices=METHODS, type=_method_name,
                       help="Use 'oadrnet' (alias for 'fpn') for OADR-Net.")
        p.add_argument("--data-root", type=Path, required=True)
        p.add_argument("--split-root", type=Path, required=True)
        p.add_argument("--run-dir", type=Path, required=True)
        p.add_argument("--outer", type=int, required=True, choices=b["outer_folds"])
        if cmd in {"train", "validate"}:
            p.add_argument("--inner", type=int, choices=b["inner_folds"], required=cmd == "validate")
        if cmd in {"train", "test"}:
            p.add_argument("--seed", type=int, choices=b["seeds"], required=cmd == "test")
        if cmd != "train":
            p.add_argument("--output", type=Path, required=True)
        p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        p.set_defaults(inner=None, seed=None)
    args = parser.parse_args(argv)
    if args.command == "protocol":
        del cfg["benchmark"]["manifest_sha256"]
        print(json.dumps(cfg, indent=2))
        return
    if (args.inner is None) == (args.seed is None):
        parser.error("Select exactly one of --inner for validation or --seed for outer fitting/testing.")
    if args.command == "train":
        training(args, cfg, lock["config_sha256"])
    else:
        evaluation(args, cfg, lock["config_sha256"])


if __name__ == "__main__":
    main()
