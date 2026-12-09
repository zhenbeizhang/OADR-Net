"""Test command routing without training, data, checkpoints or devices."""
from contextlib import redirect_stderr
import io
from pathlib import Path
import unittest
from unittest.mock import patch

from oadrnet import cli
from oadrnet.workflow import job_dir


class TestMethodAlias(unittest.TestCase):
    def test_documented_alias_and_legacy_name_share_run_layout(self):
        common = ["--data-root", "unused", "--split-root", "unused",
                  "--run-dir", "runs", "--outer", "1"]
        variants = [
            ("train", ["--inner", "1"], "training", "inner_01"),
            ("train", ["--seed", "20260721"], "training", "seed_20260721"),
            ("validate", ["--inner", "1", "--output", "unused"], "evaluation", "inner_01"),
            ("test", ["--seed", "20260721", "--output", "unused"], "evaluation", "seed_20260721"),
        ]
        for command, flags, endpoint, suffix in variants:
            for spelling in ("oadrnet", "fpn"):
                with self.subTest(command=command, spelling=spelling, suffix=suffix):
                    with patch.object(cli, endpoint) as handler:
                        cli.main([command, "--method", spelling, *common, *flags])
                        handler.assert_called_once()
                        args = handler.call_args.args[0]
                        self.assertEqual(args.method, "fpn")
                        self.assertEqual(job_dir(args.run_dir, args.method, args.outer,
                                                 args.inner, args.seed),
                                         Path("runs", "fpn", "outer_01", suffix))

    def test_unknown_method_still_fails(self):
        with patch.object(cli, "training") as training, redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as exit_error:
                cli.main(["train", "--method", "unknown"])
            self.assertEqual(exit_error.exception.code, 2)
            training.assert_not_called()


if __name__ == "__main__":
    unittest.main()
