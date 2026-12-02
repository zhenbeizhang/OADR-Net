"""Offline tests on synthetic inputs."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from oadrnet.workflow import checked_artifact, checkpoint, load, predict, restore, save, write_json
from oadrnet.density import DensityAdapter
from oadrnet.matched_center_point_adapter import MatchedCenterPointAdapter
from oadrnet.metrics import ground_truth_rows_from_batch, _match_points
from oadrnet.ownership import filter_prediction_to_owner_core
from oadrnet.point_adapter import OADRNetAdapter
from oadrnet.protocol import load_model_config, sha256


def fixture():
    torch.manual_seed(1)
    x = torch.randn(1, 5, 384, 384)
    valid = torch.ones(1, 1, 384, 384, dtype=torch.bool)
    core = torch.zeros_like(valid)
    core[...,64:320,64:320] = True
    areas = [torch.tensor([11.0, 14.0])]
    positions = [torch.tensor([[112.0, 126.5], [195.7, 223.0]])]
    y = dict(window_id=["synthetic"], scene_id=["synthetic_scene"], crs=["EPSG:32637"], gsd_m=[.5],
             transform=[(.5,0,500000.,0,-.5,3000000.)],
             eval_count=torch.tensor([2.]), point_map=torch.zeros_like(valid, dtype=torch.float32),
             semantic_visible_ge3m2=torch.zeros_like(valid), valid_mask=valid, core_mask=core, loss_mask=core,
             owned_points_yx=positions, visible_points_yx=positions, owned_area_m2=areas, visible_area_m2=areas)
    return x,y


class TestPipeline(unittest.TestCase):
    def test_models(self):
        torch.set_num_threads(2)
        data = fixture()
        truth = ground_truth_rows_from_batch(data[1])
        _, lock = load_model_config()
        with tempfile.TemporaryDirectory() as folder:
            here = Path(folder)
            checkpoint_path = here / "model.pt"
            density = DensityAdapter(5, torch.device("cpu"), pretrained=False)
            density.train_step(data)
            reference, _ = predict(density, [data], truth)
            save(checkpoint_path, checkpoint(density, "density", 1))
            digest = sha256(checkpoint_path)
            write_json(here / "complete.json", {"protocol": lock["config_sha256"], "checkpoint_sha256": digest})
            checked_artifact(here, lock["config_sha256"])
            del density
            for name, klass in (("oadrnet",OADRNetAdapter),("matched-center-point",MatchedCenterPointAdapter)):
                adapter = klass(device=torch.device("cpu"), density_checkpoint_path=checkpoint_path,
                                expected_density_sha256=digest)
                loss = adapter.train_step(data)
                self.assertTrue(np.isfinite(loss["loss"]))
                adapter.assert_count_state_unchanged()
                saved = here / "point.pt"
                save(saved, checkpoint(adapter, name, 1))
                restore(adapter, name, load(saved))
                rows, metrics = predict(adapter, [data], truth)
                self.assertAlmostEqual(reference[0]["raw_count"], rows[0]["raw_count"], places=4)
                self.assertIn("f1_at_2.5m", metrics["localization"])
                del adapter

    def test_protocol_and_ownership(self):
        cfg, _ = load_model_config()
        self.assertEqual(len(cfg["benchmark"]["manifest_sha256"]), 40)
        self.assertEqual(_match_points(np.array([[0., 0.]]), np.array([[2.5, 0.]]), 2.5), (1, 0, 0))
        row = {"points_yx_input":[[64, 64], [319.99, 319.99], [320, 319], [64, 63.99]],
               "points_xy_m":[[1,2],[3,4],[5,6],[7,8]], "raw_count":3.2}
        result = filter_prediction_to_owner_core(row)
        self.assertEqual(result["points_xy_m"], [[1,2],[3,4]])
        self.assertEqual(result["raw_count"], row["raw_count"])


if __name__ == "__main__":
    unittest.main()
