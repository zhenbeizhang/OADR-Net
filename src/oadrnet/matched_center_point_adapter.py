from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .density import _output_mask, _prediction_rows
from .matched_center_point import MatchedCenterPointNet
from .matched_center_point_decoder import decode_matched_center_points
from .matched_center_point_losses import compute_matched_center_point_losses
from .batch import move_oadr_batch
from .point_adapter import load_model_config


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class MatchedCenterPointAdapter:
    """Train/evaluate the visual-only center-point control without altering count."""

    name = "architecture_matched_center_point"
    family = "architecture-matched center-point control"
    localization_capable = True

    def __init__(
        self,
        device: torch.device,
        density_checkpoint_path: str | Path,
        expected_density_sha256: str,
        learning_rate: float | None = None,
        weight_decay: float | None = None,
        gradient_clip_norm: float | None = None,
        fixed_threshold: float = 0.5,
        fixed_nms_radius_m: float = 2.5,
    ) -> None:
        self.config, self.base_lock = load_model_config()
        self.device = device
        self.fixed_threshold = float(fixed_threshold)
        self.fixed_nms_radius_m = float(fixed_nms_radius_m)
        self.density_checkpoint_path = Path(
            density_checkpoint_path
        ).resolve()
        self.density_checkpoint_sha256 = _sha256(
            self.density_checkpoint_path
        )
        if self.density_checkpoint_sha256 != expected_density_sha256:
            raise RuntimeError("Density checkpoint hash mismatch")

        self.model = MatchedCenterPointNet(
            in_channels=len(self.config["input"]["bands_zero_based"])
            + int(bool(self.config["input"]["add_valid_channel"])),
            point_width=int(self.config["point_path"]["width"]),
        ).to(device)
        checkpoint = torch.load(
            self.density_checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        if checkpoint.get("metadata", {}).get("name") != "density_regression":
            raise RuntimeError("Matched control requires a density checkpoint")
        self.count_mapping_report = self.model.load_density_state(
            checkpoint["model"]
        )
        del checkpoint

        self.initial_count_state_sha256 = self.model.count_state_sha256()
        self.point_parameters = self.model.point_parameters()
        optimization = self.config["optimization"]
        self.optimizer = torch.optim.AdamW(
            self.point_parameters,
            betas=tuple(optimization["betas"]),
            eps=optimization["eps"],
            lr=float(
                optimization["point_learning_rate"]
                if learning_rate is None
                else learning_rate
            ),
            weight_decay=float(
                optimization["weight_decay"]
                if weight_decay is None
                else weight_decay
            ),
        )
        self.gradient_clip_norm = float(
            optimization["gradient_clip_norm"]
            if gradient_clip_norm is None
            else gradient_clip_norm
        )
        self.optimizer_steps = 0

    def train_step(
        self,
        batch: tuple[torch.Tensor, dict[str, Any]],
    ) -> dict[str, Any]:
        self.model.train()
        images, targets = move_oadr_batch(batch, self.device)
        density_mask = _output_mask(targets, self.model.density_output_size)
        outputs = self.model(images, density_mask=density_mask, compute_point=True)
        losses = compute_matched_center_point_losses(outputs, targets, self.config["objectives"]["matched_center_point"])
        objective = losses["point"]
        if not torch.isfinite(objective):
            raise FloatingPointError("Matched center-point control produced non-finite loss")
        self.optimizer.zero_grad(set_to_none=True)
        objective.backward()
        count_gradient_tensors = sum(
            int(parameter.grad is not None) for parameter in self.model.count_parameters()
        )
        if count_gradient_tensors:
            raise RuntimeError("Frozen count path received gradients")
        grad_norm = float(
            nn.utils.clip_grad_norm_(self.point_parameters, self.gradient_clip_norm)
        )
        if not math.isfinite(grad_norm):
            raise FloatingPointError("Matched control produced non-finite gradients")
        self.optimizer.step()
        self.optimizer_steps += 1
        raw_counts = outputs["density"].sum(dim=(1, 2, 3)) / self.model.density_scale
        return {
            "loss": float(objective.detach()),
            "point_loss": float(objective.detach()),
            "center_loss": float(losses["center"].detach()),
            "offset_loss": float(losses["offset"].detach()),
            "gradient_norm": grad_norm,
            "optimizer_steps": self.optimizer_steps,
            "raw_count_mean": float(raw_counts.detach().mean()),
            "count_gradient_tensors": count_gradient_tensors,
        }

    @torch.no_grad()
    def predict(
        self,
        batch: tuple[torch.Tensor, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        self.model.eval()
        images, targets = move_oadr_batch(batch, self.device)
        density_mask = _output_mask(targets, self.model.density_output_size)
        outputs = self.model(images, density_mask=density_mask, compute_point=True)
        counts = (
            outputs["density"].sum(dim=(1, 2, 3)) / self.model.density_scale
        ).detach().cpu().tolist()
        points = decode_matched_center_points(
            outputs,
            targets,
            threshold=self.fixed_threshold,
            nms_radius_m=self.fixed_nms_radius_m,
        )
        return _prediction_rows(
            targets,
            counts,
            points,
            self.name,
            "shared_density_integral_standard_center_decoder",
        )

    def current_count_state_sha256(self) -> str:
        return self.model.count_state_sha256()

    def assert_count_state_unchanged(self) -> None:
        if self.current_count_state_sha256() != self.initial_count_state_sha256:
            raise RuntimeError("Frozen count path changed during point training")

    def metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "control_id": self.model.control_id,
            "density_checkpoint_sha256": self.density_checkpoint_sha256,
            "count_mapping_report": self.count_mapping_report,
            "initial_count_state_sha256": self.initial_count_state_sha256,
            "trainable_point_parameters": sum(
                parameter.numel() for parameter in self.point_parameters
            ),
            "frozen_count_parameters": sum(
                parameter.numel() for parameter in self.model.count_parameters()
            ),
            "fixed_threshold": self.fixed_threshold,
            "fixed_nms_radius_m": self.fixed_nms_radius_m,
            "density_context": False,
            "observability_head": False,
            "adaptive_decoder": False,
            "top_k": False,
            "learned_count": False,
            "localization_capable": True,
        }
