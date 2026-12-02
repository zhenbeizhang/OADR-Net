from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .density import _output_mask, _prediction_rows
from .batch import move_oadr_batch
from .point_losses import compute_point_losses
from .model import OADRNet
from .decoder import decode_points


from .protocol import load_model_config, sha256 as _sha256


class OADRNetAdapter:
    family = "OADR-Net"
    localization_capable = True

    def __init__(
        self,
        device: torch.device,
        density_checkpoint_path: str | Path,
        expected_density_sha256: str,
    ) -> None:
        self.config, self.lock = load_model_config()
        self.name = "fpn"
        self.device = device
        self.density_checkpoint_path = Path(density_checkpoint_path).resolve()
        self.density_checkpoint_sha256 = _sha256(self.density_checkpoint_path)
        if self.density_checkpoint_sha256 != expected_density_sha256:
            raise RuntimeError("Density checkpoint hash mismatch")
        self.model = OADRNet(
            in_channels=len(self.config["input"]["bands_zero_based"])
            + int(bool(self.config["input"]["add_valid_channel"])),
            point_width=int(self.config["point_path"]["width"]),
        ).to(device)
        checkpoint = torch.load(
            self.density_checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        metadata = checkpoint.get("metadata", {})
        if metadata.get("name") != "density_regression":
            raise RuntimeError("A density-regression checkpoint is required")
        self.count_mapping_report = self.model.load_density_state(checkpoint["model"])
        del checkpoint
        self.initial_count_state_sha256 = self.model.count_state_sha256()
        self.point_parameters = self.model.point_parameters()
        self.optimizer = torch.optim.AdamW(
            self.point_parameters,
            lr=float(self.config["optimization"]["point_learning_rate"]),
            weight_decay=float(self.config["optimization"]["weight_decay"]),
            betas=tuple(self.config["optimization"]["betas"]),
            eps=self.config["optimization"]["eps"],
        )
        self.gradient_clip_norm = float(self.config["optimization"]["gradient_clip_norm"])
        self.optimizer_steps = 0

    def train_step(self, batch: tuple[torch.Tensor, dict[str, Any]]) -> dict[str, Any]:
        self.model.train()
        images, targets = move_oadr_batch(batch, self.device)
        density_mask = _output_mask(targets, self.model.density_output_size)
        outputs = self.model(images, density_mask=density_mask, compute_point=True)
        losses = compute_point_losses(outputs, targets, self.config["objectives"]["localization"], self.model.density_scale)
        objective = losses["point"]
        if not torch.isfinite(objective):
            raise FloatingPointError(f"{self.name} produced non-finite point loss")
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
            raise FloatingPointError("OADR-Net produced a non-finite point gradient norm")
        self.optimizer.step()
        self.optimizer_steps += 1
        raw_counts = outputs["density"].sum(dim=(1, 2, 3)) / self.model.density_scale
        result: dict[str, Any] = {
            "loss": float(objective.detach()),
            "method": self.name,
            "gradient_norm": grad_norm,
            "optimizer_steps": self.optimizer_steps,
            "raw_count_mean": float(raw_counts.detach().mean()),
            "count_gradient_tensors": count_gradient_tensors,
        }
        for key, value in losses.items():
            if torch.is_tensor(value) and value.numel() == 1:
                result[f"{key}_loss" if key not in {"point"} else "point_loss"] = float(
                    value.detach()
                )
        return result

    @torch.no_grad()
    def predict(
        self,
        batch: tuple[torch.Tensor, dict[str, Any]],
        method_name: str | None = None,
    ) -> list[dict[str, Any]]:
        self.model.eval()
        images, targets = move_oadr_batch(batch, self.device)
        density_mask = _output_mask(targets, self.model.density_output_size)
        outputs = self.model(images, density_mask=density_mask, compute_point=True)
        counts = (outputs["density"].sum(dim=(1, 2, 3)) / self.model.density_scale).detach().cpu().tolist()
        points = decode_points(
            outputs,
            targets,
            self.config["decoder"],
        )
        return _prediction_rows(
            targets,
            counts,
            points,
            method_name or self.name,
            "shared_density_integral_independent_point_decoder",
        )

    def current_count_state_sha256(self) -> str:
        return self.model.count_state_sha256()

    def assert_count_state_unchanged(self) -> None:
        current = self.current_count_state_sha256()
        if current != self.initial_count_state_sha256:
            raise RuntimeError("Frozen count path state changed during point training")

    def metadata(self) -> dict[str, Any]:
        trainable = sum(parameter.numel() for parameter in self.point_parameters)
        frozen = sum(parameter.numel() for parameter in self.model.count_parameters())
        return {
            "name": self.name,
            "family": self.family,
            "model_id": self.config["model_id"],
            "config_sha256": self.lock["config_sha256"],
            "density_checkpoint_sha256": self.density_checkpoint_sha256,
            "count_mapping_report": self.count_mapping_report,
            "initial_count_state_sha256": self.initial_count_state_sha256,
            "trainable_point_parameters": trainable,
            "frozen_count_parameters": frozen,
            "localization_capable": True,
        }
