from __future__ import annotations


import hashlib


import math


from collections.abc import Mapping, Sequence


from typing import Any


import segmentation_models_pytorch as smp


import torch


import torch.nn as nn


import torch.nn.functional as F


from segmentation_models_pytorch.decoders.unet.decoder import UnetDecoder


from .fpn import PointFPN, local_density_mass
from .protocol import load_model_config


class OADRNet(nn.Module):
    density_output_size = 64
    point_output_size = 128
    input_size = 384

    def __init__(
        self,
        in_channels: int = 5,
        encoder_name: str = "resnet50",
        density_decoder_channels: Sequence[int] = (256, 128, 64, 32, 16),
        point_width: int = 128,
    ) -> None:
        super().__init__()
        self.encoder = smp.encoders.get_encoder(
            encoder_name,
            in_channels=in_channels,
            depth=5,
            weights=None,
        )
        self.density_decoder = UnetDecoder(
            encoder_channels=self.encoder.out_channels,
            decoder_channels=tuple(density_decoder_channels),
            n_blocks=5,
            use_norm="batchnorm",
            attention_type=None,
            add_center_block=False,
            interpolation_mode="nearest",
        )
        self.density_head = nn.Conv2d(int(density_decoder_channels[-1]), 1, 3, padding=1)
        self.point_branch: nn.Module = PointFPN(self.encoder.out_channels, width=point_width)
        self._density_loaded = False
        cfg, _ = load_model_config()
        self.density_scale = cfg["objectives"]["density"]["target_scale"]
        self.freeze_count_path()

    def count_parameters(self) -> list[nn.Parameter]:
        return (
            list(self.encoder.parameters())
            + list(self.density_decoder.parameters())
            + list(self.density_head.parameters())
        )

    def point_parameters(self) -> list[nn.Parameter]:
        return list(self.point_branch.parameters())

    def freeze_count_path(self) -> None:
        for parameter in self.count_parameters():
            parameter.requires_grad_(False)
        self.encoder.eval()
        self.density_decoder.eval()
        self.density_head.eval()

    def train(self, mode: bool = True) -> OADRNet:
        super().train(mode)
        self.freeze_count_path()
        return self

    @staticmethod
    def _mapped_density_key(source_key: str) -> str:
        mappings = (
            ("unet.encoder.", "encoder."),
            ("unet.decoder.", "density_decoder."),
            ("unet.segmentation_head.0.", "density_head."),
        )
        for source_prefix, target_prefix in mappings:
            if source_key.startswith(source_prefix):
                return target_prefix + source_key[len(source_prefix) :]
        raise KeyError(f"Unexpected density key: {source_key}")

    def load_density_state(
        self,
        state: Mapping[str, torch.Tensor],
    ) -> dict[str, Any]:
        target_state = self.state_dict()
        mapped: dict[str, torch.Tensor] = {}
        for source_key, value in state.items():
            target_key = self._mapped_density_key(source_key)
            if target_key in mapped:
                raise RuntimeError(f"Duplicate mapped density key: {target_key}")
            if target_key not in target_state:
                raise RuntimeError(f"Unknown mapped density key: {target_key}")
            if tuple(value.shape) != tuple(target_state[target_key].shape):
                raise RuntimeError(
                    f"Density shape mismatch for {source_key} -> {target_key}: "
                    f"{tuple(value.shape)} != {tuple(target_state[target_key].shape)}"
                )
            mapped[target_key] = value
        missing, unexpected = self.load_state_dict(mapped, strict=False)
        non_point_missing = [key for key in missing if not key.startswith("point_branch.")]
        if non_point_missing or unexpected:
            raise RuntimeError(
                f"Density mapping is incomplete: missing={non_point_missing[:5]}, "
                f"unexpected={unexpected[:5]}"
            )
        expected_density_keys = {
            key
            for key in target_state
            if key.startswith("encoder.")
            or key.startswith("density_decoder.")
            or key.startswith("density_head.")
        }
        if set(mapped) != expected_density_keys:
            raise RuntimeError(
                f"Density mapping covered {len(mapped)} of "
                f"{len(expected_density_keys)} count-path tensors"
            )
        self._density_loaded = True
        self.freeze_count_path()
        return {
            "source_tensors": len(state),
            "mapped_tensors": len(mapped),
            "point_tensors_left_initialized": len(missing),
            "status": "PASS",
        }

    def count_state_sha256(self) -> str:
        digest = hashlib.sha256()
        for key, value in sorted(self.state_dict().items()):
            if not (
                key.startswith("encoder.")
                or key.startswith("density_decoder.")
                or key.startswith("density_head.")
            ):
                continue
            tensor = value.detach().cpu().contiguous()
            digest.update(key.encode("utf-8"))
            digest.update(str(tensor.dtype).encode("ascii"))
            digest.update(str(tuple(tensor.shape)).encode("ascii"))
            digest.update(tensor.numpy().tobytes())
        return digest.hexdigest()

    def count_path_modes(self) -> dict[str, bool]:
        return {
            "encoder_training": self.encoder.training,
            "density_decoder_training": self.density_decoder.training,
            "density_head_training": self.density_head.training,
        }

    def forward(
        self,
        image: torch.Tensor,
        density_mask: torch.Tensor | None = None,
        compute_point: bool = True,
    ) -> dict[str, torch.Tensor]:
        if not self._density_loaded:
            raise RuntimeError("Load a locked density checkpoint before OADR-Net forward")
        with torch.no_grad():
            encoder_features = self.encoder(image)
            density_features = self.density_decoder(encoder_features)
            density_logits = self.density_head(density_features)
            density_logits = F.interpolate(
                density_logits,
                size=(self.density_output_size, self.density_output_size),
                mode="bilinear",
                align_corners=False,
            )
            density = F.softplus(density_logits)
            if density_mask is not None:
                density = density * density_mask
        if not compute_point:
            return {"density_logits": density_logits, "density": density}
        density_count_mass = density / self.density_scale
        density_local_mass = local_density_mass(density_count_mass)
        point_arguments = (
            [feature.detach() for feature in encoder_features],
            density_count_mass,
            density_local_mass,
        )
        point_outputs = self.point_branch(
            *point_arguments,
            output_size=self.point_output_size,
        )
        return {
            "density_logits": density_logits,
            "density": density,
            **point_outputs,
        }
