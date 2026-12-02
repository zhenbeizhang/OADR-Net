from __future__ import annotations
from typing import Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from .heatmaps import points_to_heatmap
from .protocol import load_model_config

OUTPUT_SIZE = 48


INPUT_SIZE = 384


PRIMARY_SCOPE = "ge3m2_owned_core"


class DensityUNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        output_size: int,
        encoder_name: str = "resnet50",
        pretrained: bool = True,
        out_channels: int = 1,
    ) -> None:
        super().__init__()
        self.output_size = int(output_size)
        self.pretrained_loaded = False
        try:
            self.unet = smp.Unet(
                encoder_name=encoder_name,
                encoder_weights="imagenet" if pretrained else None,
                in_channels=in_channels,
                classes=out_channels,
                activation=None,
            )
            self.pretrained_loaded = bool(pretrained)
        except Exception:
            self.unet = smp.Unet(
                encoder_name=encoder_name,
                encoder_weights=None,
                in_channels=in_channels,
                classes=out_channels,
                activation=None,
            )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        output = self.unet(image)
        if output.shape[-2:] != (self.output_size, self.output_size):
            output = F.interpolate(
                output, size=(self.output_size, self.output_size), mode="bilinear", align_corners=False
            )
        return output


def _to_device(batch: tuple[torch.Tensor, dict[str, Any]], device: torch.device) -> tuple[torch.Tensor, dict[str, Any]]:
    images, targets = batch
    moved = dict(targets)
    for key in (
        "eval_count",
        "point_map",
        "semantic_visible_ge3m2",
        "valid_mask",
        "core_mask",
        "loss_mask",
    ):
        moved[key] = targets[key].to(device, non_blocking=True)
    moved["owned_points_yx"] = [points.to(device) for points in targets["owned_points_yx"]]
    return images.to(device, non_blocking=True), moved


def _output_mask(targets: dict[str, Any], size: int = OUTPUT_SIZE) -> torch.Tensor:
    return F.interpolate(targets["loss_mask"].float(), size=(size, size), mode="nearest")


def _scaled_points_yx(targets: dict[str, Any], size: int = OUTPUT_SIZE) -> list[torch.Tensor]:
    scale = float(size) / float(INPUT_SIZE)
    return [points * scale for points in targets["owned_points_yx"]]


def _gaussian_density(points_yx: list[torch.Tensor], size: int, sigma: float, device: torch.device) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        torch.arange(size, device=device, dtype=torch.float32),
        torch.arange(size, device=device, dtype=torch.float32),
        indexing="ij",
    )
    output = torch.zeros((len(points_yx), 1, size, size), device=device)
    for batch_index, points in enumerate(points_yx):
        for point in points:
            kernel = torch.exp(-((yy - point[0]) ** 2 + (xx - point[1]) ** 2) / (2.0 * sigma * sigma))
            output[batch_index, 0] += kernel / kernel.sum().clamp_min(1e-8)
    return output


def _center_heatmaps(points_yx: list[torch.Tensor], size: int, sigma: float, device: torch.device) -> torch.Tensor:
    heatmaps = []
    for points in points_yx:
        heatmaps.append(points_to_heatmap(points, size, size, sigma=sigma, device=device))
    return torch.cat(heatmaps, dim=0)


def _map_points_to_metres(points_yx: np.ndarray, transform: tuple[float, ...]) -> list[list[float]]:
    a, b, c, d, e, f = [float(value) for value in transform]
    output = []
    for row, col in points_yx:
        output.append([a * float(col) + b * float(row) + c, d * float(col) + e * float(row) + f])
    return output


def _prediction_rows(
    targets: dict[str, Any],
    counts: list[float],
    points_yx: list[np.ndarray] | None,
    method: str,
    count_source: str,
) -> list[dict[str, Any]]:
    rows = []
    points_yx = points_yx or [np.zeros((0, 2), dtype=np.float32) for _ in counts]
    for index, raw_count in enumerate(counts):
        points = np.asarray(points_yx[index], dtype=np.float32).reshape(-1, 2)
        rows.append(
            {
                "schema_version": "oadrnet_prediction_v1",
                "method": method,
                "window_id": targets["window_id"][index],
                "scene_id": targets["scene_id"][index],
                "scope": PRIMARY_SCOPE,
                "raw_count": float(max(raw_count, 0.0)),
                "target_count": int(round(float(targets["eval_count"][index].detach().cpu()))),
                "count_source": count_source,
                "points_yx_input": points.tolist(),
                "points_xy_m": _map_points_to_metres(points, targets["transform"][index]),
                "crs": targets["crs"][index],
            }
        )
    return rows


class BaseAdapter:
    name = "base"
    family = "base"
    implementation = "native"
    localization_capable = False
    output_size = OUTPUT_SIZE

    def __init__(self, in_channels: int, device: torch.device, learning_rate: float = 1e-3) -> None:
        self.device = device
        self.model = self.build_model(in_channels).to(device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=1e-4)
        self.gradient_clip_norm = 10.0

    def build_model(self, in_channels: int) -> nn.Module:
        raise NotImplementedError

    def train_step(self, batch: tuple[torch.Tensor, dict[str, Any]]) -> dict[str, float]:
        raise NotImplementedError

    @torch.no_grad()
    def predict(self, batch: tuple[torch.Tensor, dict[str, Any]]) -> list[dict[str, Any]]:
        raise NotImplementedError

    def _optimise(self, loss: torch.Tensor) -> None:
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{self.name} produced non-finite loss: {loss}")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.gradient_clip_norm)
        self.optimizer.step()

    def metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "implementation": self.implementation,
            "localization_capable": self.localization_capable,
            "backbone": type(self.model).__name__,
            "architecture": getattr(self, "architecture", type(self.model).__name__),
            "output_size": self.output_size,
            "pretrained_loaded": bool(
                getattr(self.model, "pretrained_loaded", False)
                or getattr(getattr(self.model, "features", None), "pretrained_loaded", False)
            ),
        }


class DensityRegressionAdapter(BaseAdapter):
    name = "density_regression"
    family = "Density Regression"
    implementation = "Gaussian density regression with masked mean squared error"

    def build_model(self, in_channels: int) -> nn.Module:
        raise NotImplementedError

    def _forward(self, images: torch.Tensor, targets: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        mask = _output_mask(targets, self.output_size)
        density_scaled = F.softplus(self.model(images)) * mask
        return density_scaled, mask

    def train_step(self, batch: tuple[torch.Tensor, dict[str, Any]]) -> dict[str, float]:
        self.model.train()
        images, targets = _to_device(batch, self.device)
        output, mask = self._forward(images, targets)
        target = _gaussian_density(
            _scaled_points_yx(targets, self.output_size), self.output_size, sigma=self.loss_settings["gaussian_sigma_cells"], device=self.device
        ) * self.loss_settings["target_scale"]
        loss = (((output - target) ** 2) * mask).sum() / mask.sum().clamp_min(1.0)
        self._optimise(loss)
        counts = output.detach().sum(dim=(1, 2, 3)) / self.loss_settings["target_scale"]
        return {"loss": float(loss.detach()), "pred_count_mean": float(counts.mean())}

    @torch.no_grad()
    def predict(self, batch: tuple[torch.Tensor, dict[str, Any]]) -> list[dict[str, Any]]:
        self.model.eval()
        images, targets = _to_device(batch, self.device)
        output, _ = self._forward(images, targets)
        counts = (output.sum(dim=(1, 2, 3)) / self.loss_settings["target_scale"]).detach().cpu().tolist()
        return _prediction_rows(targets, counts, None, self.name, "density_integral")


class DensityAdapter(DensityRegressionAdapter):
    implementation = "Gaussian density regression with masked mean squared error"
    architecture = "ImageNet ResNet-50 U-Net, 64x64 density output"
    output_size = 64

    def __init__(self, in_channels, device, learning_rate=5e-5, *, pretrained=True):
        self.pretrained = pretrained
        cfg, _ = load_model_config()
        self.loss_settings = cfg["objectives"]["density"]
        super().__init__(in_channels, device, learning_rate)

    def build_model(self, in_channels: int) -> nn.Module:
        return DensityUNet(
            in_channels, output_size=self.output_size, encoder_name="resnet50", pretrained=self.pretrained
        )
