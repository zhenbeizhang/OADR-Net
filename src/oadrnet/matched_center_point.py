from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fpn import ConvGNAct
from .model import OADRNet


class StandardCenterPointFPN(nn.Module):
    """Visual-only FPN control with a standard center-and-offset head.

    The feature levels, width, refinement depth, output resolution, and frozen
    count path match OADR-Net_control.  This control deliberately has no
    density-context input, observability head, reliability gate, or learned
    count path.
    """

    def __init__(self, encoder_channels: Sequence[int], width: int = 128) -> None:
        super().__init__()
        selected = list(encoder_channels)[-4:]
        self.lateral = nn.ModuleList(
            [nn.Conv2d(channels, width, 1) for channels in selected]
        )
        self.smooth = nn.ModuleList([ConvGNAct(width, width) for _ in selected])
        self.refine = nn.Sequential(
            ConvGNAct(width, width),
            ConvGNAct(width, width),
        )
        self.center_head = nn.Conv2d(width, 1, 1)
        self.offset_head = nn.Conv2d(width, 2, 1)
        nn.init.constant_(self.center_head.bias, -2.1972246)

    def forward(
        self,
        encoder_features: list[torch.Tensor],
        output_size: int = 128,
    ) -> dict[str, torch.Tensor]:
        features = encoder_features[-4:]
        laterals = [layer(feature) for layer, feature in zip(self.lateral, features)]
        pyramid: list[torch.Tensor] = [laterals[-1]]
        for index in range(len(laterals) - 2, -1, -1):
            top = F.interpolate(
                pyramid[-1],
                size=laterals[index].shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            pyramid.append(laterals[index] + top)
        pyramid = list(reversed(pyramid))
        pyramid = [layer(feature) for layer, feature in zip(self.smooth, pyramid)]
        target_shape = pyramid[0].shape[-2:]
        fused = torch.stack(
            [
                feature
                if feature.shape[-2:] == target_shape
                else F.interpolate(
                    feature,
                    size=target_shape,
                    mode="bilinear",
                    align_corners=False,
                )
                for feature in pyramid
            ],
            dim=0,
        ).mean(dim=0)
        fused = F.interpolate(
            fused,
            size=(output_size, output_size),
            mode="bilinear",
            align_corners=False,
        )
        point_features = self.refine(fused)
        return {
            "center_logits": self.center_head(point_features),
            "offsets": 0.5 * torch.tanh(self.offset_head(point_features)),
        }


class MatchedCenterPointNet(OADRNet):
    """Architecture-matched center-point control with the locked count path."""

    control_id = "matched_center_point"

    def __init__(
        self,
        in_channels: int = 5,
        encoder_name: str = "resnet50",
        density_decoder_channels: Sequence[int] = (256, 128, 64, 32, 16),
        point_width: int = 128,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            encoder_name=encoder_name,
            density_decoder_channels=density_decoder_channels,
            point_width=point_width,
        )
        self.point_branch = StandardCenterPointFPN(
            self.encoder.out_channels,
            width=point_width,
        )
        self.freeze_count_path()

    def forward(
        self,
        image: torch.Tensor,
        density_mask: torch.Tensor | None = None,
        compute_point: bool = True,
    ) -> dict[str, torch.Tensor]:
        if not self._density_loaded:
            raise RuntimeError(
                "Load a locked density checkpoint before matched-control forward"
            )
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
        point_outputs = self.point_branch(
            [feature.detach() for feature in encoder_features],
            output_size=self.point_output_size,
        )
        return {
            "density_logits": density_logits,
            "density": density,
            **point_outputs,
        }
