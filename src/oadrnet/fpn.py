from __future__ import annotations


from collections.abc import Sequence




import torch


import torch.nn as nn


import torch.nn.functional as F




def _group_count(channels: int) -> int:
    for groups in (16, 8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class ConvGNAct(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )


def _disk_kernel(radius_cells: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    extent = max(int(torch.ceil(torch.tensor(radius_cells)).item()), 1)
    coords = torch.arange(-extent, extent + 1, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    kernel = ((yy.square() + xx.square()) <= radius_cells**2).to(dtype)
    return kernel[None, None]


def local_density_mass(
    density_count_mass: torch.Tensor,
    radius_m: float = 8.0,
    input_size_px: int = 384,
    density_size_px: int = 64,
    gsd_m: float = 0.5,
) -> torch.Tensor:
    metres_per_cell = gsd_m * float(input_size_px) / float(density_size_px)
    radius_cells = float(radius_m) / metres_per_cell
    kernel = _disk_kernel(radius_cells, density_count_mass.device, density_count_mass.dtype)
    return F.conv2d(density_count_mass, kernel, padding=kernel.shape[-1] // 2)


class PointFPN(nn.Module):

    def __init__(self, encoder_channels: Sequence[int], width: int = 128) -> None:
        super().__init__()
        selected = list(encoder_channels)[-4:]
        self.lateral = nn.ModuleList([nn.Conv2d(channels, width, 1) for channels in selected])
        self.smooth = nn.ModuleList([ConvGNAct(width, width) for _ in selected])
        self.refine = nn.Sequential(
            ConvGNAct(width + 2, width),
            ConvGNAct(width, width),
        )
        self.center_head = nn.Conv2d(width, 1, 1)
        self.offset_head = nn.Conv2d(width, 2, 1)
        self.observability_head = nn.Conv2d(width, 1, 1)
        nn.init.constant_(self.center_head.bias, -2.1972246)

    def forward(
        self,
        encoder_features: list[torch.Tensor],
        density_count_mass: torch.Tensor,
        density_local_mass: torch.Tensor,
        output_size: int = 128,
    ) -> dict[str, torch.Tensor]:
        features = encoder_features[-4:]
        laterals = [layer(feature) for layer, feature in zip(self.lateral, features)]
        pyramid: list[torch.Tensor] = [laterals[-1]]
        for index in range(len(laterals) - 2, -1, -1):
            top = F.interpolate(pyramid[-1], size=laterals[index].shape[-2:], mode="bilinear", align_corners=False)
            pyramid.append(laterals[index] + top)
        pyramid = list(reversed(pyramid))
        pyramid = [layer(feature) for layer, feature in zip(self.smooth, pyramid)]
        target_shape = pyramid[0].shape[-2:]
        fused = torch.stack(
            [
                feature
                if feature.shape[-2:] == target_shape
                else F.interpolate(feature, size=target_shape, mode="bilinear", align_corners=False)
                for feature in pyramid
            ],
            dim=0,
        ).mean(dim=0)
        fused = F.interpolate(fused, size=(output_size, output_size), mode="bilinear", align_corners=False)

        density_context = torch.log1p(density_count_mass.detach()).clamp_max(torch.log(torch.tensor(9.0, device=fused.device)))
        density_context = density_context / torch.log(torch.tensor(9.0, device=fused.device))
        crowd_context = torch.log1p(density_local_mass.detach()) / torch.log(torch.tensor(9.0, device=fused.device))
        crowd_context = crowd_context.clamp(0.0, 1.0)
        density_context = F.interpolate(density_context, size=(output_size, output_size), mode="bilinear", align_corners=False)
        crowd_context = F.interpolate(crowd_context, size=(output_size, output_size), mode="bilinear", align_corners=False)
        point_features = self.refine(
            torch.cat(
                [fused, density_context, crowd_context],
                dim=1,
            )
        )
        return {
            "center_logits": self.center_head(point_features),
            "offsets": 0.5 * torch.tanh(self.offset_head(point_features)),
            "observability_logits": self.observability_head(point_features),
            "crowding_context": crowd_context,
            "local_density_mass": F.interpolate(
                density_local_mass.detach(),
                size=(output_size, output_size),
                mode="bilinear",
                align_corners=False,
            ),
        }
