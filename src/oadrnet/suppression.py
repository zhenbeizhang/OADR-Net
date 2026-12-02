import numpy as np

INPUT_SIZE = 384


POINT_SIZE = 128


def _greedy_dynamic_radius_nms(
    coordinates: np.ndarray,
    radii_m: np.ndarray,
    order: np.ndarray,
    gsd_m: float,
) -> list[int]:
    """Run exact greedy NMS with a spatial index for nearby kept points."""
    if order.size == 0:
        return []

    maximum_radius_m = float(np.max(radii_m[order]))
    if not np.isfinite(maximum_radius_m) or maximum_radius_m <= 0.0:
        raise ValueError("NMS radii must be finite and positive")
    if not np.isfinite(gsd_m) or gsd_m <= 0.0:
        raise ValueError("GSD must be finite and positive")

    cell_size_m = maximum_radius_m
    buckets: dict[tuple[int, int], list[int]] = {}
    kept_indices: list[int] = []

    for candidate_index_raw in order.tolist():
        candidate_index = int(candidate_index_raw)
        point = coordinates[candidate_index]
        radius = float(radii_m[candidate_index])
        cell = (
            int(np.floor(float(point[0]) * gsd_m / cell_size_m)),
            int(np.floor(float(point[1]) * gsd_m / cell_size_m)),
        )
        accept = True
        for row_offset in (-1, 0, 1):
            if not accept:
                break
            for col_offset in (-1, 0, 1):
                nearby = buckets.get((cell[0] + row_offset, cell[1] + col_offset), ())
                for kept_index in nearby:
                    kept_point = coordinates[kept_index]
                    kept_radius = float(radii_m[kept_index])
                    distance_m = float(np.linalg.norm(point - kept_point) * gsd_m)
                    if distance_m < max(radius, kept_radius):
                        accept = False
                        break
                if not accept:
                    break
        if accept:
            kept_indices.append(candidate_index)
            buckets.setdefault(cell, []).append(candidate_index)

    return kept_indices
