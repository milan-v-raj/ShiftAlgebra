"""Pair-typed, order-aware calibration features for Phase 5."""
from __future__ import annotations

import numpy as np

from v4.phase4.manifest import PRIMITIVES, all_groups
from v4.phase4.method import components, feature_vector


def pair_basis_vector(row: dict, behavior: dict, metric: str, q: float) -> list[float]:
    """Build g0 + independent/envelope + 15 symmetric + 15 directional terms.

    For each unordered primitive pair {a,b}, the symmetric residual is the
    average of the two directed residuals. The directional term is their
    half-difference, sign-aligned to the target word's order. Pair columns are
    zero when either primitive is absent from the target word.
    """
    model_rows = behavior[row["model_id"]]
    tokens = row["word"].split(">")
    positions = {primitive: index for index, primitive in enumerate(tokens)}
    clean = model_rows["Identity"][metric]
    pair_scale = (len(tokens) * (len(tokens) - 1) / 2) ** (q - 1)
    symmetric, directional = [], []
    for group in all_groups():
        left, right = group.split("|")
        if left not in positions or right not in positions:
            symmetric.append(0.0)
            directional.append(0.0)
            continue
        left_single = model_rows[left][metric]
        right_single = model_rows[right][metric]
        forward = model_rows[f"{left}>{right}"][metric]
        reverse = model_rows[f"{right}>{left}"][metric]
        forward_residual = forward - left_single - right_single + clean
        reverse_residual = reverse - right_single - left_single + clean
        symmetric.append(pair_scale * 0.5 * (forward_residual + reverse_residual))
        order_sign = 1.0 if positions[left] < positions[right] else -1.0
        directional.append(pair_scale * order_sign * 0.5 * (forward_residual - reverse_residual))

    component = row["components"][metric]
    base = feature_vector(row, component, include_composition=False)
    base.extend((component["independent"], component["envelope"]))
    return base + symmetric + directional


def pair_basis_matrix(rows: list[dict], behavior: dict, metric: str, q: float) -> np.ndarray:
    return np.asarray([pair_basis_vector(row, behavior, metric, q) for row in rows], dtype=float)


def reference_matrix(rows: list[dict], metric: str) -> np.ndarray:
    return np.asarray([row["features"]["symmetric"][metric] for row in rows], dtype=float)


def target_metrics(rows: list[dict], metric: str) -> np.ndarray:
    return np.asarray([row["target"][metric] for row in rows], dtype=float)
