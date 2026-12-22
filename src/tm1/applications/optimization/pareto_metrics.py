from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np

DEFAULT_K_FINE = 3

def _pareto_mask_max(Y: np.ndarray, *, valid: np.ndarray | None = None) -> np.ndarray:
    n = Y.shape[0]
    mask = np.isfinite(Y).all(axis=1)
    if valid is not None:
        mask &= valid
    for i in range(n):
        if not mask[i]:
            continue
        for j in range(n):
            if i == j or not mask[j]:
                continue
            if np.all(Y[j] >= Y[i]) and np.any(Y[j] > Y[i]):
                mask[i] = False
                break
    return mask

def compute_hypervolume(
    Y_obj: Sequence[Sequence[float]] | np.ndarray,
    ref_point: Sequence[float] | None,
    *,
    feasible_mask: Sequence[bool] | np.ndarray | None = None,
) -> float | None:
    if ref_point is None:
        return None
    ref = np.asarray(ref_point, dtype=np.float64)
    if ref.shape != (2,) or not np.all(np.isfinite(ref)):
        raise ValueError(f'ref_point must be a finite length-2 sequence, got {ref_point!r}')
    pts = np.asarray(Y_obj, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] == 0:
        return 0.0
    valid = np.all(np.isfinite(pts), axis=1) & (pts[:, 0] > ref[0]) & (pts[:, 1] > ref[1])
    if feasible_mask is not None:
        valid &= np.asarray(feasible_mask, dtype=bool)
    pts = pts[valid]
    if pts.shape[0] == 0:
        return 0.0
    front = pts[_pareto_mask_max(pts)]
    front = np.unique(front, axis=0)
    order = np.argsort(front[:, 0], kind='mergesort')
    front = front[order]
    area = 0.0
    prev_x = float(ref[0])
    ref_y = float(ref[1])
    for x_val, y_val in front:
        dx = float(x_val) - prev_x
        dy = float(y_val) - ref_y
        if dx > 0.0 and dy > 0.0:
            area += dx * dy
            prev_x = float(x_val)
    return float(area)


def _objective_matrix(rows: Sequence[Mapping[str, Any]], objective_mode: str, *, use_fine: bool) -> np.ndarray:
    n_obj = 2 if objective_mode == 'pareto_q_dp' else 1
    if not rows:
        return np.empty((0, n_obj), dtype=np.float64)
    vals: list[list[float]] = []
    for row in rows:
        obj = row['fine_objectives'] if use_fine else row['objectives']
        if not isinstance(obj, Mapping):
            vals.append([math.nan] * n_obj)
        elif objective_mode == 'pareto_q_dp':
            vals.append([float(obj['U']), -float(obj['R'])])
        elif objective_mode == 'min_mass':
            vals.append([-float(obj['core_mass_kg'])])
        elif objective_mode == 'min_volume':
            vals.append([-float(obj['envelope_volume_m3'])])
        else:
            raise ValueError(f'unsupported objective_mode: {objective_mode!r}')
    return np.asarray(vals, dtype=np.float64)

def _tie_key(row: Mapping[str, Any]) -> tuple[float, float, int]:
    obj = row['objectives']
    return (float(obj['core_mass_kg']), float(obj['envelope_volume_m3']), int(row['index']))

def select_representative_points(
    history: Sequence[Mapping[str, Any]],
    active_indices: Sequence[int],
    *,
    objective_mode: str,
    k_target: int = DEFAULT_K_FINE,
) -> list[int]:
    if k_target < 1 or not active_indices:
        return []
    by_idx = {int(row['index']): row for row in history if isinstance(row, Mapping) and 'index' in row}
    pool = [by_idx[int(i)] for i in sorted(set(int(x) for x in active_indices)) if int(i) in by_idx]
    if not pool:
        return []

    if objective_mode in ('min_mass', 'min_volume'):
        primary = 'core_mass_kg' if objective_mode == 'min_mass' else 'envelope_volume_m3'
        secondary = 'envelope_volume_m3' if objective_mode == 'min_mass' else 'core_mass_kg'
        ordered = sorted(
            pool,
            key=lambda r: (
                float(r['objectives'][primary]),
                float(r['objectives'][secondary]),
                float(r['objectives']['R']),
                -float(r['objectives']['U']),
                int(r['index']),
            ),
        )
        best_val = float(ordered[0]['objectives'][primary])
        ties = [int(r['index']) for r in ordered if float(r['objectives'][primary]) == best_val]
        return ties[:k_target]

    if objective_mode != 'pareto_q_dp':
        raise ValueError(f'unsupported objective_mode: {objective_mode!r}')

    y_mat = _objective_matrix(pool, objective_mode, use_fine=False)
    front_mask = _pareto_mask_max(y_mat)
    front_rows = [row for row, keep in zip(pool, front_mask) if keep]
    if not front_rows:
        return []

    dedup_by_ur: dict[tuple[float, float], Mapping[str, Any]] = {}
    for row in front_rows:
        key = (float(row['objectives']['U']), float(row['objectives']['R']))
        prev = dedup_by_ur.get(key)
        if prev is None or _tie_key(row) < _tie_key(prev):
            dedup_by_ur[key] = row
    dedup = sorted(
        dedup_by_ur.values(),
        key=lambda r: (float(r['objectives']['R']), -float(r['objectives']['U']), *_tie_key(r)),
    )
    if len(dedup) <= k_target:
        return [int(r['index']) for r in dedup]

    selected: list[Mapping[str, Any]] = []
    remaining = list(dedup)

    lowest_r = min(
        remaining,
        key=lambda r: (float(r['objectives']['R']), -float(r['objectives']['U']), *_tie_key(r)),
    )
    selected.append(lowest_r)
    remaining.remove(lowest_r)
    if len(selected) >= k_target or not remaining:
        return [int(r['index']) for r in selected]

    highest_u = min(
        remaining,
        key=lambda r: (-float(r['objectives']['U']), float(r['objectives']['R']), *_tie_key(r)),
    )
    selected.append(highest_u)
    remaining.remove(highest_u)
    if len(selected) >= k_target or not remaining:
        return [int(r['index']) for r in selected]

    u_vals = [float(r['objectives']['U']) for r in dedup]
    r_vals = [float(r['objectives']['R']) for r in dedup]
    u_min, u_max = min(u_vals), max(u_vals)
    r_min, r_max = min(r_vals), max(r_vals)
    u_span = u_max - u_min
    r_span = r_max - r_min

    def norm_coords(row: Mapping[str, Any]) -> tuple[float, float]:
        du = 0.0 if u_span <= 0.0 else (u_max - float(row['objectives']['U'])) / u_span
        dr = 0.0 if r_span <= 0.0 else (float(row['objectives']['R']) - r_min) / r_span
        return du, dr

    def ideal_dist(row: Mapping[str, Any]) -> float:
        du, dr = norm_coords(row)
        a, b = (du, dr) if du <= dr else (dr, du)
        return math.hypot(a, b)

    knee = min(
        remaining,
        key=lambda r: (ideal_dist(r), *_tie_key(r)),
    )
    selected.append(knee)
    remaining.remove(knee)

    while len(selected) < k_target and remaining:
        sel_coords = [norm_coords(s) for s in selected]

        def spread_key(row: Mapping[str, Any]) -> tuple[float, float, float, float, int]:
            cu, cr = norm_coords(row)
            min_d = min(math.hypot(cu - su, cr - sr) for su, sr in sel_coords)
            return (-min_d, ideal_dist(row), *_tie_key(row))

        nxt = min(remaining, key=spread_key)
        selected.append(nxt)
        remaining.remove(nxt)

    return [int(r['index']) for r in selected]

