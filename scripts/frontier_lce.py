#!/usr/bin/env python3
"""Lower convex envelope (LCE) benchmark of a heuristic family, per trace.

Under time-sharing, any convex combination of two operating points (acceptance a, power p) of the
family is achievable in the long run, so the least power that reaches acceptance >= a is the lower
convex envelope of the points, made non-decreasing in a (free disposal of acceptance):

    P*(a) = min { sum_i th_i p_i : sum_i th_i a_i >= a, th in simplex }.

Below the acceptance of the least-power point, P*(a) is that point's power; above the largest
acceptance of the family, the benchmark is undefined (the method lies outside the family's range).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def lce(points: np.ndarray) -> np.ndarray:
    """Vertices (a, p) of the non-decreasing lower convex envelope, sorted by a."""
    pts = np.unique(points[np.lexsort((points[:, 1], points[:, 0]))], axis=0)
    i0 = int(np.argmin(pts[:, 1] + 1e-12 * pts[:, 0]))          # least-power point (ties: lower a)
    pts = pts[pts[:, 0] >= pts[i0, 0]]
    hull = []
    for a, p in pts:
        # keep only the best power for equal acceptance
        if hull and abs(hull[-1][0] - a) < 1e-12:
            if p < hull[-1][1]:
                hull.pop()
            else:
                continue
        while len(hull) >= 2:
            (a1, p1), (a2, p2) = hull[-2], hull[-1]
            if (p2 - p1) * (a - a1) >= (p - p1) * (a2 - a1):      # middle point on or above the chord
                hull.pop()
            else:
                break
        hull.append((a, p))
    h = np.array(hull)
    # non-decreasing: drop vertices whose power is below the previous one (cannot happen after i0)
    return h


def lce_power(h: np.ndarray, a: float) -> float:
    if a <= h[0, 0]:
        return float(h[0, 1])
    if a > h[-1, 0]:
        return float("nan")
    return float(np.interp(a, h[:, 0], h[:, 1]))


def lce_gaps(df: pd.DataFrame, methods, family) -> pd.DataFrame:
    """Gap of each method to the per-trace LCE of ``family`` (list of method names).

    ``region``: 'inside' (a within the family's acceptance range), 'below' (a under the least-power
    point: compared with that point), 'above' (a beyond every family point: gap computed against the
    highest-acceptance point, which the method dominates in acceptance).
    """
    rows = []
    for (topo, load, seed), g in df.groupby(["topology", "load", "seed"]):
        fam = g[g.method.isin(family)]
        if len(fam) < 2:
            continue
        pts = fam[["acceptance", "avg_power_w"]].to_numpy(float)
        h = lce(pts)
        for m in methods:
            r = g[g.method == m]
            if r.empty:
                continue
            a, p = float(r.acceptance.iloc[0]), float(r.avg_power_w.iloc[0])
            if a > h[-1, 0] + 1e-12:
                region, pf = "above", float(h[-1, 1])
            elif a < h[0, 0] - 1e-12:
                region, pf = "below", float(h[0, 1])
            else:
                region, pf = "inside", lce_power(h, a)
            rows.append(dict(topology=topo, load=load, seed=seed, method=m, acceptance=a, power=p,
                             front_power=pf, gap=(p - pf) / pf, region=region,
                             fam_amin=float(h[0, 0]), fam_amax=float(pts[:, 0].max()), n_vertices=len(h)))
    return pd.DataFrame(rows)
