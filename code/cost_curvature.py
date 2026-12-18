"""The fitted menu under other curvatures of the cost of quality (Section 3.8, Appendix Table 8).

The two-type menu of Lemma 1 is fitted in menu_model.py with cost q^2/2. Here the cost is
q^gamma / gamma with gamma > 1. Write e = 1 / (gamma - 1). The menu is
    q_H = theta_H^e,   q_L = (theta_L - D rho)^e,   D = theta_H - theta_L,   rho = pi_H / pi_L,
    t_L = theta_L q_L,  t_H = theta_H^(1+e) - D q_L.
For every gamma the two fares and the late share of a cell determine (theta_L, theta_H)
exactly, so the data cannot tell the curvatures apart. The script refits every cell for each
gamma and reports the late buyer's information rent D q_L and the fares under a personal
signal, theta_k^(1+e).

Usage: python -I cost_curvature.py <menu_model_cells.parquet> <out_dir>
"""
import json
import sys

import numpy as np
import pandas as pd

CELLS, OUT = sys.argv[1], sys.argv[2]
GAMMAS = (1.5, 2.0, 3.0, 4.0, 5.0)

m = pd.read_parquet(CELLS)
tL, tH = m.t_L.to_numpy(), m.t_H.to_numpy()
rho = (m.pi_H / (1 - m.pi_H)).to_numpy()
w = m.pax.to_numpy()


def fit(gamma):
    """Solve the two payment equations for theta_L by bisection, cell by cell (vectorized)."""
    e = 1.0 / (gamma - 1.0)

    def parts(x):
        virtual = (tL / x) ** (gamma - 1.0)        # theta_L - D rho, from t_L = theta_L q_L
        D = (x - virtual) / rho
        return D, (x + D) ** (1 + e) - D * tL / x - tH

    lo = tL ** (1.0 / (1.0 + e)) * (1 + 1e-12)     # D = 0 here, and the excess is t_L - t_H < 0
    hi = lo * 100
    assert np.all(parts(lo)[1] < 0) and np.all(parts(hi)[1] > 0)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        pos = parts(mid)[1] > 0
        hi = np.where(pos, mid, hi)
        lo = np.where(pos, lo, mid)
    x = 0.5 * (lo + hi)
    D, err = parts(x)
    return x, D, tL / x, float(np.max(np.abs(err) / tH))


rows = []
for gamma in GAMMAS:
    thL, D, qL, err = fit(gamma)
    e = 1.0 / (gamma - 1.0)
    rent = D * qL
    rows.append({
        'gamma': gamma,
        'rent_late_buyer': float(np.average(rent, weights=w)),
        'rent_share_of_late_fare': float(np.average(rent / tH, weights=w)),
        'fare_personal_advance': float(np.average(thL ** (1 + e), weights=w)),
        'fare_personal_late': float(np.average((thL + D) ** (1 + e), weights=w)),
        'consumer_surplus_per_traveller': float(np.average(m.pi_H.to_numpy() * rent, weights=w)),
        'cells': int(len(m)),
        'max_relative_fit_error': err,
    })
    if gamma == 2.0:                               # must reproduce menu_model.py
        assert np.allclose(rent, m.rent_H.to_numpy(), rtol=1e-8)

res = pd.DataFrame(rows)
print(res.round(3).to_string(index=False))
res.to_csv(f'{OUT}/cost_curvature.csv', index=False)
with open(f'{OUT}/cost_curvature.json', 'w') as fh:
    json.dump(rows, fh, indent=1)
