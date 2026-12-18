"""Dollar value of the data in the fitted two-type menu (Section 3.5).

Value of knowing a cell's composition: the profit a carrier loses per traveller when it sets the
menu from a benchmark late share instead of the cell's own late share, with the fitted valuations
held fixed. The three benchmarks are those behind the three values of kappa in menu_model.py: the
overall mean late share, the mean for the same carrier, month and distance class, and the
carrier-route's own mean over the year, each computed from the other cells (leaving the cell out).
Cells with no other cell in their group have no benchmark and are left out.

Value of type-revealing data: personal profit minus menu profit per traveller.

Profit per traveller with quality q_L for the low type (cost q^2/2, q_H = theta_H):
  (1 - p) (theta_L q_L - q_L^2 / 2) - p D q_L + p theta_H^2 / 2,   p = late share, D = theta_H - theta_L.

Usage: python -I data_value.py <menu_model_cells.parquet> <out_dir>
"""
import json
import sys

import numpy as np
import pandas as pd

CELLS, OUT = sys.argv[1], sys.argv[2]
m = pd.read_parquet(CELLS)
p, thL, thH, D = m.pi_H, m.theta_L, m.theta_H, m.D
w = m.pax


def profit(q):
    return (1 - p) * (thL * q - q ** 2 / 2) - p * D * q + p * thH ** 2 / 2


def q_low(share):
    return np.maximum(thL - D * share / (1 - share), 0.0)


menu = profit(m.q_L)
assert np.allclose(m.q_L, q_low(p))
def loo_mean(keys=None):
    if keys is None:
        return (p.sum() - p) / (len(m) - 1)
    else:
        grp = m.groupby(keys).pi_H
        tot, cnt = grp.transform('sum'), grp.transform('size')
    return ((tot - p) / (cnt - 1)).where(cnt > 1)


benchmarks = {
    'overall_mean': loo_mean(),
    'carrier_month_distance_mean': loo_mean(['carrier', 'ym', 'dclass']),
    'carrier_route_mean': loo_mean(['carrier', 'mkt']),
}
mean_fare = np.average((1 - p) * m.t_L + p * m.t_H, weights=w)
res = {'cells': int(len(m)), 'mean_fare': float(mean_fare), 'composition': {}}
for name, share in benchmarks.items():
    ok = share.notna()
    loss = (menu - profit(q_low(share)))[ok]
    res['composition'][name] = {
        'cells': int(ok.sum()),
        'per_traveller': float(np.average(loss, weights=w[ok])),
        'share_of_mean_fare': float(np.average(loss, weights=w[ok]) / mean_fare),
        'per_carrier_route_month_median': float((loss * m.N[ok]).median()),
        'per_carrier_route_month_mean': float((loss * m.N[ok]).mean()),
    }
personal = (1 - p) * thL ** 2 / 2 + p * thH ** 2 / 2
res['type_revealing_per_traveller'] = float(np.average(personal - menu, weights=w))
print(json.dumps(res, indent=1))
with open(f'{OUT}/data_value.json', 'w') as fh:
    json.dump(res, fh, indent=1)
