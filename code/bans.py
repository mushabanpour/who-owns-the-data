"""Welfare under three pricing regimes in the fitted two-type menu (Section 3.7, Table 5, Proposition 6).

Regimes, per carrier-route-month (quantities per potential traveller):
  personal  : type-revealing data; first-degree: q_k = theta_k, t_k = theta_k^2, buyers' surplus 0
  menu      : comparison pricing, the observed (fitted) menu
  single    : a ban on all discrimination; one ticket at one fare; the carrier either pools
              (q = theta_L, t = theta_L^2, everyone flies) or excludes the low type
              (q = theta_H, t = theta_H^2, only high types fly), whichever is more profitable.
Cost per passenger carried: c = 0 (main: the seat is already flown) or the Form 41 fuel cost.
With fuel cost, only cells where the observed menu beats dropping the advance rung are kept
(revealed preference: the carrier chose to serve both types).
The share of passengers in markets that a single fare would close is also reported for a
range of costs per passenger (multiples of the fuel cost, and the fuel cost plus $20).

Usage: python -I bans.py <menu_model_cells.parquet> <out_dir>
"""
import json
import sys

import numpy as np
import pandas as pd

CELLS, OUT = sys.argv[1], sys.argv[2]
m = pd.read_parquet(CELLS)
ULCC = {'NK', 'F9', 'G4', 'SY', 'MX', 'XP'}


def regimes(x, cost):
    pH = x.pi_H.to_numpy(); pL = 1 - pH
    tL, tH, qL = x.t_L.to_numpy(), x.t_H.to_numpy(), x.q_L.to_numpy()
    thL, thH = x.theta_L.to_numpy(), x.theta_H.to_numpy()
    c = cost
    D = thH - thL
    r = {}
    r['menu_profit'] = pL * (tL - qL ** 2 / 2 - c) + pH * (tH - thH ** 2 / 2 - c)
    r['menu_cs'] = pH * D * qL
    r['personal_profit'] = pL * (thL ** 2 / 2 - c) + pH * (thH ** 2 / 2 - c)
    r['personal_cs'] = np.zeros_like(pH)
    pool_profit = thL ** 2 / 2 - c
    excl_profit = pH * (thH ** 2 / 2 - c)
    excl = excl_profit > pool_profit
    r['single_excludes'] = excl.astype(float)
    r['single_profit'] = np.where(excl, excl_profit, pool_profit)
    r['single_cs'] = np.where(excl, 0.0, pH * D * thL)
    r['single_fare'] = np.where(excl, thH ** 2, thL ** 2)
    r['single_travellers'] = np.where(excl, pH, 1.0)          # share of potential travellers who fly
    for k in ('menu', 'personal', 'single'):
        r[f'{k}_ts'] = r[f'{k}_profit'] + r[f'{k}_cs']
    r['both_lose_single'] = ((r['single_profit'] < r['menu_profit'] - 1e-9) & (r['single_cs'] < r['menu_cs'] - 1e-9)).astype(float)
    r['consistent'] = (r['menu_profit'] >= excl_profit - 1e-9).astype(float)
    return pd.DataFrame(r, index=x.index)


def summarize(x, r, w):
    def a(col):
        return float(np.average(r[col], weights=w))
    out = {f'{k}_{v}': a(f'{k}_{v}') for k in ('personal', 'menu', 'single') for v in ('profit', 'cs', 'ts')}
    out.update(share_single_excludes=a('single_excludes'), share_both_lose_under_single=a('both_lose_single'),
               single_fare_if_pool=float(np.average(r.single_fare[r.single_excludes == 0], weights=w[r.single_excludes == 0])),
               single_fare_if_exclude=float(np.average(r.single_fare[r.single_excludes == 1], weights=w[r.single_excludes == 1]))
               if (r.single_excludes == 1).any() else None,
               share_travellers_flying_under_single=a('single_travellers'),
               cells=int(len(x)))
    return out


res = {}
# main: c = 0
r0 = regimes(m, 0.0)
res['cost_zero'] = summarize(m, r0, m.pax)
res['cost_zero']['by_late_share_quintile'] = (
    pd.DataFrame({'q': pd.qcut(m.pi_H, 5, labels=False), 'ex': r0.single_excludes, 'w': m.pax,
                  'pi': m.pi_H})
    .groupby('q').apply(lambda g: pd.Series({'late_share': np.average(g.pi, weights=g.w),
                                             'share_exclude': np.average(g.ex, weights=g.w)}))
    .round(3).to_dict(orient='index'))
grp = np.where(m.carrier.isin(ULCC), 'ULCC', np.where(m.carrier.isin(['DL', 'AA', 'UA']), 'network', 'other'))
res['cost_zero']['share_exclude_by_carrier_group'] = (
    pd.DataFrame({'g': grp, 'ex': r0.single_excludes, 'w': m.pax})
    .groupby('g').apply(lambda g: float(np.average(g.ex, weights=g.w))).round(3).to_dict())
# robustness: c = fuel cost per passenger, revealed-preference-consistent cells
mf = m.dropna(subset=['c0']).copy()
rf = regimes(mf, mf.c0.to_numpy())
keep = rf.consistent == 1
res['cost_fuel_consistent'] = summarize(mf[keep], rf[keep], mf.pax[keep])
res['cost_fuel_consistent']['share_cells_consistent'] = float(np.average(keep, weights=mf.pax))

# share of passengers in markets that a single fare would close, by cost per passenger
rows = []
for lab, cost in [('zero', 0.0 * mf.c0), ('half_fuel', 0.5 * mf.c0), ('fuel', mf.c0), ('1.5x_fuel', 1.5 * mf.c0),
                  ('twice_fuel', 2.0 * mf.c0), ('fuel_plus_20', mf.c0 + 20.0)]:
    rc = regimes(mf, cost.to_numpy())
    kc = rc.consistent == 1
    rows.append(dict(cost=lab, mean_cost=float(np.average(cost, weights=mf.pax)),
                     share_passengers_kept=float(np.average(kc, weights=mf.pax)),
                     closed_share_kept=float(np.average(rc.single_excludes[kc], weights=mf.pax[kc])),
                     closed_and_kept_share_of_all=float(np.average(rc.single_excludes * kc, weights=mf.pax)),
                     closed_share_all=float(np.average(rc.single_excludes, weights=mf.pax)),
                     cells_kept=int(kc.sum())))
closure = pd.DataFrame(rows)
res['closure_by_cost'] = {'cells_with_fuel_cost': int(len(mf)), 'rows': rows}
print(closure.round(3).to_string(index=False))
closure.to_csv(f'{OUT}/closure_by_cost.csv', index=False)
print(json.dumps(res, indent=1, default=float))
with open(f'{OUT}/bans.json', 'w') as fh:
    json.dump(res, fh, indent=1, default=float)
