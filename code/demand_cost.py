"""Demand by purchase window and distance class (Hausman IV), Form 41 fuel cost per passenger,
observed versus static-pricing markups, and a two-type decomposition by minimum distance.

Usage: python -I demand_cost.py <est_groups.parquet> <repo>/results/panel <out_dir>
"""
import json
import sys

import numpy as np
import pandas as pd
import pyfixest as pf
from scipy.optimize import least_squares

EST, PANEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
WLAB = {1: '91+ days', 2: '22-90 days', 3: '<=21 days'}

d = pd.read_parquet(EST)
d['jrm_pax'] = d.groupby(['year', 'month', 'mkt', 'carrier']).pax.transform('sum')
d = d[(d.jrm_pax >= 300) & (d.pax >= 20) & d.endpoint_traffic.gt(0) & d.mean_fare_net.gt(0)].copy()
d['ym'] = d.year * 100 + d.month
d['logs'] = np.log((d.pax / 0.4) / (d.endpoint_traffic / 3))
d['p'] = d.mean_fare_net / 100
d['a'], d['b'] = d.mkt.str.split('-').str[0], d.mkt.str.split('-').str[1]

# ---- Hausman instrument excluding every route that shares an endpoint with this one
key = ['ym', 'carrier', 'window']
tot = d.groupby(key).p.agg(S='sum', N='size')
ep = pd.concat([d[key + ['a', 'p']].rename(columns={'a': 'apt'}), d[key + ['b', 'p']].rename(columns={'b': 'apt'})])
ept = ep.groupby(key + ['apt']).p.agg(['sum', 'size'])
d = d.join(tot, on=key)
d = d.join(ept.rename(columns={'sum': 'SA', 'size': 'NA'}), on=key + ['a'])
d = d.join(ept.rename(columns={'sum': 'SB', 'size': 'NB'}), on=key + ['b'])
n_far = d.N - d.NA - d.NB + 1
d['hausman_far'] = (d.S - d.SA - d.SB + d.p) / n_far.where(n_far > 0)
d = d.dropna(subset=['hausman_far'])

# ---- distance classes (terciles of route distance)
rd = d.groupby('mkt').mean_distance.mean()
cuts = rd.quantile([1 / 3, 2 / 3]).to_numpy()
d['dclass'] = np.digitize(d.mean_distance, cuts) + 1          # 1 short, 2 medium, 3 long

# ---- IV slopes by window x distance class
rows = []
for w in (1, 2, 3):
    for c in (1, 2, 3):
        x = d[(d.window == w) & (d.dclass == c)]
        r = pf.feols('logs ~ 1 | mkt^carrier + ym | p ~ hausman_far', data=x, vcov={'CRV1': 'mkt'})
        rows.append(dict(window=w, dclass=c, alpha=-r.coef()['p'], se=r.se()['p'], n=len(x),
                         price=np.average(x.p, weights=x.pax) * 100))
slopes = pd.DataFrame(rows)
for w in (1, 2, 3):
    x = d[d.window == w]
    r = pf.feols('logs ~ 1 | mkt^carrier + ym | p ~ hausman_far', data=x, vcov={'CRV1': 'mkt'})
    slopes.loc[len(slopes)] = dict(window=w, dclass=0, alpha=-r.coef()['p'], se=r.se()['p'], n=len(x),
                                   price=np.average(x.p, weights=x.pax) * 100)
slopes['elasticity'] = -slopes.alpha * slopes.price / 100

# ---- Form 41 fuel cost per passenger
cap = pd.read_parquet(f'{PANEL}/cap_m_apmk.parquet')
fuel = pd.read_parquet(f'{PANEL}/fuel_m_carrier.parquet')
dist = pd.read_parquet(f'{PANEL}/mc_m_apmk_direct.parquet', columns=['mkt', 'mean_distance', 'pax'])
dist = dist.groupby('mkt').apply(lambda x: np.average(x.mean_distance, weights=x.pax)).rename('distance')
cap = cap.join(dist, on='mkt')
cap = cap[cap.seats > 0].copy()
cap['mainline_share'] = 1 - (cap.seats_regional.fillna(0) / cap.seats).clip(0, 1)
cap['rpm_mainline'] = cap.passengers * cap.mainline_share * cap.distance
rpm = cap.groupby(['year', 'month', 'carrier']).rpm_mainline.sum().rename('rpm')
fuel = fuel.join(rpm, on=['year', 'month', 'carrier'])
fuel['gal_per_rpm'] = fuel.gallons / fuel.rpm
fuel = fuel[(fuel.gal_per_rpm > 0.005) & (fuel.gal_per_rpm < 0.05)]   # drop carriers whose RPM coverage is broken
d = d.merge(fuel[['year', 'month', 'carrier', 'gal_per_rpm']], on=['year', 'month', 'carrier'], how='left')
d['fuel_cost_pax'] = d.usd_per_gallon * d.gal_per_rpm * d.mean_distance       # dollars per passenger, one way
gpr = fuel[fuel.carrier.isin(['DL', 'AA', 'UA', 'WN', 'AS', 'B6', 'F9', 'NK', 'G4'])].groupby('carrier').gal_per_rpm.median()

# ---- observed markups (fuel cost as marginal cost) versus static-pricing markups
c = d.dropna(subset=['fuel_cost_pax']).copy()
c['price'] = c.p * 100
c['lerner_obs'] = (c.price - c.fuel_cost_pax) / c.price
a_w = slopes[slopes.dclass == 0].set_index('window').alpha
c['lerner_static'] = 1 / (a_w.reindex(c.window).to_numpy() * c.p)      # logit, small shares: L = 1/(alpha p)
cmp = c.groupby('window').apply(lambda x: pd.Series({
    'price': np.average(x.price, weights=x.pax), 'fuel_cost': np.average(x.fuel_cost_pax, weights=x.pax),
    'lerner_observed': np.average(x.lerner_obs, weights=x.pax),
    'lerner_static_pricing': np.average(x.lerner_static, weights=x.pax),
    'static_price_at_fuel_cost': np.average(x.fuel_cost_pax + 100 / a_w[x.name], weights=x.pax)}))

# ---- two-type decomposition by minimum distance:
#      alpha_wc = b_wc alpha_L + (1 - b_wc) alpha_H, b_wc = Lambda(l_w + m_c), m_1 = 0
s9 = slopes[slopes.dclass > 0].reset_index(drop=True)


def resid(th):
    aL, aH = th[0], th[1]
    lw = th[2:5]
    mc = np.r_[0.0, th[5:7]]
    b = 1 / (1 + np.exp(-(lw[s9.window - 1] + mc[s9.dclass - 1])))
    return (b * aL + (1 - b) * aH - s9.alpha) / s9.se


fits = []
for st in ([1.0, 0.05, 2, 0, -2, 0, 0], [0.9, 0.1, 1, -1, -2, 0, 0], [1.5, 0.0, 1, -1, -3, 0.5, 0.5]):
    f = least_squares(resid, st, bounds=([0, 0, -10, -10, -10, -10, -10], [5, 2, 10, 10, 10, 10, 10]))   # alpha_H >= 0
    fits.append(f)
f = min(fits, key=lambda z: z.cost)
th = f.x
b9 = 1 / (1 + np.exp(-(th[2:5][s9.window - 1] + np.r_[0.0, th[5:7]][s9.dclass - 1])))
s9['leisure_share_of_buyers'] = b9
J = 2 * f.cost
free = np.ones(len(th), bool)
free[1] = th[1] > 1e-8                 # alpha_H at its bound of zero: not a free parameter
try:
    cov = np.linalg.inv(f.jac[:, free].T @ f.jac[:, free])
    se_th = np.full(len(th), np.nan)
    se_th[free] = np.sqrt(np.diag(cov))
except np.linalg.LinAlgError:
    se_th = np.full(len(th), np.nan)
by_w = s9.groupby('window').apply(lambda x: np.average(x.leisure_share_of_buyers, weights=x.n))

res = {
    'n_cells': int(len(d)), 'n_routes': int(d.mkt.nunique()),
    'distance_tercile_cuts_miles': cuts.round(0).tolist(),
    'alpha_L_per_100': [th[0], se_th[0]], 'alpha_H_per_100': [th[1], se_th[1]],
    'min_distance_J': J, 'J_df': int(len(s9) - free.sum()),
    'leisure_share_of_buyers_by_window': {WLAB[w]: float(v) for w, v in by_w.items()},
    'gallons_per_rpm_median_by_carrier': gpr.round(4).to_dict(),
}
print(json.dumps(res, indent=1, default=float))
print('\nIV slopes (alpha per $100, Hausman excluding shared endpoints):')
print(s9.assign(window=s9.window.map(WLAB)).round(3).to_string(index=False))
print(slopes[slopes.dclass == 0].assign(window=lambda x: x.window.map(WLAB)).round(3).to_string(index=False))
print('\nObserved markups (fuel cost as marginal cost) versus static pricing against window demand:')
print(cmp.rename(index=WLAB).round(3).to_string())
slopes.to_csv(f'{OUT}/demand_slopes.csv', index=False)
s9.to_csv(f'{OUT}/two_type_min_distance.csv', index=False)
cmp.to_csv(f'{OUT}/markups_observed_vs_static.csv')
with open(f'{OUT}/demand_cost.json', 'w') as fh:
    json.dump(res, fh, indent=1, default=float)
