"""What the comparison of Delta with its rivals can and cannot show (Section 3.6).

The comparison in menu_checks.py regresses the fitted rent of a late buyer on a focal-carrier
by end-period indicator, with carrier-route and route-month fixed effects, among Delta,
American, United and Southwest on route-months where the focal carrier and at least one of
the others have a fitted menu. Base: July to September 2025. End: October 2025 to February
2026. This script reports:

(1) the number of routes that identify the coefficient: routes on which the focal carrier and
    a rival are both observed in the base and in the end period;
(2) the standard error clustered by route, and by route and month (eight months);
(3) the same regression with each of the four carriers in turn as the focal carrier (the
    comparison carriers then include Delta), and for the two log fares;
(4) what the fitted rent does when a share of buyers is charged a personal fare. On Delta's
    cells in the base period the fitted valuations are held fixed, a share of late (or
    advance) buyers pays theta^2 in place of the menu fare, and the menu is fitted again to
    the resulting mean fares. For late buyers the true mean rent is (1 - share) times the
    rent under the menu.

Usage: python -I delta_checks.py <menu_model_cells.parquet> <out_dir>
"""
import json
import sys

import numpy as np
import pandas as pd
import pyfixest as pf

CELLS, OUT = sys.argv[1], sys.argv[2]
FOUR = ['DL', 'AA', 'UA', 'WN']
BASE = [202507, 202508, 202509]
END = [202510, 202511, 202512, 202601, 202602]

m = pd.read_parquet(CELLS)
m['jr'] = m.mkt + '_' + m.carrier
m['rm'] = m.mkt + '_' + m.ym.astype(str)
m['month'] = m.ym.astype(str)
m['log_tL'], m['log_tH'] = np.log(m.t_L), np.log(m.t_H)


def sample(focal):
    x = m[m.carrier.isin(FOUR) & m.ym.isin(BASE + END)].copy()
    x['focal'] = (x.carrier == focal).astype(float)
    x['end'] = x.ym.isin(END).astype(float)
    g = x.groupby(['mkt', 'ym']).focal
    x = x[(g.transform('max') == 1) & (g.transform('size') > 1)].copy()
    x['focal_end'] = x.focal * x.end
    return x


def identifying_routes(x):
    """Routes with the focal carrier and a rival in a common month of each period."""
    periods = x.groupby('mkt').end.nunique()
    return int((periods == 2).sum())


def estimate(x, y):
    r1 = pf.feols(f'{y} ~ focal_end | jr + rm', data=x, vcov={'CRV1': 'mkt'})
    r2 = pf.feols(f'{y} ~ focal_end | jr + rm', data=x, vcov={'CRV1': 'mkt + month'})
    return {'coef': float(r1.coef()['focal_end']), 'se_route': float(r1.se()['focal_end']),
            'se_route_and_month': float(r2.se()['focal_end'])}


res = {'months': int(len(BASE + END))}
for focal in FOUR:
    x = sample(focal)
    res[focal] = {**estimate(x, 'rent_H'), 'routes_in_sample': int(x.mkt.nunique()),
                  'routes_identifying': identifying_routes(x),
                  'log_late_fare': estimate(x, 'log_tH'), 'log_advance_fare': estimate(x, 'log_tL')}

# (4) the fitted rent when some buyers pay a personal fare


def fitted_rent(tL, tH, pi_H):
    rho = pi_H / (1 - pi_H)
    lo, hi = np.sqrt(tL) * (1 + 1e-12), np.sqrt(tH) * 10
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        D = (mid - tL / mid) / rho
        pos = (mid + D) ** 2 - D * tL / mid - tH > 0
        hi = np.where(pos, mid, hi)
        lo = np.where(pos, lo, mid)
    x = 0.5 * (lo + hi)
    return (x - tL / x) / rho * tL / x


dl = m[(m.carrier == 'DL') & m.ym.isin(BASE)]
w = dl.pax.to_numpy()
tL, tH, pi = dl.t_L.to_numpy(), dl.t_H.to_numpy(), dl.pi_H.to_numpy()
pL, pH = dl.theta_L.to_numpy() ** 2, dl.theta_H.to_numpy() ** 2
base_rent = float(np.average(fitted_rent(tL, tH, pi), weights=w))
sim = {'cells': int(len(dl)), 'fitted_rent_menu': base_rent, 'late_buyers': {}, 'advance_buyers': {}}
for share in (0.1, 0.25, 0.5):
    late = fitted_rent(tL, (1 - share) * tH + share * pH, pi)
    adv = fitted_rent((1 - share) * tL + share * pL, tH, pi)
    sim['late_buyers'][str(share)] = {'fitted_rent': float(np.average(late, weights=w)),
                                      'true_mean_rent': (1 - share) * base_rent}
    sim['advance_buyers'][str(share)] = {'fitted_rent': float(np.average(adv, weights=w))}
res['personal_fares_for_a_share_of_buyers'] = sim

print(json.dumps(res, indent=1))
with open(f'{OUT}/delta_checks.json', 'w') as fh:
    json.dump(res, fh, indent=1)
