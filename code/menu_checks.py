"""Checks on the fitted menu (Section 3.6, Appendix B and Appendix Table 7).

(1) Fare co-movement with the late share within carrier-route (reported in Appendix B as a
    correlation).
(2) Delta versus American, United and Southwest on shared routes: change in the late buyer's
    information rent from the base (Jul-Sep 2025) to the end period (Oct 2025-Feb 2026, before the
    March 2026 rise in jet fuel prices), with carrier-route and route-month fixed effects; and the
    month-by-month version over Oct 2025-Jul 2026.

Usage: python -I menu_checks.py <menu_model_cells.parquet> <out_dir>
"""
import json
import sys

import numpy as np
import pandas as pd
import pyfixest as pf

m = pd.read_parquet(sys.argv[1])
OUT = sys.argv[2]
m['jr'] = m.mkt + '_' + m.carrier
m['log_tL'], m['log_tH'] = np.log(m.t_L), np.log(m.t_H)
for y in ['log_tL', 'log_tH']:
    r = pf.feols(f'{y} ~ pi_H | jr + ym', data=m, vcov={'CRV1': 'mkt'})
    print(f'{y} on late share (carrier-route and month FE): {r.coef()["pi_H"]:.3f} (se {r.se()["pi_H"]:.3f})')

BASE = [202507, 202508, 202509]
END = [202510, 202511, 202512, 202601, 202602]
x = m[m.carrier.isin(['DL', 'AA', 'UA', 'WN'])].copy()
x = x[x.groupby(['mkt', 'ym']).carrier.transform(lambda c: ('DL' in set(c)) and len(set(c)) > 1)]
x['DL'] = (x.carrier == 'DL').astype(float)
x['rm'] = x.mkt + '_' + x.ym.astype(str)
x['rent_share'] = x.rent_H / x.t_H

z = x[x.ym.isin(BASE + END)].copy()
z['DLxend'] = z.DL * z.ym.isin(END)
res = {'routes': int(z.mkt.nunique()), 'did': {}}
for y in ['rent_H', 'rent_share', 'pi_H', 'log_tH', 'log_tL']:
    r = pf.feols(f'{y} ~ DLxend | jr + rm', data=z, vcov={'CRV1': 'mkt'})
    res['did'][y] = [float(r.coef()['DLxend']), float(r.se()['DLxend'])]
    print(f'Delta x end, {y:10s}: {r.coef()["DLxend"]:8.4f} (se {r.se()["DLxend"]:.4f})  routes {z.mkt.nunique()}')
z['period'] = np.where(z.ym.isin(END), 'end', 'base')
lv = z.groupby(['DL', 'period']).apply(lambda g: np.average(g.rent_H, weights=g.pax))
res['rent_levels'] = {f'{"DL" if k[0] else "rivals"}_{k[1]}': float(v) for k, v in lv.items()}
print(lv.round(2))

post = sorted(mo for mo in x.ym.unique() if mo >= 202510)
w = x[x.ym.isin(BASE + post)].copy()
for mo in post:
    w[f'DL_{mo}'] = w.DL * (w.ym == mo)
rows = []
for y in ('rent_H', 'pi_H'):
    r = pf.feols(f'{y} ~ ' + ' + '.join(f'DL_{mo}' for mo in post) + ' | jr + rm', data=w, vcov={'CRV1': 'mkt'})
    for mo in post:
        rows.append(dict(outcome=y, ym=int(mo), coef=float(r.coef()[f'DL_{mo}']), se=float(r.se()[f'DL_{mo}'])))
ev = pd.DataFrame(rows)
print(ev.pivot(index='ym', columns='outcome', values=['coef', 'se']).round(3).to_string())
ev.to_csv(f'{OUT}/delta_monthly.csv', index=False)
res['monthly_routes'] = int(w.mkt.nunique())
with open(f'{OUT}/delta_menu.json', 'w') as fh:
    json.dump(res, fh, indent=1)
