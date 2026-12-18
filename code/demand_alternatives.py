"""Price coefficient by purchase window under other instruments, samples and fixed effects
(Section 3.3, Appendix Table 6, Panel A).

Baseline, as in demand_cost.py: log share on the net fare (per $100) with carrier-route and
month fixed effects. The instrument is the carrier's mean fare in the same month and window
on its routes that share no endpoint with the route (unweighted mean over routes). Sample:
carrier-route-months with at least 300 sampled passengers and windows with at least 20.

Alternatives, all on the baseline sample:
  all_other_routes   : instrument over all the carrier's other routes
  weighted_instrument: baseline instrument, routes weighted by passengers
  jul_dec_2025       : baseline, travel months July to December 2025
  jan_jul_2026       : baseline, travel months January to July 2026
  route_month_fe     : carrier-route and route-by-month fixed effects

Usage: python -I demand_alternatives.py <est_groups.parquet> <out_dir>
"""
import sys

import numpy as np
import pandas as pd
import pyfixest as pf

EST, OUT = sys.argv[1], sys.argv[2]
WLAB = {1: '91+ days', 2: '22-90 days', 3: '<=21 days'}

d = pd.read_parquet(EST)
d['jrm_pax'] = d.groupby(['year', 'month', 'mkt', 'carrier']).pax.transform('sum')
d = d[(d.jrm_pax >= 300) & (d.pax >= 20) & d.endpoint_traffic.gt(0) & d.mean_fare_net.gt(0)].copy()
d['ym'] = d.year * 100 + d.month
d['logs'] = np.log((d.pax / 0.4) / (d.endpoint_traffic / 3))
d['p'] = d.mean_fare_net / 100
d['a'], d['b'] = d.mkt.str.split('-').str[0], d.mkt.str.split('-').str[1]
d['rm'] = d.mkt + '_' + d.ym.astype(str)
key = ['ym', 'carrier', 'window']


def far_routes_mean(df, weight):
    """Weighted mean fare over the carrier's routes, same month and window, sharing no endpoint."""
    x = df[key + ['a', 'b', 'p']].copy()
    x['w'] = df[weight]
    x['wp'] = x.p * x.w
    tot = x.groupby(key)[['wp', 'w']].sum().add_suffix('_T')
    ep = pd.concat([x[key + ['a', 'wp', 'w']].rename(columns={'a': 'apt'}),
                    x[key + ['b', 'wp', 'w']].rename(columns={'b': 'apt'})])
    ept = ep.groupby(key + ['apt'])[['wp', 'w']].sum()
    x = x.join(tot, on=key)
    x = x.join(ept.add_suffix('_A'), on=key + ['a']).join(ept.add_suffix('_B'), on=key + ['b'])
    # the route itself is in both endpoint sums, so it is added back once
    num = x.wp_T - x.wp_A - x.wp_B + x.wp
    den = x.w_T - x.w_A - x.w_B + x.w
    return num / den.where(den > 1e-9)


d['one'] = 1.0
d['iv_far'] = far_routes_mean(d, 'one')
d = d.dropna(subset=['iv_far']).copy()             # the sample of demand_cost.py
d['iv_far_weighted'] = far_routes_mean(d, 'pax')
S = d.groupby(key).p.transform('sum')
N = d.groupby(key).p.transform('size')
d['iv_all'] = (S - d.p) / (N - 1).where(N > 1)

specs = [
    ('baseline', d, 'iv_far', 'mkt^carrier + ym'),
    ('all_other_routes', d, 'iv_all', 'mkt^carrier + ym'),
    ('weighted_instrument', d, 'iv_far_weighted', 'mkt^carrier + ym'),
    ('jul_dec_2025', d[d.ym <= 202512], 'iv_far', 'mkt^carrier + ym'),
    ('jan_jul_2026', d[d.ym >= 202601], 'iv_far', 'mkt^carrier + ym'),
    ('route_month_fe', d, 'iv_far', 'mkt^carrier + rm'),
]
rows = []
for name, df, iv, fe in specs:
    for wv in (1, 2, 3):
        x = df[df.window == wv].dropna(subset=[iv])
        r = pf.feols(f'logs ~ 1 | {fe} | p ~ {iv}', data=x, vcov={'CRV1': 'mkt'})
        rows.append(dict(specification=name, window=WLAB[wv], alpha=-float(r.coef()['p']),
                         se=float(r.se()['p']), cells=int(len(x))))
res = pd.DataFrame(rows)
print(f'cells {len(d)}, routes {d.mkt.nunique()}')
print(res.round(3).to_string(index=False))
res.to_csv(f'{OUT}/demand_alternatives.csv', index=False)
