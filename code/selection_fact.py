"""Proposition 3 in the data (Section 3.2, Table 1): does each carrier's own booking-window mix
differ from its market's?"""
import sys, pandas as pd, numpy as np, pyfixest as pf
panel = sys.argv[1]
d = pd.read_parquet(panel)
d = d[(d.source == 'db1c') & (d.itin_type == 'direct') & (d.purchase_window.isin(['21AP', '2290', '91UP']))]
d['late'] = np.where(d.purchase_window == '21AP', d.pax, 0.0)
d['early'] = np.where(d.purchase_window == '91UP', d.pax, 0.0)
d['fx'] = d.mean_fare * d.pax
k = ['year', 'month', 'mkt']
c = d.groupby(k + ['carrier'], as_index=False)[['pax', 'late', 'early', 'fx']].sum()
m = c.groupby(k, as_index=False)[['pax', 'late', 'early', 'fx']].sum()
big = c[c.pax >= 300].groupby(k, as_index=False).carrier.nunique().rename(columns={'carrier': 'ncar'})
x = c.merge(m, on=k, suffixes=('', '_mkt')).merge(big, on=k)
x = x[(x.pax >= 300) & (x.ncar >= 2)].copy()
# compare a carrier with the REST of the market (others' records), not with a total that includes itself
for v in ['pax', 'late', 'early', 'fx']:
    x[v + '_oth'] = x[v + '_mkt'] - x[v]
x = x[x.pax_oth >= 300]
x['late_sh'] = x.late / x.pax
x['gap_late'] = x.late / x.pax - x.late_oth / x.pax_oth
x['gap_early'] = x.early / x.pax - x.early_oth / x.pax_oth
x['rel_fare'] = np.log((x.fx / x.pax) / (x.fx_oth / x.pax_oth))
g = (x.groupby('carrier')
       .agg(cells=('pax', 'size'), late_sh=('late_sh', 'mean'), gap_late=('gap_late', 'mean'),
            gap_early=('gap_early', 'mean'), rel_fare=('rel_fare', 'mean'))
       .sort_values('cells', ascending=False).head(9))
print(g.round(3).to_string())
x['rm'] = x.mkt + '_' + x.year.astype(str) + '_' + x.month.astype(str)
r = pf.feols('gap_late ~ rel_fare | rm', data=x, vcov={'CRV1': 'mkt'})
print('\nwithin route-month, late-share gap on log fare relative to others:',
      round(r.coef()['rel_fare'], 3), 'se', round(r.se()['rel_fare'], 3), 'cells', len(x))
print('mean |late-share gap|:', round(x.gap_late.abs().mean(), 3), '  pax-weighted:',
      round(np.average(x.gap_late.abs(), weights=x.pax), 3))
