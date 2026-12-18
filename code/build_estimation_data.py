"""Build the group-level data for the analysis of Section 3.

One row per route x month x purchase window x carrier (DB1C, direct, marketing
carrier), with fares, passengers, the carrier's T-100 seats and load factor on
the route-month, a market-size proxy from T-100 endpoint traffic, and the
carrier's Form 41 fuel price.

Usage: python -I build_estimation_data.py <repo>/results/panel <out.parquet>
"""
import sys
import numpy as np
import pandas as pd

panel, out = sys.argv[1], sys.argv[2]

g = pd.read_parquet(f'{panel}/mc_m_pw_apmk.parquet')
g = g[(g.source == 'db1c') & (g.itin_type == 'direct') & g.purchase_window.isin(['91UP', '2290', '21AP'])]
g = g[['year', 'month', 'mkt', 'carrier', 'purchase_window', 'pax', 'mean_fare', 'sd_fare',
       'p10', 'p50', 'p90', 'mean_fare_net', 'mean_distance']].copy()
g['window'] = g.purchase_window.map({'91UP': 1, '2290': 2, '21AP': 3})

cap = pd.read_parquet(f'{panel}/cap_m_apmk.parquet')
cap = cap.groupby(['year', 'month', 'mkt', 'carrier'], as_index=False)[['seats', 'departures', 'passengers']].sum()
cap['load_factor'] = np.where(cap.seats > 0, cap.passengers / cap.seats, np.nan)

# market size proxy: geometric mean of the endpoints' monthly T-100 passengers (all carriers)
ends = cap.assign(a=cap.mkt.str.split('-').str[0], b=cap.mkt.str.split('-').str[1])
apt = pd.concat([ends[['year', 'month', 'a', 'passengers']].rename(columns={'a': 'apt'}),
                 ends[['year', 'month', 'b', 'passengers']].rename(columns={'b': 'apt'})])
apt = apt.groupby(['year', 'month', 'apt'], as_index=False).passengers.sum()
rm = g[['year', 'month', 'mkt']].drop_duplicates()
rm['a'], rm['b'] = rm.mkt.str.split('-').str[0], rm.mkt.str.split('-').str[1]
for e in 'ab':
    rm = rm.merge(apt.rename(columns={'apt': e, 'passengers': f'apt_pax_{e}'}), on=['year', 'month', e], how='left')
rm['endpoint_traffic'] = np.sqrt(rm.apt_pax_a * rm.apt_pax_b)

fuel = pd.read_parquet(f'{panel}/fuel_m_carrier.parquet')[['year', 'month', 'carrier', 'usd_per_gallon']]

d = (g.merge(cap[['year', 'month', 'mkt', 'carrier', 'seats', 'departures', 'load_factor']],
             on=['year', 'month', 'mkt', 'carrier'], how='left')
      .merge(rm[['year', 'month', 'mkt', 'endpoint_traffic']], on=['year', 'month', 'mkt'], how='left')
      .merge(fuel, on=['year', 'month', 'carrier'], how='left'))
# group-level counts used by the model
k = ['year', 'month', 'mkt', 'window']
d['n_carriers_group'] = d.groupby(k).carrier.transform('nunique')
d['inside_pax_group'] = d.groupby(k).pax.transform('sum')
d.to_parquet(out, index=False)

print('rows', len(d), '| route-months', d[['year', 'month', 'mkt']].drop_duplicates().shape[0],
      '| carriers', d.carrier.nunique())
print('share of rows with T-100 match:', round(d.seats.notna().mean(), 3),
      '| with fuel price:', round(d.usd_per_gallon.notna().mean(), 3),
      '| with market size:', round(d.endpoint_traffic.notna().mean(), 3))
big = d[d.groupby(['year', 'month', 'mkt', 'carrier']).pax.transform('sum') >= 300]
print('rows in carrier-route-months with >=300 sampled pax:', len(big))
print(big.groupby('window')[['mean_fare', 'load_factor']].mean().round(3).to_string())
