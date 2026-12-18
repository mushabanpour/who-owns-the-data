"""Two-type anonymous menu (Lemma 1 with K = 2) fitted to each carrier-route-month.

Rungs: an advance ticket (bought 22 or more days ahead) and a late ticket (21 days or
fewer). In a separating menu, late buyers are the high type, so pi_H is the late share
of passengers. With cost q^2/2 (the scale of q is a free normalization), the menu is
    q_L = theta_L - D rho,  q_H = theta_H,  D = theta_H - theta_L,  rho = pi_H / pi_L,
    t_L = theta_L q_L,      t_H = theta_H^2 - D q_L.
Given the two observed mean net fares (t_L, t_H) and pi_H, (theta_L, theta_H) solve these
two equations. Form 41 fuel cost per passenger is used to check margins.

Outputs: the information rent of the high type (D q_L), fares under a personal signal
(theta_k^2), the comparison externality dt_k/dpi_H, the learning-curve parameter kappa
(prior strength of a Beta prior on the late share) and Shapley shares (Theorem 1,
Proposition 4, Remark 1) with g(n) = n / (n + kappa). The cells with a late fare at or below
the advance fare, which the menu cannot fit, are tabulated by carrier.

Usage: python -I menu_model.py <est_groups.parquet> <repo>/results/panel <out_dir>
"""
import json
import sys
from itertools import permutations

import numpy as np
import pandas as pd
from scipy.special import comb
from scipy.stats import binom

EST, PANEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]

d = pd.read_parquet(EST)
d = d[d.mean_fare_net.gt(0)].copy()
d['ym'] = d.year * 100 + d.month
d['rung'] = np.where(d.window == 3, 'late', 'adv')
d['fx'] = d.mean_fare_net * d.pax
k = ['ym', 'mkt', 'carrier']
g = d.groupby(k + ['rung']).agg(pax=('pax', 'sum'), fx=('fx', 'sum')).unstack('rung')
g.columns = [f'{a}_{b}' for a, b in g.columns]
g = g.dropna().reset_index()
g['t_L'] = g.fx_adv / g.pax_adv
g['t_H'] = g.fx_late / g.pax_late
g['pax'] = g.pax_adv + g.pax_late
g['pi_H'] = g.pax_late / g.pax
g = g[(g.pax >= 300) & (g.pax_adv >= 20) & (g.pax_late >= 20)].copy()
first = dict(cells=len(g), share_late_above_advance=float((g.t_H > g.t_L).mean()))

# cells the menu cannot fit (late fare at or below the advance fare), by carrier
g['unfitted'] = g.t_H <= g.t_L
drop = g.groupby('carrier').agg(cells=('unfitted', 'size'), unfitted=('unfitted', 'sum'))
drop['share_of_unfitted'] = drop.unfitted / drop.unfitted.sum()
drop['share_of_carrier_cells'] = drop.unfitted / drop.cells
drop = drop.sort_values('unfitted', ascending=False)
first['cells_unfitted'] = int(g.unfitted.sum())
first['unfitted_share_of_passengers'] = float(g.pax[g.unfitted].sum() / g.pax.sum())

# fuel cost per passenger (as in demand_cost.py)
cap = pd.read_parquet(f'{PANEL}/cap_m_apmk.parquet')
fuel = pd.read_parquet(f'{PANEL}/fuel_m_carrier.parquet')
dist = pd.read_parquet(f'{PANEL}/mc_m_apmk_direct.parquet', columns=['mkt', 'mean_distance', 'pax'])
dist = dist.groupby('mkt').apply(lambda x: np.average(x.mean_distance, weights=x.pax)).rename('distance')
cap = cap.join(dist, on='mkt')
cap = cap[cap.seats > 0].copy()
cap['rpm'] = cap.passengers * (1 - (cap.seats_regional.fillna(0) / cap.seats).clip(0, 1)) * cap.distance
rpm = cap.groupby(['year', 'month', 'carrier']).rpm.sum().rename('rpm')
fuel = fuel.join(rpm, on=['year', 'month', 'carrier'])
fuel['gal_per_rpm'] = fuel.gallons / fuel.rpm
fuel = fuel[(fuel.gal_per_rpm > 0.005) & (fuel.gal_per_rpm < 0.05)]
fuel['ym'] = fuel.year * 100 + fuel.month
g = g.join(dist, on='mkt')
g = g.merge(fuel[['ym', 'carrier', 'usd_per_gallon', 'gal_per_rpm']], on=['ym', 'carrier'], how='left')
g['c0'] = g.usd_per_gallon * g.gal_per_rpm * g.distance

# ---- fit theta_L, theta_H by bisection on theta_L (vectorized)
m = g[g.t_H > g.t_L].copy()
tL, tH, rho = m.t_L.to_numpy(), m.t_H.to_numpy(), (m.pi_H / (1 - m.pi_H)).to_numpy()


def excess(x):
    D = (x - tL / x) / rho
    return (x + D) ** 2 - D * tL / x - tH


lo = np.sqrt(tL) * (1 + 1e-12)
hi = np.sqrt(tH) * 10
assert np.all(excess(lo) < 0) and np.all(excess(hi) > 0)
for _ in range(200):
    mid = 0.5 * (lo + hi)
    pos = excess(mid) > 0
    hi = np.where(pos, mid, hi)
    lo = np.where(pos, lo, mid)
x = 0.5 * (lo + hi)
m['theta_L'] = x
m['D'] = (x - tL / x) / rho
m['theta_H'] = x + m.D
m['q_L'] = tL / x
m['rent_H'] = m.D * m.q_L                                   # information rent of a late buyer, $
m['fare_personal_L'] = m.theta_L ** 2                       # fares under a personal (type-revealing) signal
m['fare_personal_H'] = m.theta_H ** 2
m['margin_L'] = m.t_L - m.c0 - m.q_L ** 2 / 2
m['margin_H'] = m.t_H - m.c0 - m.theta_H ** 2 / 2
piL = 1 - m.pi_H
m['dtH_dpp'] = m.D ** 2 / piL ** 2 / 100                    # $ per percentage point of late share
m['dtL_dpp'] = -m.theta_L * m.D / piL ** 2 / 100
m['cs_per_traveller'] = m.pi_H * m.rent_H                    # consumer surplus per traveller under the menu
max_err = float(np.max(np.abs(excess(x)) / tH))


def wavg(col, df=m):
    return float(np.average(df[col], weights=df.pax))


summary = {
    **first,
    'cells_fitted': int(len(m)), 'max_relative_fit_error': max_err,
    'mean_fare_advance': wavg('t_L'), 'mean_fare_late': wavg('t_H'), 'mean_late_share': wavg('pi_H'),
    'fuel_cost_per_pax': float(np.average(m.c0.dropna(), weights=m.pax[m.c0.notna()])),
    'cells_with_fuel_cost': int(m.c0.notna().sum()),
    'share_margin_L_negative': float((m.margin_L[m.c0.notna()] < 0).mean()),
    'share_margin_H_negative': float((m.margin_H[m.c0.notna()] < 0).mean()),
    'rent_H': wavg('rent_H'), 'rent_H_share_of_late_fare': float(np.average(m.rent_H / m.t_H, weights=m.pax)),
    'fare_personal_L': wavg('fare_personal_L'), 'fare_personal_H': wavg('fare_personal_H'),
    'dtH_per_pp_late_share': wavg('dtH_dpp'), 'dtL_per_pp_late_share': wavg('dtL_dpp'),
    'cs_per_traveller_menu': wavg('cs_per_traveller'),
}

# ---- learning curve: Beta prior on the late share; kappa = prior strength (a + b)
def kappa_from(v, mu):
    return mu * (1 - mu) / v - 1


def loo_mean(df, keys=None):
    """Mean late share of the other cells in the same group, leaving the cell itself out.
    NaN for groups of one."""
    if keys is None:
        return (df.pi_H.sum() - df.pi_H) / (len(df) - 1)
    else:
        grp = df.groupby(keys).pi_H
        tot, cnt = grp.transform('sum'), grp.transform('size')
    return ((tot - df.pi_H) / (cnt - 1)).where(cnt > 1)


mu = m.pi_H.mean()
m['dclass'] = pd.qcut(m.distance, 3, labels=False)
kap_raw = kappa_from((m.pi_H - loo_mean(m)).var(), mu)
kap_cond = kappa_from((m.pi_H - loo_mean(m, ['carrier', 'ym', 'dclass'])).var(), mu)
kap_hist = kappa_from((m.pi_H - loo_mean(m, ['carrier', 'mkt'])).var(), mu)   # seller knows its route's history


def curve(n, kappa):
    return n / (n + kappa)


def seller_share(N, kappa, J=1):
    """Sellers' joint Shapley share when any of J sellers can produce the N records (Theorem 1).

    E g(B_J) / g(N), where B_J is the number of buyers ahead of the first seller in a random
    ordering. By additivity of the Shapley value this is also the share in a larger market
    priced in groups of N buyers when a coalition's value is the sum over groups of g(number
    of the group's buyers in the coalition).
    """
    b = np.arange(N + 1)
    pmf = comb(N + J - b - 1, J - 1) / comb(N + J, J)
    return float(pmf @ curve(b, kappa) / curve(N, kappa))


def seller_share_spread(N, z, kappa, J=1):
    """Sellers' joint share in the game of Proposition 4: N buyers priced in G = N / z groups,
    with a coalition's records spread evenly across groups, Phi_G(n) = G g(n / G)."""
    b = np.arange(N + 1)
    pmf = comb(N + J - b - 1, J - 1) / comb(N + J, J)
    return float(pmf @ curve(b * z / N, kappa) / curve(z, kappa))


def seller_share_separate(sizes, kappa, nodes=400):
    """Sellers' joint Shapley share when each record needs its buyer and her own seller (Remark 1).

    sizes[j] is the number of buyers of seller j. Give every participant an independent uniform
    arrival time. A seller that arrives at time t finds each of its own buyers present with
    probability t, and finds the records of every other seller that is present, each of whose
    buyers is present with probability t. Its marginal contribution is g(A + O) - g(A), with O
    its own buyers present and A the records already active. The expectation is taken exactly
    over the binomial counts and by Gauss-Legendre quadrature over t.
    """
    sizes = [int(z) for z in sizes if z > 0]
    N, J = sum(sizes), len(sizes)
    t, wt = np.polynomial.legendre.leggauss(nodes)
    t, wt = 0.5 * (t + 1), 0.5 * wt
    n = np.arange(N + 1)
    gval = curve(n, kappa)
    total = 0.0
    for tt, ww in zip(t, wt):
        cache = {}

        def expected(k):
            if k not in cache:
                cache[k] = float(binom.pmf(n[:k + 1], k, tt) @ gval[:k + 1])
            return cache[k]

        for j in range(J):
            others = [sizes[l] for l in range(J) if l != j]
            for mask in range(2 ** len(others)):
                present = [others[i] for i in range(len(others)) if mask >> i & 1]
                prob = tt ** len(present) * (1 - tt) ** (len(others) - len(present))
                active = sum(present)
                total += ww * prob * (expected(active + sizes[j]) - expected(active))
    return float(total / curve(N, kappa))


def split(N, J):
    """N buyers divided as evenly as possible among J sellers."""
    return [N // J + (1 if i < N % J else 0) for i in range(J)]


# buyers per carrier-route-month (actual travellers = sampled / 0.4) and carriers per route-month
m['N'] = (m.pax / 0.4).round().astype(int)
J_rm = m.groupby(['ym', 'mkt']).carrier.transform('size')
N_rm = m.groupby(['ym', 'mkt']).N.transform('sum')
Nmed, Nrm_med = int(m.N.median()), int(N_rm.median())
Jmed = int(J_rm.median())
shares = {}
for lab, kap in [('kappa_raw', kap_raw), ('kappa_given_carrier_month_distance', kap_cond),
                 ('kappa_given_route_history', kap_hist)]:
    sizes = [Nrm_med, Nmed, 1000, 100, int(round(kap)), 10, 1]
    shares[lab] = {
        'kappa': float(kap),
        'one_seller_median_carrier_route_month': seller_share(Nmed, kap),
        'J_sellers_median_route_month': seller_share(Nrm_med, kap, J=Jmed),
        'separate_holdings_median_route_month': seller_share_separate(split(Nrm_med, Jmed), kap),
        'by_group_size_one_seller': {str(s): seller_share(s, kap) for s in sizes},
        'by_group_size_three_sellers': {str(s): seller_share(s, kap, J=3) for s in sizes},
        'by_group_size_one_seller_records_spread_evenly': {str(s): seller_share_spread(Nrm_med, s, kap)
                                                           for s in sizes if s <= Nrm_med},
        'by_group_size_three_sellers_records_spread_evenly': {str(s): seller_share_spread(Nrm_med, s, kap, J=3)
                                                              for s in sizes if s <= Nrm_med},
        'by_group_size_three_sellers_separate': {str(s): seller_share_separate(split(s, 3), kap)
                                                 for s in sizes},
        'by_group_size_two_sellers_separate': {str(s): seller_share_separate(split(s, 2), kap)
                                               for s in sizes},
    }
# the closed forms against enumeration of all orderings in a small game (2 sellers, 3 buyers each)
check = {}
for lab, own in [('pooled', None), ('separate', [0, 0, 0, 1, 1, 1])]:
    sellers, buyers, tot, cnt = [6, 7], range(6), 0.0, 0
    for order in permutations(range(8)):
        seen, prev = set(), 0.0
        for p in order:
            seen.add(p)
            if own is None:
                act = sum(i in seen for i in buyers) if seen & set(sellers) else 0
            else:
                act = sum(i in seen and sellers[own[i]] in seen for i in buyers)
            cur = curve(act, 0.1)
            if p in sellers:
                tot += cur - prev
            prev = cur
        cnt += 1
    check[f'{lab}_enumeration'] = tot / cnt / curve(6, 0.1)
check['pooled_formula'] = seller_share(6, 0.1, J=2)
check['separate_formula'] = seller_share_separate([3, 3], 0.1)
check['one_seller_formula'] = seller_share(6, 0.1)
assert abs(check['pooled_enumeration'] - check['pooled_formula']) < 1e-9
assert abs(check['separate_enumeration'] - check['separate_formula']) < 1e-9
summary['shapley_small_game_check'] = check
summary['median_buyers_carrier_route_month'] = Nmed
summary['median_buyers_route_month'] = Nrm_med
summary['median_carriers_per_route_month'] = Jmed
summary['shapley'] = shares

car = (m[m.carrier.isin(['DL', 'AA', 'UA', 'WN', 'AS', 'B6', 'F9', 'NK', 'G4'])]
       .groupby('carrier').apply(lambda x: pd.Series({
           'cells': len(x), 'fare_adv': np.average(x.t_L, weights=x.pax), 'fare_late': np.average(x.t_H, weights=x.pax),
           'late_share': np.average(x.pi_H, weights=x.pax), 'rent_H': np.average(x.rent_H, weights=x.pax),
           'fare_personal_H': np.average(x.fare_personal_H, weights=x.pax),
           'dtH_per_pp': np.average(x.dtH_dpp, weights=x.pax),
           'neg_margin_L': (x.margin_L[x.c0.notna()] < 0).mean(),
           'neg_margin_H': (x.margin_H[x.c0.notna()] < 0).mean()})))
print(json.dumps(summary, indent=1, default=float))
print('\nBy carrier (passenger-weighted):\n', car.round(2).to_string())
with open(f'{OUT}/menu_model.json', 'w') as fh:
    json.dump(summary, fh, indent=1, default=float)
car.to_csv(f'{OUT}/menu_model_by_carrier.csv')
drop.to_csv(f'{OUT}/unfitted_cells_by_carrier.csv')
m.to_parquet(f'{OUT}/menu_model_cells.parquet', index=False)
