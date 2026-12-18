"""Robustness of Section 3 (Section 3.8 and Appendix Table 6).

(a) Three rungs: the menu of Lemma 1 with K = 3 (windows 91+, 22-90, <=21 days as rungs),
    fitted where fares rise across the three windows. Both the two-rung and the three-rung
    fit are exactly identified. To see what their agreement can show, both are fitted again
    with the middle window's fare replaced by a uniform draw between the other two fares.
(b) Cost: margin check with fuel + $20 per passenger and with twice the fuel cost.
(c) Market size: demand slopes with market size fixed within carrier-route (log q on p).
(d) Learning curve: exact Bayes risk for rho = pi_H/pi_L under the beta prior, against
    g(n) = n/(n + kappa), and the Shapley shares from each, at the three values of kappa
    estimated in menu_model.py (read from <out_dir>/menu_model.json).

Usage: python -I robustness.py <est_groups.parquet> <menu_model_cells.parquet> <out_dir>
"""
import json
import sys

import numpy as np
import pandas as pd
import pyfixest as pf
from scipy.optimize import fsolve
from scipy.stats import betabinom

EST, CELLS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
out = {}

# ---------------------------------------------------------------- (a) three rungs
d = pd.read_parquet(EST)
d = d[d.mean_fare_net.gt(0)].copy()
d['ym'] = d.year * 100 + d.month
d['fx'] = d.mean_fare_net * d.pax
k = ['ym', 'mkt', 'carrier']
g = d.groupby(k + ['window']).agg(pax=('pax', 'sum'), fx=('fx', 'sum')).unstack('window')
g.columns = [f'{a}{b}' for a, b in g.columns]
g = g.dropna().reset_index()
for w in (1, 2, 3):
    g[f't{w}'] = g[f'fx{w}'] / g[f'pax{w}']
g['N'] = g.pax1 + g.pax2 + g.pax3
g = g[(g.N >= 300) & (g[['pax1', 'pax2', 'pax3']].min(axis=1) >= 20)].copy()
mono = (g.t1 < g.t2) & (g.t2 < g.t3)
out['three_rungs_cells'] = int(len(g))
out['three_rungs_share_monotone'] = float(mono.mean())
out['three_rungs_share_t1_above_t2'] = float((g.t1 > g.t2).mean())
h = g[mono].copy()
pi = h[['pax1', 'pax2', 'pax3']].to_numpy() / h.N.to_numpy()[:, None]
t = h[['t1', 't2', 't3']].to_numpy()
rho1 = (pi[:, 1] + pi[:, 2]) / pi[:, 0]
rho2 = pi[:, 2] / pi[:, 1]


def fit_three(t, rho1, rho2):
    """Three-rung menu fitted cell by cell; returns the valuations and a flag for a valid fit."""
    def eqs(th, i):
        a, b, c = th
        D1, D2 = b - a, c - b
        q1, q2 = a - D1 * rho1[i], b - D2 * rho2[i]
        return [a * q1 - t[i, 0], b * q2 - D1 * q1 - t[i, 1], c * c - D1 * q1 - D2 * q2 - t[i, 2]]

    sol, ok = np.full((len(t), 3), np.nan), np.zeros(len(t), bool)
    for i in range(len(t)):
        x0 = np.sqrt(t[i]) * np.array([1.05, 1.1, 1.15])
        th, info, ier, _ = fsolve(eqs, x0, args=(i,), full_output=True)
        D1, D2 = th[1] - th[0], th[2] - th[1]
        q1, q2 = th[0] - D1 * rho1[i], th[1] - D2 * rho2[i]
        good = ier == 1 and np.max(np.abs(eqs(th, i)) / t[i]) < 1e-8 and D1 > 0 and D2 > 0 and 0 < q1 < q2 < th[2]
        if good:
            sol[i], ok[i] = th, True
    return sol, ok


def rent_top_three(sol, rho1, rho2):
    D1, D2 = sol[:, 1] - sol[:, 0], sol[:, 2] - sol[:, 1]
    return D1 * (sol[:, 0] - D1 * rho1) + D2 * (sol[:, 1] - D2 * rho2)


def rent_two(tL, tH, pi_H):
    """Late buyer's rent in the two-rung menu (as in menu_model.py)."""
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


sol, ok = fit_three(t, rho1, rho2)

# the same two fits with the middle fare replaced by a uniform draw between the outer fares
rng = np.random.default_rng(0)
t_pl = t.copy()
t_pl[:, 1] = t[:, 0] + rng.uniform(size=len(t)) * (t[:, 2] - t[:, 0])
sol_pl, ok_pl = fit_three(t_pl, rho1, rho2)
adv_pl = (pi[:, 0] * t_pl[:, 0] + pi[:, 1] * t_pl[:, 1]) / (pi[:, 0] + pi[:, 1])
two_pl = rent_two(adv_pl[ok_pl], t_pl[ok_pl, 2], pi[ok_pl, 2])
three_pl = rent_top_three(sol_pl[ok_pl], rho1[ok_pl], rho2[ok_pl])
w_pl = h.N.to_numpy()[ok_pl]
out['random_middle_fare'] = {
    'cells_fitted': int(ok_pl.sum()),
    'rent_two_rungs': float(np.average(two_pl, weights=w_pl)),
    'rent_three_rungs': float(np.average(three_pl, weights=w_pl)),
    'correlation': float(np.corrcoef(two_pl, three_pl)[0, 1]),
}
h = h[ok].copy()
sol = sol[ok]
r1, r2 = rho1[ok], rho2[ok]
D1, D2 = sol[:, 1] - sol[:, 0], sol[:, 2] - sol[:, 1]
q1, q2 = sol[:, 0] - D1 * r1, sol[:, 1] - D2 * r2
h['rent_top'] = D1 * q1 + D2 * q2          # information rent of the latest buyers
h['rent_mid'] = D1 * q1
h['fare_personal_top'] = sol[:, 2] ** 2
w = h.N
out['three_rungs_fitted'] = int(len(h))
out['three_rungs_rent_late'] = float(np.average(h.rent_top, weights=w))
out['three_rungs_rent_late_share_of_fare'] = float(np.average(h.rent_top / h.t3, weights=w))
out['three_rungs_rent_middle'] = float(np.average(h.rent_mid, weights=w))
out['three_rungs_fares'] = [float(np.average(h[c], weights=w)) for c in ('t1', 't2', 't3')]
# two-rung results on the same cells, for comparison
m = pd.read_parquet(CELLS)
mm = h[k].merge(m, on=k)
out['two_rungs_same_cells_rent_late'] = float(np.average(mm.rent_H, weights=mm.pax))
out['two_rungs_same_cells_rent_share'] = float(np.average(mm.rent_H / mm.t_H, weights=mm.pax))

# ---------------------------------------------------------------- (b) cost
mc = m.dropna(subset=['c0']).copy()
for lab, cost in [('fuel', mc.c0), ('fuel_plus_20', mc.c0 + 20), ('twice_fuel', 2 * mc.c0)]:
    negL = (mc.t_L - cost - mc.q_L ** 2 / 2) < 0
    negH = (mc.t_H - cost - mc.theta_H ** 2 / 2) < 0
    maj = mc.carrier.isin(['DL', 'AA', 'UA', 'WN'])
    out[f'margin_fail_{lab}'] = {'all_advance': float(negL.mean()), 'all_late': float(negH.mean()),
                                 'DL_AA_UA_WN_advance': float(negL[maj].mean()),
                                 'DL_AA_UA_WN_late': float(negH[maj].mean())}

# ---------------------------------------------------------------- (c) market size
e = d.copy()
e['jrm_pax'] = e.groupby(['ym', 'mkt', 'carrier']).pax.transform('sum')
e = e[(e.jrm_pax >= 300) & (e.pax >= 20) & e.endpoint_traffic.gt(0)].copy()
e['p'] = e.mean_fare_net / 100
e['a'], e['b'] = e.mkt.str.split('-').str[0], e.mkt.str.split('-').str[1]
key = ['ym', 'carrier', 'window']
tot = e.groupby(key).p.agg(S='sum', N='size')
ep = pd.concat([e[key + ['a', 'p']].rename(columns={'a': 'apt'}), e[key + ['b', 'p']].rename(columns={'b': 'apt'})])
ept = ep.groupby(key + ['apt']).p.agg(['sum', 'size'])
e = e.join(tot, on=key).join(ept.rename(columns={'sum': 'SA', 'size': 'NA'}), on=key + ['a']) \
     .join(ept.rename(columns={'sum': 'SB', 'size': 'NB'}), on=key + ['b'])
nf = e.N - e.NA - e.NB + 1
e['hf'] = (e.S - e.SA - e.SB + e.p) / nf.where(nf > 0)
e = e.dropna(subset=['hf'])
e['logq'] = np.log(e.pax)
e['logs'] = np.log((e.pax / 0.4) / (e.endpoint_traffic / 3))
res_c = {}
for wv, lab in zip((1, 2, 3), ('91+', '22-90', '<=21')):
    x = e[e.window == wv]
    r0 = pf.feols('logs ~ 1 | mkt^carrier + ym | p ~ hf', data=x, vcov={'CRV1': 'mkt'})
    r1 = pf.feols('logq ~ 1 | mkt^carrier + ym | p ~ hf', data=x, vcov={'CRV1': 'mkt'})
    res_c[lab] = {'base': [-r0.coef()['p'], r0.se()['p']], 'fixed_market_size': [-r1.coef()['p'], r1.se()['p']]}
out['market_size'] = res_c

# ---------------------------------------------------------------- (d) exact learning curve
mu = float(m.pi_H.mean())


def bayes_risk_rho(n, kappa):
    """E_x[Var(rho | x)] for rho = p/(1-p), p ~ Beta(mu kappa, (1-mu) kappa), x ~ Bin(n, p)."""
    a, b = mu * kappa, (1 - mu) * kappa
    x = np.arange(n + 1)
    pmf = betabinom.pmf(x, n, a, b)
    A, B = a + x, b + n - x
    m1 = A / (B - 1)
    m2 = A * (A + 1) / ((B - 1) * (B - 2))
    return float(np.sum(pmf * (m2 - m1 ** 2)))


def shares_exact(N, kappa, ns=None):
    ns = np.arange(N + 1) if ns is None else ns
    R0 = bayes_risk_rho(0, kappa)
    phi = np.array([R0 - bayes_risk_rho(int(n), kappa) for n in ns])
    return float(np.mean(phi / phi[-1]))


def shares_approx(N, kappa):
    n = np.arange(N + 1)
    return float(np.mean((n / (n + kappa)) / (N / (N + kappa))))


res_d = {}
with open(f'{OUT}/menu_model.json') as fh:
    kappas = [v['kappa'] for v in json.load(fh)['shapley'].values()]
for kappa in kappas:
    res_d[str(int(round(kappa)))] = {str(N): {'exact': shares_exact(N, kappa), 'approx': shares_approx(N, kappa)}
                         for N in (1, 10, 100, 1000)}
out['learning_curve_one_seller_share'] = res_d

print(json.dumps(out, indent=1, default=float))
with open(f'{OUT}/robustness.json', 'w') as fh:
    json.dump(out, fh, indent=1, default=float)
