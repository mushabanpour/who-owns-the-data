"""Build market x carrier x period panels from the clean parquet files.

Usage:
  python pipeline/aggregate.py              # everything available
  python pipeline/aggregate.py --only db1b  # quarterly panel from DB1B only

Outputs (parquet, under results/panel/ when small enough, always under data/panel/):
  mc_q_<level>.parquet     market x ticketing carrier x quarter, itinerary type
                           'direct' (one coupon per direction) and 'all'
  mc_m_<level>.parquet     same, monthly, DB1C only (2025-07 onward)
  mc_m_pw_<level>.parquet  monthly x purchase-window group, DB1C only
  m_q_<level>.parquet      market x quarter totals: pax, HHI, carrier shares
  m_m_<level>.parquet      market x month totals, DB1C only
  <level> is 'ap' (nondirectional airport pair) or 'cp' (city-market pair).

Per cell statistics (passenger weighted unless noted):
  pax, n_rows, mean_fare, sd_fare, cv_fare, gini_fare, mean_log_fare,
  p10, p25, p50, p75, p90 (row quantiles), p90_p10, n_fare_points
  (distinct whole-dollar fares), fare_points_per_1k_pax, share_online_pax
  is not available; share_tk_change (ticket involved another carrier),
  mean_distance, mean_fare_net (DB1C), mean_tax (DB1C).
  sample = 'full' or 'sub25' (deterministic 25% itinerary subsample of DB1C,
  to mimic the 10% DB1B sampling rate when counting fare points).
  nfp_r100 / nfp_r300: distinct whole-dollar fares among the first 100 / 300
  sampled passengers in a fixed random order (rarefaction), comparable across
  sampling rates; valid only when the cell has at least that many passengers.
  carrier_def: 'tk' (DB1B TkCarrier / DB1C IssuingCarrier) or 'mk' (DB1C
  MktCarrier, the closer match to DB1B TkCarrier under code share).

Fare filters: 25 <= fare <= 3000 (tax inclusive, one-way market), bulk fares
dropped, passengers > 0. Nothing else; robustness variants live in analysis.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import duckdb

from config import (CLEAN_DB1B, CLEAN_DB1C, FARE_MAX, FARE_MIN, PANEL, RESULTS,
                    TMP)

THREADS = int(os.environ.get("IJIO_THREADS", "12"))
MEM = os.environ.get("IJIO_MEM", "40GB")
MAX_COMMIT_MB = 85


def _con():
    con = duckdb.connect()
    con.execute(f"PRAGMA threads={THREADS}")
    con.execute(f"PRAGMA memory_limit='{MEM}'")
    (TMP / "duckdb_tmp").mkdir(parents=True, exist_ok=True)
    con.execute(f"PRAGMA temp_directory='{TMP / 'duckdb_tmp'}'")
    return con


MARKET_EXPR = {
    "ap": "least(origin, dest) || '-' || greatest(origin, dest)",
    "cp": "CAST(least(origin_cmid, dest_cmid) AS VARCHAR) || '-' || CAST(greatest(origin_cmid, dest_cmid) AS VARCHAR)",
}

# base rows after fare filters, with the grouping keys attached
BASE_SQL = """
CREATE OR REPLACE TEMP TABLE base AS
SELECT
  source, year, quarter, month,
  {market} AS mkt,
  {carrier} AS carrier,
  CASE WHEN mkt_coupons = 1 THEN 'direct' ELSE 'connect' END AS itin,
  (hash(itin_id) % 4 = 0) AS in_sub25,
  hash(mkt_id * 7919 + 17) AS rkey,
  passengers AS pax, fare, fare_net, tax, distance, tk_change, purchase_window
FROM read_parquet([{files}])
WHERE fare >= {fmin} AND fare <= {fmax}
  AND passengers > 0
  AND (bulk_fare IS NOT TRUE)
  AND {carrier} IS NOT NULL AND origin IS NOT NULL AND dest IS NOT NULL
"""

CARRIER_EXPR = {"tk": "tk_carrier", "mk": "mk_carrier"}

# statistics for one grouping; {keys} are the group-by columns, {flt} a filter
STATS_SQL = """
WITH g AS (
  SELECT {keys}, pax, fare, fare_net, tax, distance, tk_change,
         sum(pax) OVER (PARTITION BY {keys} ORDER BY rkey ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cpax,
         sum(pax) OVER w AS cum_pax,
         sum(pax * fare) OVER w AS cum_fare,
         sum(pax) OVER p AS tot_pax,
         sum(pax * fare) OVER p AS tot_fare,
         sum(pax) OVER w - pax AS cum_pax_prev,
         sum(pax * fare) OVER w - pax * fare AS cum_fare_prev
  FROM base
  WHERE {flt}
  WINDOW w AS (PARTITION BY {keys} ORDER BY fare, fare_net ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
         p AS (PARTITION BY {keys})
)
SELECT {keys},
  sum(pax)                                        AS pax,
  count(*)                                        AS n_rows,
  sum(pax * fare) / sum(pax)                      AS mean_fare,
  sqrt(greatest(sum(pax * fare * fare) / sum(pax) - power(sum(pax * fare) / sum(pax), 2), 0)) AS sd_fare,
  1 - sum((cum_pax - coalesce(cum_pax_prev, 0)) / tot_pax
          * (cum_fare + coalesce(cum_fare_prev, 0)) / tot_fare) AS gini_fare,
  sum(pax * ln(fare)) / sum(pax)                  AS mean_log_fare,
  quantile_cont(fare, 0.10)                       AS p10,
  quantile_cont(fare, 0.25)                       AS p25,
  quantile_cont(fare, 0.50)                       AS p50,
  quantile_cont(fare, 0.75)                       AS p75,
  quantile_cont(fare, 0.90)                       AS p90,
  count(DISTINCT floor(fare))                     AS n_fare_points,
  count(DISTINCT CASE WHEN cpax <= 100 THEN floor(fare) END) AS nfp_r100,
  count(DISTINCT CASE WHEN cpax <= 300 THEN floor(fare) END) AS nfp_r300,
  sum(pax * tk_change::int) / sum(pax)            AS share_tk_change,
  sum(pax * distance) / sum(pax)                  AS mean_distance,
  sum(pax * fare_net) / sum(pax)                  AS mean_fare_net,
  sqrt(greatest(sum(pax * fare_net * fare_net) / sum(pax) - power(sum(pax * fare_net) / sum(pax), 2), 0)) AS sd_fare_net,
  quantile_cont(fare_net, 0.50)                   AS p50_net,
  sum(pax * tax) / sum(pax)                       AS mean_tax
FROM g
GROUP BY {keys}
"""

FINISH = """
SELECT *, sd_fare / mean_fare AS cv_fare, p90 / p10 AS p90_p10,
       n_fare_points / (pax / 1000.0) AS fare_points_per_1k_pax,
       CASE WHEN pax >= 100 THEN nfp_r100 END AS nfp_r100_valid,
       CASE WHEN pax >= 300 THEN nfp_r300 END AS nfp_r300_valid,
       sd_fare_net / mean_fare_net AS cv_fare_net
FROM ({inner})
"""


def _stats(con, keys: str, flt: str):
    inner = STATS_SQL.format(keys=keys, flt=flt)
    return FINISH.format(inner=inner)


def _market_totals(con, period_keys: str) -> str:
    # market x period totals across all carriers, from the direct+connect rows
    return f"""
    WITH c AS (
      SELECT {period_keys}, mkt, itin, carrier, sum(pax) AS pax
      FROM base GROUP BY {period_keys}, mkt, itin, carrier
    ), t AS (
      SELECT {period_keys}, mkt, itin, sum(pax) AS pax_total,
             sum(power(pax, 2)) / power(sum(pax), 2) AS hhi,
             count(*) AS n_carriers,
             sum((pax >= 0.05 * (SELECT sum(pax) FROM c c2
                   WHERE c2.mkt = c.mkt AND c2.itin = c.itin
                   AND {' AND '.join(f'c2.{k} = c.{k}' for k in period_keys.split(', '))}))::int) AS n_carriers_5pct,
             sum(CASE WHEN carrier = 'DL' THEN pax ELSE 0 END) / sum(pax) AS dl_share,
             sum(CASE WHEN carrier = 'AA' THEN pax ELSE 0 END) / sum(pax) AS aa_share,
             sum(CASE WHEN carrier = 'UA' THEN pax ELSE 0 END) / sum(pax) AS ua_share,
             sum(CASE WHEN carrier = 'WN' THEN pax ELSE 0 END) / sum(pax) AS wn_share,
             max(CASE WHEN carrier = 'DL' THEN 1 ELSE 0 END) AS dl_present,
             max(CASE WHEN carrier IN ('AA','UA','WN') THEN 1 ELSE 0 END) AS rival_present
      FROM c GROUP BY {period_keys}, mkt, itin
    )
    SELECT * FROM t
    """


def _write(con, sql: str, name: str, append_files: list[str]):
    out = PANEL / f"{name}.parquet"
    con.execute(f"COPY ({sql}) TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    append_files.append(str(out))
    n = con.execute(f"SELECT count(*) FROM read_parquet('{out}')").fetchone()[0]
    print(f"    {name}: {n:,} rows, {out.stat().st_size/1e6:.1f} MB")


def build_period(con, files: list[Path], level: str, tag: str, monthly: bool,
                 outputs: dict, cdef: str = "tk"):
    """Compute all panels for one period (one DB1B quarter, or DB1C month).
    cdef: 'tk' = ticketing/issuing carrier (both sources), 'mk' = marketing
    carrier (DB1C only; the likely match to DB1B's TkCarrier under code share)."""
    file_list = ",".join(f"'{f}'" for f in files)
    con.execute(BASE_SQL.format(market=MARKET_EXPR[level], carrier=CARRIER_EXPR[cdef],
                                files=file_list, fmin=FARE_MIN, fmax=FARE_MAX))
    level = f"{level}{cdef if cdef != 'tk' else ''}"
    n = con.execute("SELECT count(*), sum(pax) FROM base").fetchone()
    print(f"  [{tag} {level}] base rows {n[0]:,} pax {n[1]:,.0f}")
    pk = "source, year, quarter, month" if monthly else "source, year, quarter"
    # carrier x market panels, direct and all itineraries, full sample
    for itin_label, flt in (("direct", "itin = 'direct'"), ("all", "TRUE")):
        keys = f"{pk}, mkt, carrier"
        sql = _stats(con, keys, flt)
        sql = f"SELECT '{itin_label}' AS itin_type, 'full' AS sample, '{cdef}' AS carrier_def, * FROM ({sql})"
        _write(con, sql, f"tmp_mc_{tag}_{level}_{itin_label}_full", outputs["mc"])
        if monthly:  # DB1C: 25% subsample to mimic the 10% DB1B rate
            sql = _stats(con, keys, f"({flt}) AND in_sub25")
            sql = f"SELECT '{itin_label}' AS itin_type, 'sub25' AS sample, '{cdef}' AS carrier_def, * FROM ({sql})"
            _write(con, sql, f"tmp_mc_{tag}_{level}_{itin_label}_sub25", outputs["mc"])
    # purchase window breakdown (DB1C only)
    if monthly:
        keys = f"{pk}, mkt, carrier, purchase_window"
        sql = _stats(con, keys, "itin = 'direct' AND purchase_window IS NOT NULL")
        sql = f"SELECT 'direct' AS itin_type, 'full' AS sample, '{cdef}' AS carrier_def, * FROM ({sql})"
        _write(con, sql, f"tmp_mcpw_{tag}_{level}", outputs["mcpw"])
    # market totals
    _write(con, _market_totals(con, pk), f"tmp_m_{tag}_{level}", outputs["m"])
    con.execute("DROP TABLE base")


def combine(con, parts: list[str], final_name: str):
    if not parts:
        return
    out = PANEL / f"{final_name}.parquet"
    lst = ",".join(f"'{p}'" for p in parts)
    con.execute(f"COPY (SELECT * FROM read_parquet([{lst}], union_by_name=true)) "
                f"TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    for p in parts:
        Path(p).unlink(missing_ok=True)
    mb = out.stat().st_size / 1e6
    n = con.execute(f"SELECT count(*) FROM read_parquet('{out}')").fetchone()[0]
    dest = RESULTS / "panel"
    dest.mkdir(exist_ok=True)
    if mb <= MAX_COMMIT_MB:
        shutil.copy2(out, dest / out.name)
        where = "results/panel (committed)"
    else:
        where = "data/panel only (too big to commit)"
    print(f"[panel] {final_name}: {n:,} rows, {mb:.1f} MB -> {where}")
    return dict(name=final_name, rows=n, mb=round(mb, 1), where=where)


def main(argv):
    only = None
    if "--only" in argv:
        only = argv[argv.index("--only") + 1]
    levels = ["ap", "cp"]
    if "--level" in argv:
        levels = [argv[argv.index("--level") + 1]]
    t0 = time.time()
    con = _con()
    db1b_files = sorted(CLEAN_DB1B.glob("market_*.parquet"))
    db1c_files = sorted(CLEAN_DB1C.glob("market_*.parquet"))
    print(f"db1b quarters: {len(db1b_files)}   db1c months: {len(db1c_files)}")
    report = []
    for level in levels:
        outq = {"mc": [], "mcpw": [], "m": []}
        outm = {"mc": [], "mcpw": [], "m": []}
        outm_mk = {"mc": [], "mcpw": [], "m": []}
        if only in (None, "db1b"):
            for f in db1b_files:
                build_period(con, [f], level, f.stem.replace("market_", "q"), False, outq)
        if only in (None, "db1c"):
            # monthly panels, one file per month; issuing carrier and marketing carrier
            for f in db1c_files:
                build_period(con, [f], level, f.stem.replace("market_", "m"), True, outm)
                build_period(con, [f], level, f.stem.replace("market_", "m"), True, outm_mk, cdef="mk")
            # quarterly panels from DB1C: pool the months of each quarter
            byq: dict[str, list[Path]] = {}
            for f in db1c_files:
                ym = f.stem.replace("market_", "")
                y, m = int(ym[:4]), int(ym[4:])
                byq.setdefault(f"{y}_{(m - 1) // 3 + 1}", []).append(f)
            for qtag, fl in sorted(byq.items()):
                build_period(con, fl, level, f"q{qtag}c", False, outq)
        for lab in ("direct", "all"):
            report.append(combine(con, [p for p in outq["mc"] if f"_{lab}_" in p],
                                  f"mc_q_{level}_{lab}"))
            report.append(combine(con, [p for p in outm["mc"] if f"_{lab}_" in p],
                                  f"mc_m_{level}_{lab}"))
        report.append(combine(con, outq["m"], f"m_q_{level}"))
        report.append(combine(con, outm["mcpw"], f"mc_m_pw_{level}"))
        report.append(combine(con, outm["m"], f"m_m_{level}"))
        for lab in ("direct", "all"):
            report.append(combine(con, [p for p in outm_mk["mc"] if f"_{lab}_" in p],
                                  f"mc_m_{level}mk_{lab}"))
        report.append(combine(con, outm_mk["mcpw"], f"mc_m_pw_{level}mk"))
        report.append(combine(con, outm_mk["m"], f"m_m_{level}mk"))
    con.close()
    (RESULTS / "panel").mkdir(exist_ok=True)
    with open(RESULTS / "panel" / "panel_report.json", "w") as f:
        json.dump(dict(built_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                       db1b_quarters=[p.stem for p in db1b_files],
                       db1c_months=[p.stem for p in db1c_files],
                       fare_min=FARE_MIN, fare_max=FARE_MAX,
                       panels=[r for r in report if r],
                       seconds=round(time.time() - t0)), f, indent=1)
    print(f"done in {time.time()-t0:,.0f}s")


if __name__ == "__main__":
    main(sys.argv)
