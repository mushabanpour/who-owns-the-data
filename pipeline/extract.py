"""Convert raw DB1B / DB1C Market zips into clean parquet files with ONE common
schema, one file per quarter (DB1B) or month (DB1C).

Usage:
  python pipeline/extract.py db1b            # every raw quarter not yet converted
  python pipeline/extract.py db1b 2024_1
  python pipeline/extract.py db1c            # every raw month not yet converted
  python pipeline/extract.py db1c 202507

Common schema (parquet):
  source, year, quarter, month, sch_year, sch_month,
  itin_id, mkt_id, mkt_coupons,
  origin, dest, origin_cmid, dest_cmid, origin_state, dest_state,
  rp_carrier, tk_carrier, mk_carrier, op_carrier, tk_change, op_change,
  passengers, fare, fare_net, tax, bulk_fare,
  distance, nonstop_miles, mkt_geo_type, itin_geo_type,
  purchase_window, dwell_time, nonstop_flag, legacy_break

Fare definitions (both tax inclusive, so they are comparable across sources):
  fare     = DB1B MktFare (prorated market fare, includes taxes and fees per BTS)
           = DB1C MktAmount (gross funds collected for the market)
  fare_net = DB1C MktAmount - MktTax (NULL in DB1B)
  Sources: the BTS DB1B Market field descriptions and the DB1C Market record
  layout (DB1C_Description_for_Market.pdf on bts.gov).

Carriers:
  tk_carrier = DB1B TkCarrier (ticketing) = DB1C IssuingCarrier
  mk_carrier = DB1C MktCarrier (marketing); NULL in DB1B
  op_carrier = operating carrier in both

DB1C zips contain a ready parquet file next to a nested zip with .asc/.csv
copies of the same data; only the parquet member is extracted.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import duckdb

from config import (CLEAN_DB1B, CLEAN_DB1C, DB1C_MARKET_FILES, RAW_DB1B,
                    RAW_DB1C, RESULTS, TMP, db1b_quarters)

THREADS = int(os.environ.get("IJIO_THREADS", "12"))
MEM = os.environ.get("IJIO_MEM", "40GB")


def _con():
    con = duckdb.connect()
    con.execute(f"PRAGMA threads={THREADS}")
    con.execute(f"PRAGMA memory_limit='{MEM}'")
    (TMP / "duckdb_tmp").mkdir(parents=True, exist_ok=True)
    con.execute(f"PRAGMA temp_directory='{TMP / 'duckdb_tmp'}'")
    return con


def _count_lines(path: Path) -> int:
    r = subprocess.run(["wc", "-l", str(path)], capture_output=True, text=True)
    return int(r.stdout.split()[0])


def _log_manifest(src: str, rec: dict):
    rec["written_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (RESULTS / "manifests").mkdir(exist_ok=True)
    with open(RESULTS / "manifests" / f"{src}_extract.jsonl", "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def _summary(con, path: Path) -> dict:
    q = con.execute(f"""
        SELECT count(*), sum(passengers), round(avg(fare),2), round(quantile_cont(fare,0.5),2),
               sum((fare < 25)::int), sum((mkt_coupons = 1)::int),
               count(DISTINCT least(origin,dest) || greatest(origin,dest)),
               count(DISTINCT tk_carrier)
        FROM read_parquet('{path}')""").fetchone()
    return dict(parquet_rows=q[0], passengers=q[1], mean_fare=q[2], median_fare=q[3],
                rows_fare_lt25=q[4], rows_direct=q[5], n_markets=q[6], n_carriers=q[7])


# --------------------------------------------------------------------------- #
# DB1B (csv inside zip)
# --------------------------------------------------------------------------- #
DB1B_SELECT = """
SELECT
  'db1b'                              AS source,
  CAST(Year AS INTEGER)               AS year,
  CAST(Quarter AS SMALLINT)           AS quarter,
  CAST(NULL AS SMALLINT)              AS month,
  CAST(NULL AS INTEGER)               AS sch_year,
  CAST(NULL AS SMALLINT)              AS sch_month,
  CAST(ItinID AS BIGINT)              AS itin_id,
  CAST(MktID AS BIGINT)               AS mkt_id,
  CAST(MktCoupons AS SMALLINT)        AS mkt_coupons,
  Origin                              AS origin,
  Dest                                AS dest,
  CAST(OriginCityMarketID AS INTEGER) AS origin_cmid,
  CAST(DestCityMarketID AS INTEGER)   AS dest_cmid,
  OriginState                         AS origin_state,
  DestState                           AS dest_state,
  RPCarrier                           AS rp_carrier,
  TkCarrier                           AS tk_carrier,
  CAST(NULL AS VARCHAR)               AS mk_carrier,
  OpCarrier                           AS op_carrier,
  CAST(TkCarrierChange AS DOUBLE) > 0 AS tk_change,
  CAST(OpCarrierChange AS DOUBLE) > 0 AS op_change,
  CAST(Passengers AS DOUBLE)          AS passengers,
  CAST(MktFare AS DOUBLE)             AS fare,
  CAST(NULL AS DOUBLE)                AS fare_net,
  CAST(NULL AS DOUBLE)                AS tax,
  CAST(BulkFare AS DOUBLE) > 0        AS bulk_fare,
  CAST(MktDistance AS DOUBLE)         AS distance,
  CAST(NonStopMiles AS DOUBLE)        AS nonstop_miles,
  CAST(MktGeoType AS SMALLINT)        AS mkt_geo_type,
  CAST(ItinGeoType AS SMALLINT)       AS itin_geo_type,
  CAST(NULL AS VARCHAR)               AS purchase_window,
  CAST(NULL AS INTEGER)               AS dwell_time,
  CAST(NULL AS BOOLEAN)               AS nonstop_flag,
  CAST(NULL AS BOOLEAN)               AS legacy_break
FROM read_csv('{csv}', header=true, null_padding=true, sample_size=200000,
              all_varchar=true)
WHERE OriginCountry = 'US' AND DestCountry = 'US'
"""


def extract_db1b(tag: str, keep_tmp: bool = False) -> bool:
    zpath = RAW_DB1B / f"Origin_and_Destination_Survey_DB1BMarket_{tag}.zip"
    out = CLEAN_DB1B / f"market_{tag}.parquet"
    if out.exists():
        print(f"[skip] {out.name} exists")
        return True
    if not zpath.exists():
        print(f"[miss] {zpath.name} not downloaded")
        return False
    t0 = time.time()
    work = TMP / f"db1b_{tag}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    subprocess.run(["unzip", "-q", "-o", str(zpath), "-d", str(work)], check=True)
    csvs = sorted(work.glob("*.csv"))
    if len(csvs) != 1:
        print(f"[FAIL] {tag}: expected one csv, found {csvs}")
        return False
    csv = csvs[0]
    n_lines = _count_lines(csv) - 1
    con = _con()
    tmp_out = out.with_suffix(".parquet.tmp")
    con.execute(f"COPY ({DB1B_SELECT.format(csv=csv)}) TO '{tmp_out}' "
                f"(FORMAT PARQUET, COMPRESSION ZSTD)")
    s = _summary(con, tmp_out)
    con.close()
    os.replace(tmp_out, out)
    if not keep_tmp:
        shutil.rmtree(work, ignore_errors=True)
    dt = time.time() - t0
    rec = dict(source="db1b", tag=tag, zip_mb=round(zpath.stat().st_size / 1e6, 1),
               csv_rows=n_lines, parquet_mb=round(out.stat().st_size / 1e6, 1),
               seconds=round(dt), **s)
    _log_manifest("db1b", rec)
    print(f"[ok] db1b {tag}: {n_lines:,} csv rows -> {s['parquet_rows']:,} rows, "
          f"mean fare {s['mean_fare']} ({rec['parquet_mb']} MB, {dt:,.0f}s)")
    return True


# --------------------------------------------------------------------------- #
# DB1C (parquet inside zip)
# --------------------------------------------------------------------------- #
DB1C_SELECT = """
SELECT
  'db1c'                                   AS source,
  CAST(RpYear AS INTEGER)                  AS year,
  CAST(RpQuarter AS SMALLINT)              AS quarter,
  CAST(RpMonth AS SMALLINT)                AS month,
  CAST(SchFlYear AS INTEGER)               AS sch_year,
  CAST(SchFlMonth AS SMALLINT)             AS sch_month,
  CAST(ItinID AS BIGINT)                   AS itin_id,
  CAST(MktID AS BIGINT)                    AS mkt_id,
  CAST(MktCoupons AS SMALLINT)             AS mkt_coupons,
  Origin                                   AS origin,
  Dest                                     AS dest,
  CAST(OriginCityMarketID AS INTEGER)      AS origin_cmid,
  CAST(DestCityMarketID AS INTEGER)        AS dest_cmid,
  OriginState                              AS origin_state,
  DestState                                AS dest_state,
  RpCarrier                                AS rp_carrier,
  IssuingCarrier                           AS tk_carrier,
  MktCarrier                               AS mk_carrier,
  OpCarrier                                AS op_carrier,
  COALESCE(MktCarrierChange, 0) > 0        AS tk_change,
  COALESCE(OpCarrierChange, 0) > 0         AS op_change,
  COALESCE(Passengers, 1.0)                AS passengers,
  CAST(MktAmount AS DOUBLE)                AS fare,
  CAST(MktAmount - COALESCE(MktTax, 0) AS DOUBLE) AS fare_net,
  CAST(MktTax AS DOUBLE)                   AS tax,
  CAST(NULL AS BOOLEAN)                    AS bulk_fare,
  CAST(MilesTraveled AS DOUBLE)            AS distance,
  CAST(NonStopMiles AS DOUBLE)             AS nonstop_miles,
  CAST(MktGeoType AS SMALLINT)             AS mkt_geo_type,
  CAST(ItinGeoType AS SMALLINT)            AS itin_geo_type,
  NULLIF(TRIM(PurchaseWindowGroup), '')    AS purchase_window,
  TRY_CAST(NULLIF(DwellTimeGroup, 'Null') AS INTEGER) AS dwell_time,
  Nonstop = 1                              AS nonstop_flag,
  Break_LegacyLogic = 1                    AS legacy_break
FROM read_parquet('{pq}')
WHERE OriginCountry = 'US' AND DestCountry = 'US'
"""


def _extract_parquet_member(zpath: Path, work: Path) -> Path | None:
    """Pull only the *.parquet member out of the outer zip."""
    r = subprocess.run(["unzip", "-Z1", str(zpath)], capture_output=True, text=True)
    members = [m for m in r.stdout.splitlines() if m.lower().endswith(".parquet")]
    if not members:
        return None
    subprocess.run(["unzip", "-q", "-o", str(zpath), members[0], "-d", str(work)],
                   check=True)
    return work / members[0]


def extract_db1c(ym: str, keep_tmp: bool = False) -> bool:
    fname = DB1C_MARKET_FILES[ym]
    zpath = RAW_DB1C / fname
    out = CLEAN_DB1C / f"market_{ym}.parquet"
    if out.exists():
        print(f"[skip] {out.name} exists")
        return True
    if not zpath.exists():
        print(f"[miss] {zpath.name} not downloaded")
        return False
    t0 = time.time()
    work = TMP / f"db1c_{ym}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    pq = _extract_parquet_member(zpath, work)
    if pq is None:
        print(f"[FAIL] {ym}: no parquet member inside {fname}; members:")
        subprocess.run(["unzip", "-l", str(zpath)])
        return False
    con = _con()
    n_in = con.execute(f"SELECT count(*) FROM read_parquet('{pq}')").fetchone()[0]
    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{pq}')").fetchall()]
    tmp_out = out.with_suffix(".parquet.tmp")
    con.execute(f"COPY ({DB1C_SELECT.format(pq=pq)}) TO '{tmp_out}' "
                f"(FORMAT PARQUET, COMPRESSION ZSTD)")
    s = _summary(con, tmp_out)
    extra = con.execute(f"""
        SELECT min(year*100+month), max(year*100+month),
               count(DISTINCT purchase_window), round(avg(fare_net),2),
               sum((legacy_break IS NOT TRUE)::int), sum(nonstop_flag::int)
        FROM read_parquet('{tmp_out}')""").fetchone()
    con.close()
    os.replace(tmp_out, out)
    if not keep_tmp:
        shutil.rmtree(work, ignore_errors=True)
    dt = time.time() - t0
    rec = dict(source="db1c", tag=ym, zip_mb=round(zpath.stat().st_size / 1e6, 1),
               member=pq.name, member_mb=round(pq.stat().st_size / 1e6, 1) if pq.exists() else None,
               input_rows=n_in, input_cols=len(cols),
               parquet_mb=round(out.stat().st_size / 1e6, 1), seconds=round(dt),
               ym_min=extra[0], ym_max=extra[1], n_purchase_windows=extra[2],
               mean_fare_net=extra[3], rows_not_legacy_break=extra[4],
               rows_nonstop_flag=extra[5], **s)
    _log_manifest("db1c", rec)
    print(f"[ok] db1c {ym}: {n_in:,} rows -> {s['parquet_rows']:,} rows, mean fare "
          f"{s['mean_fare']} ({rec['parquet_mb']} MB, {dt:,.0f}s)")
    return True


def main(argv):
    which = argv[1] if len(argv) > 1 else "db1b"
    only = argv[2] if len(argv) > 2 and not argv[2].startswith("--") else None
    keep = "--keep-tmp" in argv
    failures = []
    if which == "db1b":
        for y, q in db1b_quarters():
            tag = f"{y}_{q}"
            if only and tag != only:
                continue
            if not extract_db1b(tag, keep):
                failures.append(tag)
    elif which == "db1c":
        for ym in DB1C_MARKET_FILES:
            if only and ym != only:
                continue
            if not extract_db1c(ym, keep):
                failures.append(ym)
    if failures:
        print("FAILED:", failures)
        sys.exit(1)
    print("extraction complete")


if __name__ == "__main__":
    main(sys.argv)
