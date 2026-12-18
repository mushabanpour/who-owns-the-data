"""Capacity and fuel panels: route x marketing carrier x month capacity from
T-100 and the on-time marketing-carrier files, and carrier x month fuel cost
from Form 41 Schedule P-12(a).

Usage:
  python pipeline/aggregate_capacity.py

T-100 Domestic Segment reports seats, departures and passengers by operating
carrier. Regional carriers fly for several marketing carriers (SkyWest for
Delta, United, American and Alaska; Republic for Delta, American and United),
so each operating carrier's seats on a route in a month are split across the
marketing carriers in proportion to their completed flights in the on-time
file for that route, month and operating carrier. Seats with no on-time match
stay with the operating carrier's own code.

T-100 rows: scheduled service (CLASS F), passenger aircraft (AIRCRAFT_CONFIG 1).
Routes are nondirectional airport pairs, as in the fare panels.

Outputs (in PANEL and copied to results/panel/):
fuel_m_carrier.parquet: carrier x month, July 2025 to June 2026 (the latest
P-12(a) month), scheduled domestic service: gallons, cost, usd_per_gallon.

cap_m_apmk.parquet, with columns
  year, month, mkt, carrier (marketing carrier)
  seats, departures, departures_scheduled, passengers (T-100 segment passengers,
    connecting passengers included)
  seats_regional  seats flown by an operating carrier other than `carrier`
"""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import pandas as pd

from config import (CAPACITY_MONTHS, P12A_YEARS, PANEL, RAW_FORM41, RAW_ONTIME, RAW_T100, RESULTS,
                    T100_YEARS)

ONTIME_COLS = {"Year": "year", "Month": "month", "IATA_Code_Marketing_Airline": "carrier",
               "IATA_Code_Operating_Airline": "op", "Origin": "origin", "Dest": "dest",
               "Cancelled": "cancelled"}
VALUES = ["seats", "departures", "departures_scheduled", "passengers"]


def _read_zip_csv(path: Path, usecols) -> pd.DataFrame:
    with zipfile.ZipFile(path) as zf:
        name = next(n for n in zf.namelist() if n.lower().endswith(".csv") and "documentation" not in n.lower())
        with zf.open(name) as fh:
            return pd.read_csv(fh, usecols=usecols, low_memory=False)


def _mkt(d: pd.DataFrame) -> pd.Series:
    a, b = d.origin.astype(str), d.dest.astype(str)
    lo = a.where(a <= b, b)
    hi = b.where(a <= b, a)
    return lo + "-" + hi


def load_t100() -> pd.DataFrame:
    frames = []
    for y in T100_YEARS:
        t = _read_zip_csv(RAW_T100 / f"T100D_SEGMENT_US_CARRIER_{y}.zip",
                          ["YEAR", "MONTH", "UNIQUE_CARRIER", "ORIGIN", "DEST", "CLASS", "AIRCRAFT_CONFIG",
                           "DEPARTURES_SCHEDULED", "DEPARTURES_PERFORMED", "SEATS", "PASSENGERS"])
        frames.append(t)
    t = pd.concat(frames, ignore_index=True)
    t = t[(t.CLASS == "F") & (t.AIRCRAFT_CONFIG == 1)]
    t = t.rename(columns={"YEAR": "year", "MONTH": "month", "UNIQUE_CARRIER": "op", "ORIGIN": "origin",
                          "DEST": "dest", "SEATS": "seats", "DEPARTURES_PERFORMED": "departures",
                          "DEPARTURES_SCHEDULED": "departures_scheduled", "PASSENGERS": "passengers"})
    t["ym"] = t.year * 100 + t.month
    t = t[t.ym.isin(CAPACITY_MONTHS)].copy()
    t["mkt"] = _mkt(t)
    return t.groupby(["ym", "mkt", "op"], as_index=False)[VALUES].sum()


def load_ontime() -> pd.DataFrame:
    frames = []
    for ym in CAPACITY_MONTHS:
        y, m = divmod(ym, 100)
        f = RAW_ONTIME / f"On_Time_Marketing_Carrier_On_Time_Performance_Beginning_January_2018_{y}_{m}.zip"
        o = _read_zip_csv(f, list(ONTIME_COLS)).rename(columns=ONTIME_COLS)
        o["ym"] = o.year * 100 + o.month
        o["mkt"] = _mkt(o)
        o["flown"] = 1 - o.cancelled.fillna(0)
        frames.append(o.groupby(["ym", "mkt", "op", "carrier"], as_index=False).flown.sum())
    o = pd.concat(frames, ignore_index=True)
    o = o[o.flown > 0].copy()
    o["share"] = o.flown / o.groupby(["ym", "mkt", "op"]).flown.transform("sum")
    return o[["ym", "mkt", "op", "carrier", "share"]]


def _save(p: pd.DataFrame, name: str):
    out = PANEL / name
    p.to_parquet(out, index=False)
    (RESULTS / "panel").mkdir(parents=True, exist_ok=True)
    shutil.copy2(out, RESULTS / "panel" / name)
    print(f"{name}: {len(p):,} rows, {out.stat().st_size / 1e6:.2f} MB")


def build_fuel():
    f = pd.concat([_read_zip_csv(RAW_FORM41 / f"F41_SCHEDULE_P12A_{y}.zip",
                                 ["YEAR", "MONTH", "UNIQUE_CARRIER", "SDOM_GALLONS", "SDOM_COST"])
                   for y in P12A_YEARS], ignore_index=True)
    f = f[(f.YEAR * 100 + f.MONTH).isin(CAPACITY_MONTHS)]
    f = (f.groupby(["YEAR", "MONTH", "UNIQUE_CARRIER"], as_index=False)[["SDOM_GALLONS", "SDOM_COST"]].sum()
         .rename(columns={"YEAR": "year", "MONTH": "month", "UNIQUE_CARRIER": "carrier",
                          "SDOM_GALLONS": "gallons", "SDOM_COST": "cost"}))
    f = f[f.gallons > 0].sort_values(["year", "month", "carrier"]).reset_index(drop=True)
    f["usd_per_gallon"] = f.cost / f.gallons
    _save(f, "fuel_m_carrier.parquet")


def main():
    build_fuel()
    t = load_t100()
    o = load_ontime()
    x = t.merge(o, on=["ym", "mkt", "op"], how="left")
    unmatched = x.carrier.isna()
    x["carrier"] = x.carrier.fillna(x.op)
    x["share"] = x.share.fillna(1.0)
    for v in VALUES:
        x[v] = x[v] * x.share
    x["seats_regional"] = x.seats.where(x.op != x.carrier, 0.0)
    print(f"T-100 seats with no on-time match: {x.seats[unmatched].sum() / x.seats.sum():.4f} of the total")
    g = x.groupby("op")[["seats_regional", "seats"]].sum()
    by_op = g.seats_regional / g.seats
    print("operating carriers whose seats go mostly to another marketing carrier (share assigned):")
    print(by_op[by_op > 0.5].round(3).to_string())

    p = (x.groupby(["ym", "mkt", "carrier"], as_index=False)[VALUES + ["seats_regional"]].sum()
         .sort_values(["ym", "mkt", "carrier"]).reset_index(drop=True))
    p.insert(0, "year", p.ym // 100)
    p.insert(1, "month", p.ym % 100)
    p = p.drop(columns="ym")
    _save(p, "cap_m_apmk.parquet")


if __name__ == "__main__":
    main()
