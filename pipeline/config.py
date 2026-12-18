"""Shared paths and constants for the airfare pipeline.

Raw downloads and large intermediates live under DATA (default ./data, or the
directory in the environment variable IJIO_DATA; git-ignored, less than 55 GB for
the full rebuild). The analysis panels and other small outputs go to RESULTS.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("IJIO_DATA", REPO / "data"))
RESULTS = REPO / "results"

RAW_DB1B = DATA / "raw" / "db1b"
RAW_DB1C = DATA / "raw" / "db1c"
RAW_T100 = DATA / "raw" / "t100"
RAW_ONTIME = DATA / "raw" / "ontime"
RAW_FORM41 = DATA / "raw" / "form41"
CLEAN_DB1B = DATA / "clean" / "db1b"
CLEAN_DB1C = DATA / "clean" / "db1c"
TMP = DATA / "tmp"
PANEL = DATA / "panel"

for p in (RAW_DB1B, RAW_DB1C, RAW_T100, RAW_ONTIME, RAW_FORM41, CLEAN_DB1B, CLEAN_DB1C, TMP, PANEL, RESULTS):
    p.mkdir(parents=True, exist_ok=True)

# ---- DB1B (10% sample, quarterly) -------------------------------------------
DB1B_PREZIP = "https://transtats.bts.gov/PREZIP/Origin_and_Destination_Survey_DB1BMarket_{year}_{q}.zip"
DB1B_FIRST = (2016, 1)
DB1B_LAST = (2025, 2)   # latest available as of 2026-11-08


def db1b_quarters(first=DB1B_FIRST, last=DB1B_LAST):
    y, q = first
    out = []
    while (y, q) <= last:
        out.append((y, q))
        q += 1
        if q == 5:
            q = 1
            y += 1
    return out


# ---- DB1C (40% sample, monthly, July 2025 onward) ---------------------------
DB1C_BASE = ("https://ostrapeispubdownloadprod.blob.core.windows.net/"
             "ostrapeis-pub-download-prod/ond40/products/db1c_public/")
# file names carry the release date, so they are listed explicitly
# (source: https://www.bts.gov/topics/airlines-and-airports/origin-and-destination-survey-data-market)
DB1C_MARKET_FILES = {
    "202507": "DB1C.MARKET.202507.18SEP2026.zip",
    "202508": "DB1C.MARKET.202508.21SEP2026.zip",
    "202509": "DB1C.MARKET.202509.21SEP2026.zip",
    "202510": "DB1C.MARKET.202510.21SEP2026.zip",
    "202511": "DB1C.MARKET.202511.22SEP2026.zip",
    "202512": "DB1C.MARKET.202512.22SEP2026.zip",
    "202601": "DB1C.MARKET.202601.01JUN2026.zip",
    "202602": "DB1C.MARKET.202602.02JUN2026.zip",
    "202603": "DB1C.MARKET.202603.02JUL2026.zip",
    "202604": "DB1C.MARKET.202604.15JUL2026.zip",
    "202605": "DB1C.MARKET.202605.20AUG2026.zip",
    "202606": "DB1C.MARKET.202606.16SEP2026.zip",
    "202607": "DB1C.MARKET.202607.15OCT2026.zip",
}

# DB1C Ticket files (itinerary level: total amount per ticket, round-trip flag);
# same release dates as the Market files
DB1C_TICKET_FILES = {k: v.replace("MARKET", "TICKET") for k, v in DB1C_MARKET_FILES.items()}

# ---- capacity: T-100 Domestic Segment and on-time marketing-carrier files ----
# T-100 Domestic Segment (U.S. Carriers) has no bulk file; TranStats serves it
# from a download form, one calendar year per request, with these fields.
T100_FORM = ("https://www.transtats.bts.gov/DL_SelectFields.aspx"
             "?gnoyr_VQ=FIM&QO_fu146_anzr=Nv4%20Pn44vr45")
T100_FIELDS = ["YEAR", "MONTH", "UNIQUE_CARRIER", "ORIGIN", "DEST", "CLASS", "AIRCRAFT_CONFIG",
               "DEPARTURES_SCHEDULED", "DEPARTURES_PERFORMED", "SEATS", "PASSENGERS"]
T100_YEARS = [2025, 2026]
# flight-level marketing and operating carrier, used to assign regional
# carriers' seats to the airline that sells them
ONTIME_MKT_PREZIP = ("https://transtats.bts.gov/PREZIP/On_Time_Marketing_Carrier_On_Time_Performance_"
                     "Beginning_January_2018_{year}_{month}.zip")
CAPACITY_MONTHS = [int(ym) for ym in DB1C_MARKET_FILES]   # July 2025 to July 2026

# Form 41 Schedule P-12(a): monthly fuel gallons and cost by carrier (same form
# mechanics as T-100); latest month available in November 2026 is June 2026
P12A_FORM = ("https://www.transtats.bts.gov/DL_SelectFields.aspx"
             "?gnoyr_VQ=FMH&QO_fu146_anzr=Nv4%20Pn44vr4%20Sv0n0pvny")
P12A_FIELDS = ["YEAR", "MONTH", "UNIQUE_CARRIER", "SDOM_GALLONS", "SDOM_COST",
               "TOTAL_GALLONS", "TOTAL_COST"]
P12A_YEARS = [2025, 2026]

# Column order of the DB1C Market .asc file, from DB1C_Description_for_Market.pdf
DB1C_MARKET_COLUMNS = [
    "ItinID", "MktID", "GateID", "MktCoupons", "RpYear", "RpQuarter", "RpMonth",
    "SchFlYr", "SchFlQuarter", "SchFlMo",
    "OriginAirportID", "OriginAirportSeqID", "OriginCityMarketID", "Origin",
    "OriginCountry", "OriginStateFips", "OriginState", "OriginStateName", "OriginWac",
    "DestAirportID", "DestAirportSeqID", "DestCityMarketID", "Dest", "DestCountry",
    "DestState", "DestStateName", "DestWac",
    "AirportGroup", "WacGroup", "DwellTimeGroup", "SegmentViaGroup",
    "RPCarrierAirlineID", "RPCarrier", "IssuingCarrierAirlineID", "IssuingCarrier",
    "MarketingCarrierAirlineID", "MktCarrier", "MktCarrierGroup", "MktCarrierChange",
    "OperatingCarrierAirlineID", "OpCarrier", "OpCarrierGroup", "OpCarrierChange",
    "Passengers", "MktAmount", "MktTax", "VYield", "PurchaseWindowGroup",
    "TotalDistance", "MilesTraveled", "NonStopMiles", "MktGeoType", "ItinGeoType",
    "Break_LegacyLogic",
]

# ---- analysis constants ------------------------------------------------------
FARE_MIN = 25.0      # one-way market fare, dollars
FARE_MAX = 3000.0
TREATED = "DL"
MAJOR_CARRIERS = ["DL", "AA", "UA", "WN", "B6", "AS", "NK", "F9", "G4", "SY", "HA"]
