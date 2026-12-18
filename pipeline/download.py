"""Download DB1B quarterly and DB1C monthly Market files with resume and
integrity checks.

Usage:
  python pipeline/download.py db1b            # all quarters in config
  python pipeline/download.py db1b 2024_1     # one quarter
  python pipeline/download.py db1c            # all months in config
  python pipeline/download.py db1c 202507
  python pipeline/download.py db1c_ticket     # DB1C Ticket (itinerary) files
  python pipeline/download.py t100            # T-100 Domestic Segment, one file per year
  python pipeline/download.py ontime_mkt      # on-time files with marketing carrier, by month
  python pipeline/download.py fuel            # Form 41 P-12(a) fuel cost, one file per year
"""
from __future__ import annotations

import html
import re
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

from config import (CAPACITY_MONTHS, DB1B_PREZIP, DB1C_BASE, DB1C_MARKET_FILES,
                    DB1C_TICKET_FILES, ONTIME_MKT_PREZIP, P12A_FIELDS, P12A_FORM, P12A_YEARS,
                    RAW_DB1B, RAW_DB1C, RAW_FORM41, RAW_ONTIME, RAW_T100, T100_FIELDS,
                    T100_FORM, T100_YEARS, TMP, db1b_quarters)


def _ok_zip(path: Path, min_bytes: int = 1_000_000) -> bool:
    if not path.exists() or path.stat().st_size < min_bytes:
        return False
    r = subprocess.run(["unzip", "-tq", str(path)], capture_output=True, text=True)
    return r.returncode == 0


def fetch(url: str, dest: Path, tries: int = 4) -> bool:
    """curl with resume; returns True when the zip passes `unzip -t`."""
    if _ok_zip(dest):
        print(f"[skip] {dest.name} already complete")
        return True
    for i in range(1, tries + 1):
        t0 = time.time()
        cmd = ["curl", "-sS", "-L", "--fail", "--retry", "3", "--retry-delay", "15",
               "-C", "-", "-o", str(dest), url]
        r = subprocess.run(cmd, capture_output=True, text=True)
        dt = time.time() - t0
        if r.returncode == 0 and _ok_zip(dest):
            mb = dest.stat().st_size / 1e6
            print(f"[ok]   {dest.name}  {mb:,.0f} MB  {dt:,.0f}s  {mb/max(dt,1):.1f} MB/s")
            return True
        msg = (r.stderr or "").strip().splitlines()[-1:] or ["?"]
        print(f"[retry {i}] {dest.name}: rc={r.returncode} {msg[0]}")
        if "416" in (r.stderr or ""):   # range not satisfiable: file complete but corrupt
            dest.unlink(missing_ok=True)
        time.sleep(20 * i)
    print(f"[FAIL] {dest.name}")
    return False


def fetch_form(form_url: str, fields: list[str], year: int, dest: Path,
               min_bytes: int = 1_000_000, tries: int = 4) -> bool:
    """TranStats tables without a bulk file (T-100, Form 41): load the download
    form, then post it back with the year, all months or quarters, every other
    filter at "All", the listed fields and the zip option."""
    if _ok_zip(dest, min_bytes):
        print(f"[skip] {dest.name} already complete")
        return True
    jar, page, body = TMP / "form_cookies.txt", TMP / "form_page.html", TMP / "form_post.txt"
    for i in range(1, tries + 1):
        r = subprocess.run(["curl", "-sS", "-L", "--fail", "-c", str(jar), "-b", str(jar),
                            "-o", str(page), form_url], capture_output=True, text=True)
        if r.returncode == 0:
            s = page.read_text(encoding="utf-8", errors="replace")
            form = {"__EVENTTARGET": "", "__EVENTARGUMENT": "", "__LASTFOCUS": "",
                    "chkDownloadZip": "on", "btnDownload": "Download"}
            for k in ("__VIEWSTATE", "__VIEWSTATEGENERATOR", "__EVENTVALIDATION"):
                m = re.search(rf'name="{k}"[^>]*value="([^"]*)"', s)
                form[k] = html.unescape(m.group(1)) if m else ""
            for sel in re.findall(r'<select name="(\w+)"', s):
                form[sel] = str(year) if sel == "cboYear" else "All"
            form.update({f: "on" for f in fields})
            body.write_text(urllib.parse.urlencode(form))
            r = subprocess.run(["curl", "-sS", "-L", "--fail", "-c", str(jar), "-b", str(jar),
                                "-X", "POST", "-H", "Content-Type: application/x-www-form-urlencoded",
                                "--data", f"@{body}", "-o", str(dest), form_url],
                               capture_output=True, text=True)
            if r.returncode == 0 and _ok_zip(dest, min_bytes):
                print(f"[ok]   {dest.name}  {dest.stat().st_size / 1e6:,.2f} MB")
                return True
        print(f"[retry {i}] {dest.name}: rc={r.returncode} {(r.stderr or '').strip()[-120:]}")
        dest.unlink(missing_ok=True)
        time.sleep(20 * i)
    print(f"[FAIL] {dest.name}")
    return False


def main(argv):
    which = argv[1] if len(argv) > 1 else "db1b"
    only = argv[2] if len(argv) > 2 else None
    failures = []
    if which == "db1b":
        for y, q in db1b_quarters():
            tag = f"{y}_{q}"
            if only and tag != only:
                continue
            url = DB1B_PREZIP.format(year=y, q=q)
            dest = RAW_DB1B / f"Origin_and_Destination_Survey_DB1BMarket_{tag}.zip"
            if not fetch(url, dest):
                failures.append(tag)
    elif which in ("db1c", "db1c_ticket"):
        table = DB1C_MARKET_FILES if which == "db1c" else DB1C_TICKET_FILES
        for ym, fname in table.items():
            if only and ym != only:
                continue
            if not fetch(DB1C_BASE + fname, RAW_DB1C / fname):
                failures.append(ym)
    elif which == "t100":
        for y in T100_YEARS:
            if only and str(y) != only:
                continue
            if not fetch_form(T100_FORM, T100_FIELDS, y, RAW_T100 / f"T100D_SEGMENT_US_CARRIER_{y}.zip"):
                failures.append(y)
    elif which == "fuel":
        for y in P12A_YEARS:
            if only and str(y) != only:
                continue
            if not fetch_form(P12A_FORM, P12A_FIELDS, y, RAW_FORM41 / f"F41_SCHEDULE_P12A_{y}.zip",
                              min_bytes=1_000):
                failures.append(y)
    elif which == "ontime_mkt":
        for ym in CAPACITY_MONTHS:
            if only and str(ym) != only:
                continue
            y, m = divmod(ym, 100)
            url = ONTIME_MKT_PREZIP.format(year=y, month=m)
            if not fetch(url, RAW_ONTIME / url.rsplit("/", 1)[1]):
                failures.append(ym)
    else:
        sys.exit(f"unknown source {which}")
    if failures:
        print("FAILED:", failures)
        sys.exit(1)
    print("all downloads complete")


if __name__ == "__main__":
    main(sys.argv)
