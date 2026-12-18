# Codebook for the analysis panels

The four files in `results/panel/` are the inputs of every analysis in the
paper. They are built from the public BTS microdata by `pipeline/aggregate.py`
and `pipeline/aggregate_capacity.py` (Route B in the README). All files are
Apache Parquet.

## Common conventions

| Item | Definition |
| --- | --- |
| `mkt` | Nondirectional airport pair, the two IATA codes in alphabetical order joined by `-` (for example `ATL-LGA`). |
| `carrier` | Two-character carrier code: the DB1C marketing carrier (MktCarrier). `cap_m_apmk`: marketing carrier, with regional carriers' flying assigned to the airline that sells it. |
| `carrier_def` | `mk` (marketing carrier). |
| `source` | `db1c` (40 percent sample, monthly from July 2025). |
| `year`, `quarter`, `month` | Period of the record as keyed in the BTS file. `month` exists only in monthly files. |
| `itin_type` | `direct`: one coupon in the market (nonstop in each direction). |
| `sample` | `full`, or `sub25`: a deterministic 25 percent subsample of DB1C itineraries (`hash(ItinID) % 4 = 0`), used to compare fare-point counts across sampling rates. |
| `purchase_window` | DB1C purchase-window group: `21AP` (bought within 21 days of departure), `2290` (22 to 90 days), `91UP` (91 days or more). A fourth code, `2190`, appears in a few months with a near-zero share and is not used. |
| Fare filters | Fares from 25 to 3,000 dollars (tax inclusive, one-way market amount); domestic markets only. |
| Weights | Statistics are passenger weighted unless noted. |

## Cell statistics shared by the `mc_*` files

| Column | Definition |
| --- | --- |
| `pax` | Sampled passengers in the cell. |
| `n_rows` | Records in the cell. |
| `mean_fare`, `sd_fare`, `cv_fare` | Mean, standard deviation and coefficient of variation of the market fare. |
| `gini_fare` | Gini coefficient of the market fare. |
| `mean_log_fare` | Mean of log fare. |
| `p10`, `p25`, `p50`, `p75`, `p90`, `p90_p10` | Fare quantiles and the ratio p90/p10. |
| `n_fare_points` | Distinct whole-dollar fares in the cell. |
| `fare_points_per_1k_pax` | `n_fare_points` per 1,000 passengers. |
| `nfp_r100`, `nfp_r300` | Distinct whole-dollar fares among the first 100 or 300 passengers in a fixed random order (rarefaction; order by a hash of MktID). |
| `nfp_r100_valid`, `nfp_r300_valid` | 1 when the cell has at least 100 or 300 passengers, so the rarefied count is defined. |
| `share_tk_change` | Passenger share whose ticket involved another carrier. |
| `mean_distance` | Mean market distance in miles. |
| `mean_fare_net`, `sd_fare_net`, `p50_net`, `cv_fare_net` | Same statistics for the fare net of tax. |
| `mean_tax` | Mean tax. |

## Files

### `mc_m_apmk_direct.parquet`
Route x marketing carrier x month, direct itineraries, DB1C July 2025 to July
2026, samples `full` and `sub25`. 172,802 rows. The main monthly panel.

### `mc_m_pw_apmk.parquet`
As `mc_m_apmk_direct.parquet`, split by `purchase_window`. 243,449 rows.

### `cap_m_apmk.parquet`
Route x marketing carrier x month capacity, July 2025 to July 2026, all
domestic routes. 97,817 rows. From T-100 Domestic Segment (U.S. carriers),
scheduled service (CLASS F) on passenger aircraft (AIRCRAFT_CONFIG 1). T-100
reports the operating carrier. Each operating carrier's figures on a route in
a month are split across marketing carriers in proportion to their completed
(not cancelled) flights in the on-time marketing-carrier file for that route,
month and operating carrier. Seats with no on-time match (2.45 percent of the
total, mostly carriers that do not report on-time data) keep the operating
carrier's code. Columns: `seats`, `departures` (performed),
`departures_scheduled`, `passengers` (T-100 segment passengers, connecting
passengers included), `seats_regional` (seats flown by an operating carrier
other than `carrier`). Load factor is `passengers / seats`. Not passenger
weighted; the fare-panel conventions on fare filters and `sample` do not
apply.

### `fuel_m_carrier.parquet`
Carrier x month fuel cost, July 2025 to June 2026 (the latest month of Form 41
Schedule P-12(a) in November 2026). 251 rows. Columns: `year`, `month`,
`carrier` (UNIQUE_CARRIER, the reporting carrier: Delta's figures exclude
regional partners, which report their own), `gallons` and `cost` (dollars) for
scheduled domestic service (SDOM), and `usd_per_gallon` (`cost / gallons`).
Carriers with no scheduled domestic fuel are dropped.

## Checksums (SHA-256)

```
80825da1005f27aba6d1fdd3fa70ac284776da7b7a72be0324f507f8d03d8321  cap_m_apmk.parquet
4804a8baef1b1141891e4f699d6dcf0b7d2b19e2c843d0b69ce91cf205bf92fc  fuel_m_carrier.parquet
5c4812bf1e245a31ee64cba8490c6800f7d5faf79c13f6f2cb7f98146cdebaf4  mc_m_apmk_direct.parquet
068d9b06a5d09b6ff74d0ef1ee32ded6e021469472dae2610a5fdbae9721a432  mc_m_pw_apmk.parquet
```
