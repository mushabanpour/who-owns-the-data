# Who Owns the Data? Replication code

Code and data for "Who Owns the Data? Price Personalization as Comparison, with
Evidence from Airline Fares" by Muhammad Shabanpour (Northeastern University) and
Mehrdad Shoeibi (University of Central Florida).

## Data

All data are public, from the Bureau of Transportation Statistics (BTS):

- DB1C Market, the 40 percent ticket sample of the Origin and Destination Survey,
  July 2025 to July 2026
  ([BTS](https://www.bts.gov/topics/airlines-and-airports/origin-and-destination-survey-data-market));
- T-100 Domestic Segment and the on-time marketing-carrier files, July 2025 to July 2026
  ([TranStats](https://www.transtats.bts.gov/));
- Form 41 Schedule P-12(a) fuel cost, 2025 and 2026 ([TranStats](https://www.transtats.bts.gov/)).

`results/panel/` holds the four panels the paper uses, built from these files.
`docs/codebook.md` describes every column and gives the files' checksums.

## Reproduce

Python 3.13 with the versions in `requirements.txt`:

```
pip install -r requirements.txt
```

**Route A** (under a minute): `bash run.sh` reproduces every table and number in the
paper from the panels in `results/panel/`. Outputs are written to `results/`.

| Script | In the paper |
| --- | --- |
| `code/build_estimation_data.py` | Estimation sample (`data/est_groups.parquet`) |
| `code/selection_fact.py` | Table 1 |
| `code/demand_cost.py` | Table 2 |
| `code/menu_model.py` | Tables 3 and 4 |
| `code/data_value.py` | Section 3.5, value of the data |
| `code/menu_checks.py` | Section 3.6, Appendix B, Table 7 |
| `code/delta_checks.py` | Section 3.6 |
| `code/bans.py` | Section 3.7, Tables 5 and 9 |
| `code/robustness.py` | Section 3.8, Table 6 |
| `code/demand_alternatives.py` | Table 6, Panel A |
| `code/cost_curvature.py` | Table 8 |

**Route B**: `bash run_from_raw.sh` downloads the BTS files, rebuilds the panels with
the scripts in `pipeline/`, and then runs Route A. It needs `curl` and `unzip` and less
than 55 GB of free disk under `IJIO_DATA` (default `./data`). Downloads resume, and
finished steps are skipped when it is run again.

## License

MIT (see `LICENSE`). If you use the code or the panels, please cite the paper
(`CITATION.cff`).
