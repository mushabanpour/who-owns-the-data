#!/usr/bin/env bash
# Route A: reproduce every table and number in the paper from the panels in results/panel/.
#   bash run.sh            (set PYTHON to choose the interpreter)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
P=results/panel
mkdir -p data results
"$PY" -I code/build_estimation_data.py "$P" data/est_groups.parquet
"$PY" -I code/selection_fact.py "$P/mc_m_pw_apmk.parquet" > results/selection_fact.txt          # Table 1
"$PY" -I code/demand_cost.py data/est_groups.parquet "$P" results                               # Table 2
"$PY" -I code/demand_alternatives.py data/est_groups.parquet results > /dev/null                # Table 6, Panel A
"$PY" -I code/menu_model.py data/est_groups.parquet "$P" results                                # Tables 3-4
"$PY" -I code/data_value.py results/menu_model_cells.parquet results > /dev/null                # Section 3.5, value of the data
"$PY" -I code/cost_curvature.py results/menu_model_cells.parquet results > /dev/null            # Table 8
"$PY" -I code/menu_checks.py results/menu_model_cells.parquet results > results/menu_checks.txt  # Section 3.6, Appendix B, Table 7
"$PY" -I code/delta_checks.py results/menu_model_cells.parquet results > /dev/null              # Section 3.6
"$PY" -I code/bans.py results/menu_model_cells.parquet results > /dev/null                      # Section 3.7, Tables 5 and 9
"$PY" -I code/robustness.py data/est_groups.parquet results/menu_model_cells.parquet results    # Section 3.8, Table 6
echo "done: outputs in results/"
