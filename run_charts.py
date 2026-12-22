"""Charts from saved eval or ablation results (matplotlib optional).

    python run_charts.py results/agent_eval.csv                           # -> results/charts/*.png + data CSVs
    python run_charts.py results/ablation.csv --out-dir figs --format svg  # one point / bar group per cell

Writes accuracy_vs_tokens (Pareto front marked) and accuracy_by_type, each with 95% bootstrap CIs,
and the plotted numbers as CSV. See ``dolphinmind/eval/charts.py``.
"""

import sys

from dolphinmind.eval.charts import main

if __name__ == "__main__":
    sys.exit(main())
