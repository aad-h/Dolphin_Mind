"""Why were the wrong answers wrong? Breakdown from saved eval or ablation results.

    python run_error_analysis.py results/agent_eval.csv                       # counts per system
    python run_error_analysis.py results/agent_eval.csv --by-type --examples 3
    python run_error_analysis.py results/ablation.csv --out results/errors.csv  # per cell + labelled rows

Categories: backend error, format error, hallucinated citation, false answer, retrieval miss, wrong
abstention, wrong answer despite the evidence. Definitions: ``dolphinmind/eval/errors.py``.
"""

import sys

from dolphinmind.eval.errors import main

if __name__ == "__main__":
    sys.exit(main())
