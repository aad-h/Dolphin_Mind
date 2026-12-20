"""Paired significance tests from saved eval or ablation results.

    python run_significance.py results/agent_eval.csv                       # all pairs of systems
    python run_significance.py results/agent_eval.csv --baseline truncation  # each system vs one
    python run_significance.py results/ablation.csv --metric evidence_recall # cells vs the best cell

Binary metrics (exact, fuzzy) use the exact McNemar test; every metric also gets a paired
bootstrap CI of the mean difference. p-values are Holm-corrected. See
``dolphinmind/eval/significance.py``.
"""

import sys

from dolphinmind.eval.significance import main

if __name__ == "__main__":
    sys.exit(main())
