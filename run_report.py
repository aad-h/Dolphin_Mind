"""REPORT.md from saved eval and ablation results.

    python run_report.py results/agent_eval.csv results/ablation.csv   # -> REPORT.md + report_figures/
    python run_report.py --out REPORT.md                                # the template, before any run

Tables with 95% bootstrap CIs, accuracy by question type and difficulty, wrong answers by cause,
paired significance, charts and limitations. Sections whose run manifest (<results>.run.json) does
not show a real model are marked "needs real-model run". See ``dolphinmind/eval/report.py``.
"""

import sys

from dolphinmind.eval.report import main

if __name__ == "__main__":
    sys.exit(main())
