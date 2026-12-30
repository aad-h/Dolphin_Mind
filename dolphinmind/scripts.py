"""Console scripts installed by ``pip install .`` and the command names their ``--help`` shows.

Each command still works without installing (``python -m dolphinmind.agent``, ``run_agent_eval.py``,
...); :func:`prog` makes usage messages name whichever form was actually run.
"""

from __future__ import annotations

import re
import sys
from typing import Dict, Optional, Sequence

#: console script name -> ``module:function`` it runs (kept in step with ``[project.scripts]``)
SCRIPTS: Dict[str, str] = {
    "dolphin-agent": "dolphinmind.agent.cli:main",
    "dolphin-serve": "dolphinmind.server.__main__:main",
    "dolphin-dataset": "dolphinmind.eval.cli:main",
    "dolphin-eval": "dolphinmind.eval.runner:main",
    "dolphin-ablation": "dolphinmind.eval.ablation:main",
    "dolphin-errors": "dolphinmind.eval.errors:main",
    "dolphin-significance": "dolphinmind.eval.significance:main",
    "dolphin-charts": "dolphinmind.eval.charts:main",
    "dolphin-report": "dolphinmind.eval.report:main",
}


def prog(default: str, argv: Optional[Sequence[str]] = None) -> str:
    """The program name for argparse: the console script if one was run, else ``default``.

    ``argv`` defaults to ``sys.argv``; a ``.exe`` suffix (Windows launchers) is ignored.
    """
    args = sys.argv if argv is None else argv
    name = re.split(r"[\\/]", args[0])[-1] if args else ""  # either path separator
    if name.lower().endswith(".exe"):
        name = name[:-4]
    return name if name in SCRIPTS else default
