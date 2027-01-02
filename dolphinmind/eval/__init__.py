"""Evaluation harness for DolphinAgent.

Dataset schema, synthetic generator, metrics, system comparison, significance tests, error analysis,
ablations, charts.
"""

from .ablation import AblationGrid, format_ablation, run_ablation
from .charts import TradeoffPoint, accuracy_by_type, accuracy_vs_tokens, pareto_front, write_charts
from .dataset import DEFAULT_TYPES, QUESTION_TYPES, UNANSWERABLE, EvalItem, check_evidence, load_jsonl, save_jsonl
from .errors import CATEGORIES, ErrorBreakdown, classify, error_breakdown, format_errors
from .generator import SyntheticBenchmark, generate, plant_sentences
from .metrics import (METRICS, Estimate, QuestionScore, Spread, bootstrap_ci, citation_precision, cluster_bootstrap_ci,
                      evidence_recall, repeat_spread,
                      exact_match, format_summary, fuzzy_match, is_abstention, normalize_answer, score_agent_result,
                      score_question, summarize, token_f1)
from .significance import (PairedComparison, compare_systems, format_significance, mcnemar_exact,
                           paired_bootstrap)
from .runner import DEFAULT_SYSTEMS, SYSTEMS, EvalConfig, EvalRun, format_comparison, run_eval, write_csv

__all__ = [
    "AblationGrid",
    "format_ablation",
    "run_ablation",
    "TradeoffPoint",
    "accuracy_by_type",
    "accuracy_vs_tokens",
    "pareto_front",
    "write_charts",
    "DEFAULT_TYPES",
    "QUESTION_TYPES",
    "UNANSWERABLE",
    "EvalItem",
    "check_evidence",
    "load_jsonl",
    "save_jsonl",
    "CATEGORIES",
    "ErrorBreakdown",
    "classify",
    "error_breakdown",
    "format_errors",
    "SyntheticBenchmark",
    "generate",
    "plant_sentences",
    "METRICS",
    "Estimate",
    "QuestionScore",
    "bootstrap_ci",
    "cluster_bootstrap_ci",
    "repeat_spread",
    "Spread",
    "citation_precision",
    "evidence_recall",
    "exact_match",
    "format_summary",
    "fuzzy_match",
    "is_abstention",
    "normalize_answer",
    "score_agent_result",
    "score_question",
    "summarize",
    "token_f1",
    "PairedComparison",
    "compare_systems",
    "format_significance",
    "mcnemar_exact",
    "paired_bootstrap",
    "DEFAULT_SYSTEMS",
    "SYSTEMS",
    "EvalConfig",
    "EvalRun",
    "format_comparison",
    "run_eval",
    "write_csv",
]
