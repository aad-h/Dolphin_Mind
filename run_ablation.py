"""Ablation grid over chunk size, top-k, agent step budget, retriever and reranker.

    python -m dolphinmind.eval --haystack 20000 --out data/ -n 40      # make a dataset
    python run_ablation.py data/haystack20000.jsonl --chunk-sizes 128,256 --top-ks 3,5 \\
        --retrievers bm25,hybrid --embedder hashing --systems retrieve,react

Appends one row per (cell, question) to results/ablation.csv as it goes (rerun the same
command to resume after an interruption) and writes results/ablation.md with bootstrap
95% CIs per cell. The API key is read from DOLPHIN_API_KEY. See
``dolphinmind/eval/ablation.py`` for how the grid is deduplicated and all flags (``--help``).
"""

import sys

from dolphinmind.eval.ablation import main

if __name__ == "__main__":
    sys.exit(main())
