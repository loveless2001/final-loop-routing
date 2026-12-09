# Hard routing of frozen LoRA experts in the final loop

Working manuscript on fixed-gate LoRA composition in Ouro-1.4B. Read the [compiled manuscript](paper.pdf) or edit [the LaTeX source](paper.tex) and [bibliography](references.bib). Appendix A records the eleven experiments, including negative and inconclusive results.

The [project page](https://loveless2001.github.io/final-loop-routing/) explains the routing mechanism with an interactive diagram and summarizes the results.

## Build and verify

Compile with Tectonic from the repository root.

    tectonic paper.tex

The figure is included as a vector PDF. To verify the evidence and regenerate it, use Python 3 with NumPy and Matplotlib.

    cd evidence && sha256sum --check SHA256SUMS && cd ..
    python3 verify.py --figure
    tectonic paper.tex

## Evidence

- [NLL scores](evidence/nll.csv) contain 680 paired document-region rows for 20 arms. Each row carries a target count and summed NLL for each arm. Document indices are local to a domain and join the seven scoring regions of each mixed document.
- [Greedy outcomes](evidence/greedy.csv) contain binary outcomes for 96 GSM8K questions and 248 MBPP tasks. The canonical-valid flag gives the common MBPP subset. Empty cells mark unavailable comparisons.
- [Archived estimates](evidence/estimates.json) contain the archived four-axis teacher-forced and greedy reductions, run commits, and original terminal and seal-recovery status. The verifier reproduces 68 NLL contrasts, 15 M1 comparator decisions, and the three greedy summaries.
- [Prior diagnostics](evidence/ablations.json) summarize the earlier stages. [Source digests](evidence/source-digests.json) identify the original receipt files by path relative to the experiment repository's receipt directory and by SHA-256.

## Replay the main model results

The [frozen replay bundle](reproduce/README.md) contains the original experiment scripts, the four checkpoint files, the prepared inputs, and the exact reference scores and completions. A fresh clone can download the pinned Ouro backbone and replay the main routed NLL and greedy evaluations locally. The appendix diagnostics are archived at score level.
