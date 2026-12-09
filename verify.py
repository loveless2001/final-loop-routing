"""Recompute the archived paired estimates and optionally regenerate Figure 1."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
ROUTED, MERGED = "routed_lora", "merge_075_050"
GENERAL = ("fineweb_edu", "wikitext103", "lambada")
DOMAIN_SIZES = {"gsm8k": 96, "mbpp": 248, **dict(zip(GENERAL, (35, 33, 100))), "mixed": 24}
AXES = {
    "gsm8k": [("gsm8k", "main")],
    "mbpp": [("mbpp", "main")],
    "general": [(name, "main") for name in GENERAL],
    "mixed": [("mixed", name) for name in ("prefix_prose", "code_solution", "math_solution", "suffix_prose")],
}
DRAW_COUNT = 10_000
SEED = 271828


def read_csv(name):
    with (EVIDENCE / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def interval(draws):
    return np.quantile(draws, (.025, .975))


def verify_nll(expected):
    rows = read_csv("nll.csv")
    assert len(rows) == 680
    arms = tuple(expected["axes"]["gsm8k"])
    trial = arms.index(ROUTED)
    rng = np.random.default_rng(SEED)
    samples = {domain: rng.integers(n, size=(DRAW_COUNT, n)) for domain, n in DOMAIN_SIZES.items()}
    comparisons = {arm: {} for arm in arms if arm != ROUTED}
    for axis, regions in AXES.items():
        points, bootstraps = [], []
        for domain, region in regions:
            selected = sorted((r for r in rows if (r["domain"], r["region"]) == (domain, region)),
                              key=lambda row: int(row["document"]))
            assert [int(r["document"]) for r in selected] == list(range(1, DOMAIN_SIZES[domain] + 1))
            lengths = np.asarray([int(r["tokens"]) for r in selected])
            losses = np.asarray([[float(r[arm]) for arm in arms] for r in selected])
            draws = samples[domain]
            points.append(losses.sum(axis=0) / lengths.sum())
            bootstraps.append(losses[draws].sum(axis=1) / lengths[draws].sum(axis=1)[:, None])
        point = np.mean(points, axis=0)
        bootstrap = np.mean(bootstraps, axis=0)
        np.testing.assert_allclose(point, [expected["axes"][axis][a] for a in arms], atol=1e-12, rtol=0)
        for arm, axes in comparisons.items():
            idx = arms.index(arm)
            delta, ci = point[trial] - point[idx], interval(bootstrap[:, trial] - bootstrap[:, idx])
            saved = expected["routed_minus_reference"][arm][axis]
            np.testing.assert_allclose([delta, *ci], [saved["delta"], *saved["ci95"]], atol=1e-12, rtol=0)
            axes[axis] = (delta, *ci)
    passes = {arm: all(delta <= 0 for delta, _, _ in axes.values()) and
                   sum(hi < 0 for _, _, hi in axes.values()) >= 2
              for arm, axes in comparisons.items() if arm.startswith("merge_")}
    gates = expected["M1"]
    assert passes == gates["by_baseline"]
    assert passes[MERGED] == gates["primary_passed"]
    assert all(passes[arm] for arm in ("merge_050_050", "merge_075_075", "merge_100_100")) == gates["diagonal_passed"]
    assert all(passes.values()) == gates["cartesian_passed"]
    return comparisons


def accuracy(rows, trial, reference, rng):
    pair = np.asarray([[int(r[trial]), int(r[reference])] for r in rows])
    differences = pair[:, 0] - pair[:, 1]
    sample = rng.integers(len(rows), size=(DRAW_COUNT, len(rows)))
    return pair, (differences.mean(), *interval(differences[sample].mean(axis=1)))


def verify_greedy(expected):
    rows = read_csv("greedy.csv")
    math = [r for r in rows if r["domain"] == "gsm8k"]
    code = [r for r in rows if r["domain"] == "mbpp"]
    assert (len(rows), len(math), len(code)) == (344, 96, 248)
    rng = np.random.default_rng(SEED)
    comparisons = {}
    for name, group in (("gsm8k", math), ("mbpp_all", code),
                        ("mbpp_reference_valid", [r for r in code if r["canonical_valid"] == "1"])):
        pair, effect = accuracy(group, ROUTED, MERGED, rng)
        saved = expected[name]
        assert saved["questions"] == len(group)
        assert pair.sum(axis=0).tolist() == [saved["successes"][a] for a in (ROUTED, MERGED)]
        np.testing.assert_allclose(effect, [saved["hard_minus_merge"], *saved["paired_ci95"]], atol=1e-12, rtol=0)
        comparisons[name] = effect
    for trial in (ROUTED, MERGED):
        pair, effect = accuracy(math, trial, "math_only", np.random.default_rng(SEED))
        print(f"{trial} vs Math-only: {sum(pair[:, 0] & pair[:, 1])} both correct, "
              f"{sum(pair[:, 0] > pair[:, 1])} gained, {sum(pair[:, 0] < pair[:, 1])} lost; "
              f"delta and CI (pp) {tuple(round(100 * x, 4) for x in effect)}")
    return comparisons


def plot(nll, greedy):
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9.5, "pdf.fonttype": 42})
    fig, panes = plt.subplots(1, 2, figsize=(7.2, 2.30), layout="constrained")
    panels = (
        (panes[0], [nll[MERGED][name] for name in AXES], ("GSM8K", "MBPP", "General", "Mixed"),
         "a   Teacher-forced NLL", "Routed − merged (nats/token)", (-.021, .008)),
        (panes[1], [np.asarray(greedy[k]) * 100 for k in ("gsm8k", "mbpp_all")],
         ("GSM8K", "MBPP"), "b   Greedy performance", "Routed − merged (percentage points)", (-5, 17)),
    )
    for ax, rows, labels, title, xlabel, limits in panels:
        ax.axvline(0, lw=1, color="#85919a", ls=(0, (3, 3)))
        for y, (value, lo, hi) in enumerate(rows):
            color = "#12695f" if lo > 0 or hi < 0 else "#495c73"
            ax.errorbar(value, y, xerr=[[value - lo], [hi - value]], fmt="o", color=color,
                        lw=1.6, capsize=3, markersize=4.6)
        ax.set(yticks=range(len(rows)), yticklabels=labels, ylim=(len(rows) - .45, -.55), xlim=limits, xlabel=xlabel)
        ax.set_title(title, loc="left", fontweight="bold", pad=10)
        ax.tick_params(axis="both", length=0, pad=5)
        ax.grid(axis="x", color="#e5e9ec", linewidth=.65)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b8c0c6")
    fig.savefig(ROOT / "figures/paired-effects.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", action="store_true")
    args = parser.parse_args()
    expected = json.loads((EVIDENCE / "estimates.json").read_text())
    assert (expected["seed"], expected["bootstrap_draws"]) == (SEED, DRAW_COUNT)
    nll = verify_nll(expected["nll"])
    greedy = verify_greedy(expected["greedy"])
    print("Verified 68 paired NLL contrasts, 15 M1 comparisons, and three greedy outcomes.")
    if args.figure:
        plot(nll, greedy)
