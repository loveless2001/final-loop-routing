"""Test Code offset shrinkage and the paired short Code training schedule."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.torch import load_file
import torch

import smoke
from gsm8k_adaptation import load_inputs, make_lora, write_json
from mbpp_code_pilot import load_code
from prepare_gsm8k_adaptation import GENERAL_DOMAINS
from stage2b import Adapter, load_model
from stage2b_calibration import BOOTSTRAPS
from two_expert_interleave import ARMS, DIAGONAL, MERGED, OFFSET_ARMS, score_document, score_tables


SWEEP_ARMS = (*ARMS, *OFFSET_ARMS)
ROUTERS = ("hard_both", *(arm for arm in OFFSET_ARMS if arm.startswith("hard_both_")))
SHARED = ("plain", "hard_math", *(arm for arm, (_, scale) in MERGED.items() if scale == 0))
NEAR = .01


def data(math_inputs, code_inputs, smoke_only):
    _, math, general, math_meta = load_inputs(math_inputs)
    _, code, mixed, code_meta = load_code(code_inputs)
    if code_meta["math_and_general_sha256"] != math_meta["sha256"]:
        raise ValueError("Different input manifests for the Math and Code pilots")
    datasets = {"gsm8k": math, "mbpp": code, **{d: [r for r in general if r["domain"] == d] for d in GENERAL_DOMAINS},
                "mixed": mixed}
    return {domain: docs[:1] for domain, docs in datasets.items()} if smoke_only else datasets


def exact_reference(records, parent_path, arms):
    old = {(r["arm"], r["domain"], r["region"], r["id"]): r
           for r in smoke.json_lines(parent_path.read_bytes()) if r["arm"] in arms}
    count = dict.fromkeys(arms, 0)
    for row in records:
        arm = row["arm"]
        if arm not in arms:
            continue
        key = arm, row["domain"], row["region"], row["id"]
        if row != old[key]:
            raise ValueError(f"Reference NLL or routing changed for {key}")
        count[arm] += 1
    if not all(count.values()):
        raise ValueError("Missing replayed reference arm")
    return count


def load_modules(model, math_weights, code_weights):
    adapters, loras = [], []
    for folder in (math_weights, code_weights):
        adapter, lora = Adapter(model.config.hidden_size).to("cuda"), make_lora(model)
        for arm, module in (("sep_kv", adapter), ("lora", lora)):
            module.load_state_dict(load_file(folder / f"{arm}.safetensors", device="cuda"))
            module.eval().requires_grad_(False)
        adapters.append(adapter)
        loras.append(lora)
    return adapters, loras


def score(args):
    datasets = data(args.math_inputs, args.code_inputs, args.smoke)
    torch.manual_seed(smoke.SEED)
    torch.set_float32_matmul_precision("highest")
    model = load_model()
    adapters, loras = load_modules(model, args.math_weights, args.code_weights)
    args.output.mkdir()
    started = perf_counter()
    records = []
    with (args.output / "token-scores.jsonl").open("x", buffering=1) as stream:
        for domain, docs in datasets.items():
            for i, row in enumerate(docs, 1):
                scored = score_document(model, adapters, loras, row, domain, sweep_offsets=True,
                                        offsets_only=args.phase == "full")
                records.extend(scored)
                for item in scored:
                    print(json.dumps(item, allow_nan=False), file=stream)
                if i % 64 == 0 or i == len(docs):
                    print(f"Scored {args.phase} {domain} {i}/{len(docs)}", flush=True)
    parity = exact_reference(records, args.parent_scores, ("hard_code", "hard_both") if args.phase == "full" else SHARED)
    by_key = {(r["arm"], r["domain"], r["region"], r["id"]): r for r in records}
    route_counts = 0
    for row in records:
        if row["arm"] not in OFFSET_ARMS:
            continue
        unit_arm = row["arm"].rsplit("_", 1)[0]
        unit = by_key[unit_arm, row["domain"], row["region"], row["id"]]
        if any(row[k] != unit[k] for k in ("tokens", "math_positions", "code_positions", "switches")):
            raise ValueError("Offset scale changed the frozen routing choices")
        route_counts += 1
    write_json(args.output / "checks.json", {
        "phase": args.phase, "exact_reference_rows": parity, "unchanged_route_rows": route_counts,
        "seconds": perf_counter() - started, "batch_size": 1,
        "checkpoints": {arm: smoke.sha256(args.code_weights / f"{arm}.safetensors") for arm in ("sep_kv", "lora")},
    })


def contrast(left, right, i, j):
    point_a, draw_a = left
    point_b, draw_b = right
    return {"delta": float(point_a[i] - point_b[j]),
            "ci95": np.quantile(draw_a[:, i] - draw_b[:, j], (.025, .975)).tolist()}


def results(tables):
    axes = {axis: dict(zip(SWEEP_ARMS, point.tolist(), strict=True)) for axis, (point, _) in tables.items()}
    anchor = min(MERGED, key=axes["mbpp"].get)
    comparisons = {}
    for arm in ROUTERS:
        i = SWEEP_ARMS.index(arm)
        cells = {baseline: {axis: contrast(value, value, i, SWEEP_ARMS.index(baseline))
                            for axis, value in tables.items()} for baseline in MERGED}

        def dominates(baseline):
            rows = cells[baseline].values()
            return all(r["delta"] <= 0 for r in rows) and sum(r["ci95"][1] < 0 for r in rows) >= 2

        comparisons[arm] = {
            "against_best_mbpp_lora": cells[anchor],
            "near_best_mbpp_lora_on_all_axes": all(r["delta"] <= NEAR for r in cells[anchor].values()),
            "M1_diagonal": all(dominates(arm) for arm in DIAGONAL),
            "M1_cartesian": all(dominates(arm) for arm in MERGED),
        }
    return {"axes": axes, "best_mbpp_lora": anchor, "hard_both_comparisons": comparisons}


def compare(args):
    datasets = data(args.math_inputs, args.code_inputs, args.smoke)
    document_keys = {(domain, row["id"]) for domain, docs in datasets.items() for row in docs}
    old = [row for row in smoke.json_lines(args.parent_scores.read_bytes()) if (row["domain"], row["id"]) in document_keys]
    full = old + [r for r in smoke.json_lines((args.full / "token-scores.jsonl").read_bytes()) if r["arm"] in OFFSET_ARMS]
    short = smoke.json_lines((args.short / "token-scores.jsonl").read_bytes())
    _, full_tables = score_tables(full, datasets, SWEEP_ARMS)
    _, short_tables = score_tables(short, datasets, SWEEP_ARMS)
    phases = {"full": results(full_tables), "short": results(short_tables)}
    changes = {
        arm: {axis: contrast(short_tables[axis], full_tables[axis], i, i) for axis in full_tables}
        for i, arm in enumerate(SWEEP_ARMS)
    }
    eligible = {
        phase: [arm for arm, metrics in entry["hard_both_comparisons"].items()
                if metrics["near_best_mbpp_lora_on_all_axes"]]
        for phase, entry in phases.items()
    }
    write_json(args.output, {
        "phases": phases, "short_minus_full_paired": changes, "greedy_eligible": eligible, "practical_nll_margin": NEAR,
        "bootstrap_draws": BOOTSTRAPS, "seed": smoke.SEED,
        "scope": "exploratory, same held-out pilot, pointwise intervals; shorter schedule changes exposure and warmup",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name, specific in (("score", ("math_weights", "code_weights")), ("compare", ("full", "short"))):
        mode = modes.add_parser(name)
        for path in ("math_inputs", "code_inputs", "parent_scores", *specific, "output"):
            mode.add_argument(path, type=Path)
        mode.add_argument("--smoke", action="store_true")
        if name == "score":
            mode.add_argument("--phase", choices=("full", "short"), required=True)
    args = parser.parse_args()
    (score if args.mode == "score" else compare)(args)
