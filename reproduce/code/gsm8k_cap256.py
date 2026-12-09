"""Replay the sealed GSM8K pilot with a longer packed generation cap."""

import argparse
import itertools
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.torch import load_file
import torch
from transformers import AutoTokenizer

import smoke
from gsm8k_adaptation import (
    ARMS, GENERATION_BATCH, MATH_EQUIVALENCE_MARGIN, distributions,
    generate, generation_rows, load_inputs, make_lora, write_json,
)
from prepare_gsm8k_adaptation import GENERAL_DOMAINS, MAX_NEW_TOKENS
from stage2a import MODEL
from stage2b import Adapter, frozen_states, load_model
from stage2b_calibration import BOOTSTRAPS


CAP = 256
BATCH_LOGP_ATOL = 0.125


def index_outputs(rows, test):
    indexed = {(row["arm"], row["id"]): row for row in rows}
    expected_keys = {(arm, row["id"]) for arm in ARMS for row in test}
    if len(rows) != len(indexed) or set(indexed) != expected_keys:
        raise ValueError("Incomplete or duplicate GSM8K output")
    for row in test:
        if any(indexed[arm, row["id"]]["answer"] != row["answer"] for arm in ARMS):
            raise ValueError(f"Gold answer differs for {row['id']}")
    return indexed


def compare_caps(test, prefix, extended):
    def measure(predictions):
        matrix = np.array([
            [predictions[arm, row["id"]]["predicted"] == row["answer"] for arm in ARMS] for row in test
        ], dtype=float)
        metrics = {}
        for j, arm in enumerate(ARMS):
            rows = [predictions[arm, row["id"]] for row in test]
            metrics[arm] = {
                "correct": int(matrix[:, j].sum()),
                "accuracy": float(matrix[:, j].mean()),
                "parsed": sum(row["predicted"] is not None for row in rows),
                "hit_token_limit": sum(row["reached_limit"] for row in rows),
            }
        return matrix, metrics

    old, old_metrics = measure(prefix)
    new, new_metrics = measure(extended)
    rng = np.random.default_rng(smoke.SEED)
    indices = rng.integers(len(test), size=(BOOTSTRAPS, len(test)))

    def summarize_changes(deltas):
        return {"accuracy_delta": float(deltas.mean()),
                "paired_ci95": np.quantile(deltas[indices].mean(axis=1), [0.025, 0.975]).tolist()}

    comparisons = {
        f"{ARMS[j]}_minus_{ARMS[i]}": summarize_changes(new[:, j] - new[:, i])
        for i, j in itertools.combinations(range(len(ARMS)), 2)
    }
    margin = comparisons["lora_minus_sep_kv"]["paired_ci95"]
    math_matched = (
        all(comparisons[f"{arm}_minus_plain"]["paired_ci95"][0] > 0 for arm in ARMS[1:])
        and max(map(abs, margin)) <= MATH_EQUIVALENCE_MARGIN
    )
    return {
        "questions": len(test), "bootstrap_draws": BOOTSTRAPS, "bootstrap_seed": smoke.SEED,
        "cap96": old_metrics, "cap256": new_metrics, "cap256_paired": comparisons,
        "cap256_minus_cap96": {arm: summarize_changes(new[:, j] - old[:, j]) for j, arm in enumerate(ARMS)},
        "math_equivalence_margin": MATH_EQUIVALENCE_MARGIN,
        "math_match_rule_passed_at_cap256": math_matched,
        "prefix96_records_from_same_trajectory": len(prefix),
    }


@torch.inference_mode()
def validate_batch(model, modules, tokenizer, test, output):
    prompts = [row["tokens"][:row["prompt_length"]] for row in test[:GENERATION_BATCH]]
    lengths = torch.tensor([len(prompt) - 1 for prompt in prompts], device="cuda")
    maximum = max(row["prompt_length"] for row in test) + CAP - 1
    comparisons = {}
    for width in (max(map(len, prompts)), maximum):
        ids = torch.tensor([prompt + [tokenizer.eos_token_id] * (width - len(prompt)) for prompt in prompts],
                           device="cuda")
        checks = {}
        for arm in ARMS:
            batched = distributions(model, arm, modules.get(arm), ids, lengths)
            serial = torch.cat([
                distributions(model, arm, modules.get(arm), row.unsqueeze(0), position.unsqueeze(0))
                for row, position in zip(ids, lengths, strict=True)
            ], dim=0)
            checks[arm] = {
                "max_abs_logp": float((batched - serial).abs().max()),
                "exact_top1": int(batched.argmax(-1).eq(serial.argmax(-1)).sum()),
                "finite": bool(batched.isfinite().all() and serial.isfinite().all()),
            }
        comparisons[width] = checks
    entries = [entry for checks in comparisons.values() for entry in checks.values()]
    passed = all(entry["finite"] and entry["exact_top1"] == len(prompts)
                 and entry["max_abs_logp"] <= BATCH_LOGP_ATOL for entry in entries)
    write_json(output / "batch-equivalence.json", {
        "rows": len(prompts), "positions": [row["id"] for row in test[:GENERATION_BATCH]],
        "logp_atol": BATCH_LOGP_ATOL, "widths": comparisons, "passed": passed,
    })
    if not passed:
        raise ValueError("Batched packed evaluation differs from singleton reference")


@torch.inference_mode()
def gate_diagnostic(model, adapter, test, general, output):
    domains = {"gsm8k": test, **{domain: [row for row in general if row["domain"] == domain]
                               for domain in GENERAL_DOMAINS}}
    stats = {}
    rng = np.random.default_rng(smoke.SEED)
    with (output / "gate-readouts.jsonl").open("x", buffering=1) as stream:
        for domain, rows in domains.items():
            sums, counts = [], []
            for row in rows:
                ids = torch.tensor([row["tokens"][:-1]], device="cuda")
                before, _, _ = frozen_states(model, ids, capture_kv=False)
                gate = adapter.gate(adapter.norm(before.float())).squeeze(-1).sigmoid()
                start = row.get("prompt_length", 1) - 1
                values = gate[:, start:]
                count, total = values.numel(), float(values.double().sum())
                sums.append(total)
                counts.append(count)
                print(json.dumps({"domain": domain, "id": row["id"], "positions": count, "gate_sum": total},
                                 allow_nan=False), file=stream)
            total, count = np.asarray(sums), np.asarray(counts)
            indices = rng.integers(len(rows), size=(BOOTSTRAPS, len(rows)))
            samples = total[indices].sum(axis=1) / count[indices].sum(axis=1)
            stats[domain] = {
                "documents": len(rows), "positions": int(count.sum()), "mean_gate": float(total.sum() / count.sum()),
                "document_bootstrap_ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
            }
    write_json(output / "gate-summary.json", {
        "scope": "teacher-forced gate weights on GSM8K solution predictions and general-text targets",
        "domains": stats, "bootstrap_draws": BOOTSTRAPS,
    })


def run(inputs, previous, output, smoke_only, batch_size):
    _, test, general, input_meta = load_inputs(inputs)
    previous_scope = json.loads((previous / "run-scope.json").read_bytes())
    if previous_scope["max_new_tokens"] != MAX_NEW_TOKENS or previous_scope["input_sha256"] != input_meta["sha256"]:
        raise ValueError("Previous pilot cap or input receipts changed")
    torch.manual_seed(smoke.SEED)
    torch.set_float32_matmul_precision("highest")
    model = load_model()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    modules = {"sep_kv": Adapter(model.config.hidden_size).to("cuda"), "lora": make_lora(model)}
    for arm, module in modules.items():
        module.load_state_dict(load_file(previous / f"{arm}.safetensors", device="cuda"))
        module.eval().requires_grad_(False)
    output.mkdir()
    if batch_size > 1:
        validate_batch(model, modules, tokenizer, test, output)
    elif smoke_only:
        width = max(row["prompt_length"] for row in test) + CAP - 1
        prompt = test[1]["tokens"][:test[1]["prompt_length"]]
        ids = torch.tensor([prompt + [tokenizer.eos_token_id] * (width - len(prompt))], device="cuda")
        position = torch.tensor([len(prompt) - 1], device="cuda")
        with torch.inference_mode():
            for arm in ARMS:
                if not distributions(model, arm, modules.get(arm), ids, position).isfinite().all():
                    raise ValueError(f"Nonfinite singleton readout for {arm}")
    if smoke_only:
        test = test[:max(batch_size, 2)]
    limit = 4 if smoke_only else CAP
    prefix_cap = 2 if smoke_only else MAX_NEW_TOKENS
    started = perf_counter()
    prefix_rows, extended_rows = [], []
    with (output / "prefix96.jsonl").open("x", buffering=1) as prefixes, (
        output / "generations.jsonl"
    ).open("x", buffering=1) as generations:
        def record_prefix(rows):
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=prefixes)
            prefix_rows.extend(rows)

        for arm in ARMS:
            for start in range(0, len(test), batch_size):
                batch = test[start:start + batch_size]
                snapshot = []

                def observe(step, tokens, finished):
                    if step == prefix_cap:
                        snapshot.extend(generation_rows(arm, tokenizer, batch, tokens, finished))
                        record_prefix(snapshot)

                rows = generate(model, arm, modules.get(arm), tokenizer, batch, limit, observe=observe)
                if not snapshot:
                    record_prefix(rows)
                if smoke_only and (snapshot or rows) != generate(
                    model, arm, modules.get(arm), tokenizer, batch, prefix_cap
                ):
                    raise ValueError(f"Generation observer changed the short prefix for {arm}")
                for row in rows:
                    print(json.dumps(row, allow_nan=False), file=generations)
                extended_rows.extend(rows)
                print(f"{arm}: {min(start + len(batch), len(test))}/{len(test)} questions", flush=True)
    if smoke_only:
        return
    stats = compare_caps(test, index_outputs(prefix_rows, test), index_outputs(extended_rows, test))
    stats.update(
        parent_commit=previous_scope["commit"], parent_generations_sha256=smoke.sha256(previous / "generations.jsonl"),
        parent_evaluation_sha256=smoke.sha256(previous / "evaluation.json"),
        cap96_reference="corrected step-96 prefix from the same generation trajectory as cap 256",
        input_sha256=input_meta["sha256"], batch_size=batch_size, generation_seconds=perf_counter() - started,
    )
    write_json(output / "evaluation.json", stats)
    gate_diagnostic(model, modules["sep_kv"], test, general, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--singleton", action="store_true", help="Evaluate through the packed singleton reference")
    args = parser.parse_args()
    run(args.inputs, args.previous, args.output, args.smoke, batch_size=1 if args.singleton else GENERATION_BATCH)
