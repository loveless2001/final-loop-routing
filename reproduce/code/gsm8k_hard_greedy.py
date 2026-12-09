"""Score hard-interleaved and scaled LoRA singleton generations on the frozen pilot."""

import argparse
from functools import partial
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.torch import load_file
import torch
from transformers import AutoTokenizer

import smoke
from gsm8k_adaptation import generate, generation_rows, load_inputs, make_lora, write_json
from gsm8k_cap256 import CAP
from gsm8k_gate_scale import scaled_lora
from gsm8k_hard_interleave import THRESHOLDS, hard_final
from prepare_gsm8k_adaptation import MAX_NEW_TOKENS
from stage2a import MODEL
from stage2b import Adapter, frozen_states, load_model, token_positions
from stage2b_calibration import BOOTSTRAPS


BASELINES = ("plain", "sep_kv", "lora")
NEW = ("hard_065", "lora_075")
ARMS = (*BASELINES, *NEW)
MARGIN = 0.05
PERIODIC_TAIL = 64
MAX_PERIOD = 8


def native_prefix(model, ids):
    stock = model.model
    loops = stock.total_ut_steps
    try:
        stock.total_ut_steps = loops - 1
        output, _, _ = stock(ids, use_cache=False)
        return output.last_hidden_state
    finally:
        stock.total_ut_steps = loops


def final_state(model, arm, module, before):
    if arm == "hard_065":
        shifted, logits = module(before)
        route = logits.sigmoid() > THRESHOLDS[arm]
        ids, rope = token_positions(model, shifted)
        return hard_final(model, before, shifted, route, ids, rope), route
    ids, rope = token_positions(model, before)
    return scaled_lora(model, module, before, ids, rope, 0.75), None


def predict_position(model, arm, module, ids, positions, *, route_trace):
    before = native_prefix(model, ids)
    final, route = final_state(model, arm, module, before)
    if route is not None:
        route_trace.append(route[0, positions[0]].clone())
    return model.lm_head(final[0, positions]).float().log_softmax(-1)


def periodic_tail(tokens):
    if len(tokens) < PERIODIC_TAIL:
        return False
    tail = tokens[-PERIODIC_TAIL:]
    return any(all(t == tail[i % period] for i, t in enumerate(tail))
               for period in range(1, MAX_PERIOD + 1))


@torch.inference_mode()
def validate_native(model, modules, rows):
    checks = []
    for row in rows:
        for width in (row["prompt_length"], len(row["tokens"]) - 1):
            ids = torch.tensor([row["tokens"][:width]], device="cuda")
            stock, _, _ = frozen_states(model, ids, capture_kv=False)
            prefix = native_prefix(model, ids)
            torch.testing.assert_close(prefix, stock, atol=0, rtol=0)
            if model.model.total_ut_steps != model.config.total_ut_steps:
                raise ValueError("Failed to restore native loop count")
            position = torch.tensor([ids.size(1) - 1], device="cuda")
            for arm in NEW:
                hidden, _ = final_state(model, arm, modules[arm], stock)
                expected = model.lm_head(hidden[0, position]).float().log_softmax(-1)
                actual = predict_position(model, arm, modules[arm], ids, position, route_trace=[])
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            checks.append({"id": row["id"], "width": width, "prefix_exact": True, "both_readouts_exact": True})
    return checks


def indexed(rows, test, arms):
    by_key = {(row["arm"], row["id"]): row for row in rows}
    if len(by_key) != len(rows) or set(by_key) != {(arm, row["id"]) for arm in arms for row in test}:
        raise ValueError("Greedy receipt lacks some paired questions")
    if any(by_key[arm, row["id"]]["answer"] != row["answer"] for arm in arms for row in test):
        raise ValueError("Gold answers differ from the frozen question manifest")
    return by_key


def summarize(test, short, long):
    rng = np.random.default_rng(smoke.SEED)
    indices = rng.integers(len(test), size=(BOOTSTRAPS, len(test)))
    summaries, outcomes = {}, {}
    for name, records in (("cap96", short), ("cap256", long)):
        summaries[name], outcomes[name] = {}, {}
        for arm in ARMS:
            rows = [records[arm, row["id"]] for row in test]
            correct = np.array([row["predicted"] == row["answer"] for row in rows], dtype=int)
            outcomes[name][arm] = correct
            summaries[name][arm] = {
                "correct": int(correct.sum()), "accuracy": float(correct.mean()),
                "parsed": sum(row["predicted"] is not None for row in rows),
                "hit_cap": sum(row["reached_limit"] for row in rows),
            }

    def contrast(left, right):
        paired = left - right
        return {"accuracy_delta": float(paired.mean()),
                "paired_ci95": np.quantile(paired[indices].mean(axis=1), (0.025, 0.975)).tolist()}

    cap256 = outcomes["cap256"]
    paired = {f"{arm}_minus_{control}": contrast(cap256[arm], cap256[control])
              for arm in NEW for control in BASELINES}
    paired["hard_065_minus_lora_075"] = contrast(cap256["hard_065"], cap256["lora_075"])
    comparison = paired["hard_065_minus_sep_kv"]
    repeating = {arm: [row["id"] for row in test if long[arm, row["id"]]["periodic_tail"]] for arm in NEW}
    return {
        "questions": len(test), "bootstrap_draws": BOOTSTRAPS, "bootstrap_seed": smoke.SEED,
        **summaries, "cap256_paired": paired,
        "cap256_minus_cap96": {arm: contrast(outcomes["cap256"][arm], outcomes["cap96"][arm]) for arm in NEW},
        "periodic_tail_questions": repeating,
        "H1": {"minimum_lower_ci95": -MARGIN, "tail_tokens": PERIODIC_TAIL, "max_period": MAX_PERIOD,
               "passed": comparison["paired_ci95"][0] >= -MARGIN and not repeating["hard_065"]},
    }


def run(inputs, previous, archive, output, smoke_only):
    _, test, _, metadata = load_inputs(inputs)
    scope = json.loads((archive / "run-scope.json").read_bytes())
    if (scope["generation_batch_size"] != 1 or scope["extended_cap"] != CAP
            or scope["input_sha256"] != metadata["sha256"]):
        raise ValueError("Archive does not match the frozen singleton benchmark")
    for arm, fingerprint in scope["parent_checkpoint_sha256"].items():
        if smoke.sha256(previous / f"{arm}.safetensors") != fingerprint:
            raise ValueError(f"Checkpoint mismatch for {arm}")
    existing = {
        "cap96": indexed(smoke.json_lines((archive / "prefix96.jsonl").read_bytes()), test, BASELINES),
        "cap256": indexed(smoke.json_lines((archive / "generations.jsonl").read_bytes()), test, BASELINES),
    }
    torch.manual_seed(smoke.SEED)
    torch.set_float32_matmul_precision("highest")
    model = load_model()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    modules = {"hard_065": Adapter(model.config.hidden_size).to("cuda"), "lora_075": make_lora(model)}
    for key, source in (("hard_065", "sep_kv"), ("lora_075", "lora")):
        modules[key].load_state_dict(load_file(previous / f"{source}.safetensors", device="cuda"))
        modules[key].eval().requires_grad_(False)

    output.mkdir()
    write_json(output / "checks.json", {"fixtures": validate_native(model, modules, test[:2])})
    if smoke_only:
        test = test[:2]
    cap, prefix_cap = (4, 2) if smoke_only else (CAP, MAX_NEW_TOKENS)
    started = perf_counter()
    short, long = [], []
    with (output / "prefix96.jsonl").open("x", buffering=1) as prefixes, (
        output / "generations.jsonl"
    ).open("x", buffering=1) as generations, (output / "routing.jsonl").open("x", buffering=1) as routing:
        for arm in NEW:
            for i, row in enumerate(test, 1):
                batch, trace, prefix, produced = [row], [], [], []

                def observe(step, tokens, finished):
                    produced[:] = tokens[0]
                    if step == prefix_cap:
                        prefix.extend(generation_rows(arm, tokenizer, batch, tokens, finished))

                final = generate(model, arm, modules[arm], tokenizer, batch, cap, observe=observe,
                                 predict=partial(predict_position, route_trace=trace))[0]
                snapshot = prefix[0] if prefix else final.copy()
                final["periodic_tail"] = periodic_tail(produced)
                if trace:
                    route = torch.stack(trace).to(torch.int8).cpu().tolist()
                    print(json.dumps({"id": row["id"], "choices": route, "positions": len(route),
                                      "expert_positions": sum(route),
                                      "switches": sum(a != b for a, b in zip(route, route[1:]))}),
                          file=routing)
                for item, stream, records in ((snapshot, prefixes, short), (final, generations, long)):
                    print(json.dumps(item, allow_nan=False), file=stream)
                    records.append(item)
                if i % 8 == 0 or i == len(test):
                    print(f"{arm}: {i}/{len(test)}", flush=True)
    if smoke_only:
        return
    short = existing["cap96"] | indexed(short, test, NEW)
    long = existing["cap256"] | indexed(long, test, NEW)
    result = summarize(test, short, long)
    routing_rows = smoke.json_lines((output / "routing.jsonl").read_bytes())
    positions = sum(row["positions"] for row in routing_rows)
    active = sum(row["expert_positions"] for row in routing_rows)
    result.update(
        batch_size=1, generation_seconds=perf_counter() - started, archive_commit=scope["commit"],
        input_sha256=metadata["sha256"], checkpoint_sha256=scope["parent_checkpoint_sha256"],
        hard_routing={"questions": len(routing_rows), "positions": positions,
                      "expert_fraction": active / positions, "switches": sum(row["switches"] for row in routing_rows)},
    )
    write_json(output / "evaluation.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "previous", "archive", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.inputs, args.previous, args.archive, args.output, args.smoke)
