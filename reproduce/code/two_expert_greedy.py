"""Evaluate the two-expert router and the selected LoRA merge by greedy generation."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.torch import load_file
import torch
from transformers import AutoTokenizer

import smoke
from code_eval_sandbox import preflight, run_code
from gsm8k_adaptation import generate, load_inputs, make_lora, write_json
from gsm8k_cap256 import CAP
from gsm8k_hard_greedy import native_prefix
from mbpp_code_pilot import load_code
from stage2a import MODEL
from stage2b import Adapter, frozen_states, load_model, separate_final, token_positions
from stage2b_calibration import BOOTSTRAPS
from two_expert_interleave import MERGED, merged_final, route_inputs


ARMS = ("hard_both", "merge_075_050")
MARGIN = 2e-6


def final_state(model, arm, modules, before):
    ids, rope = token_positions(model, before)
    if arm != "hard_both":
        return merged_final(model, *modules["loras"], before, ids, rope, MERGED[arm])
    math_state, math_gate = modules["adapters"][0](before)
    code_state, code_gate = modules["adapters"][1](before)
    routed, _, _, _ = route_inputs(before, math_state, code_state, math_gate, code_gate)
    return separate_final(model, routed, ids, rope)


def predict(model, arm, modules, ids, positions):
    before = native_prefix(model, ids)
    return model.lm_head(final_state(model, arm, modules, before)[0, positions]).float()


@torch.inference_mode()
def verify_native(model, modules, fixtures, previous_scores, *, arms=ARMS, state=final_state, readout=predict):
    wanted = {(domain, row["id"]) for domain, row in fixtures}
    past = {(r["domain"], r["id"], r["arm"]): r for r in smoke.json_lines(previous_scores.read_bytes())
            if (r["domain"], r["id"]) in wanted and r["arm"] in arms}
    result = []
    for domain, row in fixtures:
        tokens = torch.tensor([row["tokens"]], device="cuda")
        prefix = tokens[:, :-1]
        full, _, _ = frozen_states(model, prefix, capture_kv=False)
        torch.testing.assert_close(native_prefix(model, prefix), full, atol=0, rtol=0)
        position = torch.tensor([prefix.size(1) - 1], device="cuda")
        gold = tokens[:, 1:].unsqueeze(-1)
        first = row["prompt_length"] - 1
        for arm in arms:
            hidden = state(model, arm, modules, full)
            logits = model.lm_head(hidden[0, position]).float()
            torch.testing.assert_close(readout(model, arm, modules, prefix, position), logits, atol=0, rtol=0)
            loss = -model.lm_head(hidden).float().log_softmax(-1).gather(-1, gold).flatten().double()[first:]
            old = past[domain, row["id"], arm]
            error = abs(old["nll"] - float(loss.sum())) / loss.numel()
            if model.model.total_ut_steps != model.config.total_ut_steps or old["tokens"] != loss.numel() or error > MARGIN:
                raise ValueError(f"Greedy reference mismatch on {domain}/{arm}/{row['id']}")
            result.append({"domain": domain, "id": row["id"], "arm": arm, "mean_nll_error": error,
                           "prefix_exact": True, "readout_exact": True})
    return result


@torch.inference_mode()
def generate_code(model, arm, modules, tokenizer, row, cap, *, readout=predict):
    prompt = row["tokens"][:row["prompt_length"]]
    produced, eos = [], tokenizer.eos_token_id
    for _ in range(cap):
        ids = torch.tensor([prompt + produced], device="cuda")
        positions = torch.tensor([ids.size(1) - 1], device="cuda")
        token = int(readout(model, arm, modules, ids, positions).argmax(-1).item())
        if token == eos:
            break
        produced.append(token)
    return {"id": row["id"], "arm": arm, "text": tokenizer.decode(produced, skip_special_tokens=True),
            "generated_tokens": len(produced), "hit_cap": len(produced) == cap}


def reference_results(tokenizer, code, output):
    preflight(Path.cwd())
    checks = {}
    with (output / "code-reference-tests.jsonl").open("x", buffering=1) as stream:
        for row in code:
            source = tokenizer.decode(row["tokens"][row["prompt_length"]:-1], skip_special_tokens=True)
            outcome = run_code(source, row["setup"], row["hidden_checks"])
            if outcome == "sandbox_error":
                raise RuntimeError("Sandbox failed while running a canonical Code solution")
            checks[row["id"]] = outcome
            print(json.dumps({"id": row["id"], "verdict": outcome}), file=stream)
    if not any(outcome == "pass" for outcome in checks.values()):
        raise RuntimeError("No canonical Code solutions passed isolated tests")
    return checks


def paired_boolean(items, predicate, rng, arms=ARMS):
    n = len(items[0])
    if n == 0 or any(len(group) != n for group in items):
        raise ValueError("Unpaired generated outcomes")
    scores = [np.array([predicate(row) for row in group], dtype=int) for group in items]
    delta = scores[0] - scores[1]
    samples = rng.integers(n, size=(BOOTSTRAPS, n))
    return {
        "questions": n, "successes": dict(zip(arms, [int(a.sum()) for a in scores], strict=True)),
        "rates": dict(zip(arms, [float(a.mean()) for a in scores], strict=True)),
        "hard_minus_merge": float(delta.mean()),
        "paired_ci95": np.quantile(delta[samples].mean(axis=1), (.025, .975)).tolist(),
    }


def summarize(math, code, references, *, arms=ARMS):
    rng = np.random.default_rng(smoke.SEED)
    result = {"gsm8k": paired_boolean(math, lambda row: row["predicted"] == row["answer"], rng, arms)}
    result["gsm8k"]["parsed"] = {arm: sum(r["predicted"] is not None for r in group)
                                  for arm, group in zip(arms, math, strict=True)}
    if code:
        def passed(row):
            return row["verdict"] == "pass"

        result["mbpp_all"] = paired_boolean(code, passed, rng, arms)
        valid = [[r for r in group if references[r["id"]] == "pass"] for group in code]
        result["mbpp_reference_valid"] = paired_boolean(valid, passed, rng, arms)
        result["mbpp_reference_verdicts"] = dict(Counter(references.values()))
        result["mbpp_outcomes"] = {arm: dict(Counter(r["verdict"] for r in group))
                                  for arm, group in zip(arms, code, strict=True)}
    return result


def run(math_inputs, code_inputs, math_weights, nll_run, output, smoke_only):
    _, math, _, math_meta = load_inputs(math_inputs)
    _, code, _, code_meta = load_code(code_inputs)
    report = json.loads((nll_run / "evaluation/evaluation.json").read_bytes())
    if (report["math_input_sha256"] != math_meta["sha256"] or report["code_input_sha256"] != code_meta["input_sha256"]
            or min(MERGED, key=report["axes"]["mbpp"].get) != ARMS[1]):
        raise ValueError("Stage B NLL arm selection or input digest changed")
    torch.manual_seed(smoke.SEED)
    torch.set_float32_matmul_precision("highest")
    model = load_model()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    modules = {"adapters": [], "loras": []}
    for folder, key in ((math_weights, "math_checkpoints"), (nll_run / "train", "code_checkpoints")):
        adapter, lora = Adapter(model.config.hidden_size).to("cuda"), make_lora(model)
        for arm, module in (("sep_kv", adapter), ("lora", lora)):
            checkpoint = folder / f"{arm}.safetensors"
            if smoke.sha256(checkpoint) != report[key][arm]:
                raise ValueError(f"Wrong sealed weights for {key}/{arm}")
            module.load_state_dict(load_file(checkpoint, device="cuda"))
            module.eval().requires_grad_(False)
        modules["adapters"].append(adapter)
        modules["loras"].append(lora)
    output.mkdir()
    write_json(output / "checks.json", {
        "fixtures": verify_native(model, modules, [("gsm8k", math[0]), ("mbpp", code[0])],
                                  nll_run / "evaluation/token-scores.jsonl"),
    })
    if smoke_only:
        math, code = math[:2], code[:4]
    try:
        references = reference_results(tokenizer, code, output)
    except (OSError, RuntimeError) as exc:
        references = {}
        print("Code sandbox is unavailable for functional scoring", flush=True)
        write_json(output / "sandbox.json", {"status": "unavailable", "reason": str(exc)})
    else:
        write_json(output / "sandbox.json", {"status": "passed", "reference_outcomes": dict(Counter(references.values()))})
    cap = 4 if smoke_only else CAP
    began = perf_counter()
    math_rows, code_rows = [], []
    with (output / "math-generations.jsonl").open("x", buffering=1) as math_stream, (
        output / "code-generations.jsonl"
    ).open("x", buffering=1) as code_stream:
        for arm in ARMS:
            generated = []
            for i, row in enumerate(math, 1):
                result = generate(model, arm, modules, tokenizer, [row], cap, predict=predict)[0]
                generated.append(result)
                print(json.dumps(result, allow_nan=False), file=math_stream)
                if i % 8 == 0 or i == len(math):
                    print(f"{arm} GSM8K {i}/{len(math)}", flush=True)
            math_rows.append(generated)
        if references:
            for arm in ARMS:
                generated = []
                for i, row in enumerate(code, 1):
                    result = generate_code(model, arm, modules, tokenizer, row, cap)
                    result["verdict"] = run_code(result["text"], row["setup"], row["hidden_checks"])
                    if result["verdict"] == "sandbox_error":
                        raise RuntimeError("Code sandbox became unavailable during evaluation")
                    generated.append(result)
                    print(json.dumps(result, allow_nan=False), file=code_stream)
                    if i % 16 == 0 or i == len(code):
                        print(f"{arm} MBPP {i}/{len(code)}", flush=True)
                code_rows.append(generated)
    write_json(output / "evaluation.json", {
        **summarize(math_rows, code_rows, references), "seconds": perf_counter() - began, "batch_size": 1,
        "cap": cap, "bootstrap_draws": BOOTSTRAPS, "nll_selected_baseline": ARMS[1],
        "nll_evaluation_sha256": smoke.sha256(nll_run / "evaluation/evaluation.json"),
        "code_test_available": bool(references), "scope": "exploratory greedy accuracy on existing evaluation questions",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("math_inputs", "code_inputs", "math_weights", "nll_run", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.math_inputs, args.code_inputs, args.math_weights, args.nll_run, args.output, args.smoke)
