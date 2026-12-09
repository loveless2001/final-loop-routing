"""Generate the frozen routed LoRA arm and pair it with sealed Stage B outputs."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoTokenizer

from code_eval_sandbox import run_code
from code_offset_pilot import load_modules
from gsm8k_adaptation import answer_from_text, generate, load_inputs, write_json
from gsm8k_cap256 import CAP
from gsm8k_hard_greedy import native_prefix
from mbpp_code_pilot import load_code
from routed_lora_pilot import ARM, REFERENCE, SCALES, routed_state
import smoke
from stage2a import MODEL
from stage2b import load_model, token_positions
from stage2b_calibration import BOOTSTRAPS
from two_expert_greedy import generate_code, predict as predict_merged, reference_results, summarize, verify_native


ARMS = (ARM, REFERENCE)


def final_state(model, _arm, modules, before):
    ids, rope = token_positions(model, before)
    return routed_state(model, modules["adapters"], modules["loras"], before, ids, rope)[0]


def predict(model, arm, modules, tokens, positions):
    before = native_prefix(model, tokens)
    return model.lm_head(final_state(model, arm, modules, before)[0, positions]).float()


def generate_math(model, arm, modules, tokenizer, row, cap, readout):
    return generate(model, arm, modules, tokenizer, [row], cap, predict=readout)[0]


def generate_sandboxed(model, arm, modules, tokenizer, row, cap, readout):
    result = generate_code(model, arm, modules, tokenizer, row, cap, readout=readout)
    result["verdict"] = run_code(result["text"], row["setup"], row["hidden_checks"])
    if result["verdict"] == "sandbox_error":
        raise RuntimeError("MBPP sandbox failed during functional scoring")
    return result


def sealed_rows(path, dataset):
    rows = [r for r in smoke.json_lines(path.read_bytes()) if r["arm"] == REFERENCE]
    index = {row["id"]: row for row in rows}
    if len(rows) != len(index) or set(index) != {r["id"] for r in dataset}:
        raise ValueError(f"Sealed greedy IDs do not pair with {path.name}")
    return [index[row["id"]] for row in dataset]


def run(args):
    _, math, _, math_meta = load_inputs(args.math_inputs)
    _, code, _, code_meta = load_code(args.code_inputs)
    nll = args.nll_run / "evaluation"
    routed_nll = json.loads((args.routed_nll / "evaluation.json").read_bytes())
    old_scope = json.loads((args.functional_reference / "run-scope.json").read_bytes())
    routed_scope = json.loads((args.routed_nll / "run-scope.json").read_bytes())
    if (old_scope["cap"] != CAP or old_scope["batch_size"] != 1 or REFERENCE not in old_scope["arms"]
            or old_scope["math_input_sha256"] != math_meta["sha256"]
            or old_scope["code_input_sha256"] != code_meta["input_sha256"]
            or old_scope["parent_nll_sha256"] != smoke.sha256(nll / "evaluation.json")
            or routed_scope["full_scores_sha256"] != smoke.sha256(nll / "token-scores.jsonl")
            or routed_nll["primary_reference"] != REFERENCE or tuple(routed_nll["scales"]) != SCALES):
        raise ValueError("Functional or NLL reference does not match the sealed Stage B scope")

    math_old = sealed_rows(args.functional_reference / "math-generations.jsonl", math)
    code_old = sealed_rows(args.functional_reference / "code-generations.jsonl", code)
    if any(p["answer"] != row["answer"] or p["predicted"] != answer_from_text(p["text"])
           for p, row in zip(math_old, math, strict=True)):
        raise ValueError("Sealed GSM8K answers do not match the original parser and targets")
    canonical_old = {r["id"]: r["verdict"] for r in smoke.json_lines(
        (args.functional_reference / "code-reference-tests.jsonl").read_bytes())}
    for folder, key in ((args.math_weights, "math_checkpoints"), (args.nll_run / "train", "code_checkpoints")):
        for arm in ("sep_kv", "lora"):
            if smoke.sha256(folder / f"{arm}.safetensors") != old_scope[key][arm]:
                raise ValueError(f"Wrong sealed weights for {key}/{arm}")

    torch.manual_seed(smoke.SEED)
    torch.set_float32_matmul_precision("highest")
    model = load_model()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    adapters, loras = load_modules(model, args.math_weights, args.nll_run / "train")
    modules = {"adapters": adapters, "loras": loras}
    fixtures = [("gsm8k", math[0]), ("mbpp", code[0])]
    checks = verify_native(model, modules, fixtures, nll / "token-scores.jsonl", arms=(REFERENCE,))
    checks += verify_native(model, modules, fixtures, args.routed_nll / "token-scores.jsonl",
                            arms=(ARM,), state=final_state, readout=predict)

    args.output.mkdir()
    if args.smoke:
        math, math_old = math[:2], math_old[:2]
        code, code_old = code[:4], code_old[:4]
    canonical = reference_results(tokenizer, code, args.output)
    if canonical != {row["id"]: canonical_old[row["id"]] for row in code}:
        raise ValueError("Canonical MBPP verdicts differ from sealed Stage B")
    write_json(args.output / "sandbox.json", {
        "status": "passed", "reference_outcomes": dict(Counter(canonical.values())), "sealed_reference_parity": True,
    })

    replay = {}
    for name, fn, dataset, previous in (("gsm8k", generate_math, math, math_old),
                                        ("mbpp", generate_sandboxed, code, code_old)):
        replay[name] = []
        for row, expected in zip(dataset[:2], previous[:2], strict=True):
            actual = fn(model, REFERENCE, modules, tokenizer, row, CAP, predict_merged)
            if actual != expected:
                raise ValueError(f"Sealed greedy comparator replay changed on {name}/{row['id']}")
            replay[name].append(row["id"])
    write_json(args.output / "checks.json", {"fixtures": checks, "exact_comparator_replay": replay, "cap": CAP})

    cap = 4 if args.smoke else CAP
    started = perf_counter()
    generated = {}
    for name, fn, dataset in (("math", generate_math, math), ("code", generate_sandboxed, code)):
        entries = []
        with (args.output / f"{name}-generations.jsonl").open("x", buffering=1) as stream:
            for i, row in enumerate(dataset, 1):
                result = fn(model, ARM, modules, tokenizer, row, cap, predict)
                entries.append(result)
                print(json.dumps(result, allow_nan=False), file=stream)
                if i % 8 == 0 or i == len(dataset):
                    print(f"{ARM} {name} {i}/{len(dataset)}", flush=True)
        generated[name] = entries
    metrics = summarize([generated["math"], math_old], [generated["code"], code_old], canonical, arms=ARMS)
    write_json(args.output / "evaluation.json", {
        **metrics, "seconds": perf_counter() - started, "cap": cap, "batch_size": 1, "bootstrap_draws": BOOTSTRAPS,
        "sealed_comparator": REFERENCE, "routed_nll_sha256": smoke.sha256(args.routed_nll / "evaluation.json"),
        "scope": "smoke only" if args.smoke else "exploratory greedy comparison on existing evaluation questions",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    paths = ("math_inputs", "code_inputs", "math_weights", "nll_run", "routed_nll", "functional_reference", "output")
    for name in paths:
        parser.add_argument(name, type=Path)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
