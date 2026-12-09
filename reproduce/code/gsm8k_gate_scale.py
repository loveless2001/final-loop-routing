"""Measure fixed checkpoint gate interventions and Loop 4 LoRA scales."""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.torch import load_file
import torch

import smoke
from gsm8k_adaptation import load_inputs, lora_final, make_lora, paired_interval, write_json
from post_loop_gate import mix
from prepare_gsm8k_adaptation import GENERAL_DOMAINS
from stage2b import Adapter, frozen_states, load_model, separate_final, token_positions
from stage2b_calibration import BOOTSTRAPS


SCALES = (0.25, 0.50, 0.75, 1.00)
FIXED = dict(zip(("gate_025", "gate_050", "gate_075", "gate_100"), SCALES, strict=True))
LORA = dict(zip(("lora_025", "lora_050", "lora_075", "lora_100"), SCALES, strict=True))
ARMS = ("plain", "sep_kv", *FIXED, *LORA)
PARENT_ARMS = {"plain": "plain", "sep_kv": "sep_kv", "lora_100": "lora"}
PARITY_ATOL = 2e-6


def scaled_lora(model, modules, early, ids, rope, scale):
    if scale == 1.0:
        return lora_final(model, modules, early, ids, rope)

    def scale_update(_module, _inputs, output):
        return output * scale

    with ExitStack() as stack:
        for module in modules:
            hook = module.up.register_forward_hook(scale_update)
            stack.callback(hook.remove)
        return lora_final(model, modules, early, ids, rope)


@torch.inference_mode()
def score_document(model, adapter, lora, row, domain):
    tokens = torch.tensor([row["tokens"]], device="cuda")
    gold = tokens[:, 1:].unsqueeze(-1)
    before, base, _ = frozen_states(model, tokens[:, :-1], capture_kv=False)
    shifted, gate = adapter(before)
    ids, rope = token_positions(model, shifted)
    specialist = separate_final(model, shifted, ids, rope)

    def gold_logp(hidden):
        return model.lm_head(hidden).float().log_softmax(-1).gather(-1, gold).squeeze(-1)

    base_gold, specialist_gold = gold_logp(base), gold_logp(specialist)
    logp = {"plain": base_gold, "sep_kv": mix(base_gold, specialist_gold, gate)}
    for arm, weight in FIXED.items():
        logp[arm] = specialist_gold if weight == 1 else torch.logaddexp(
            math.log1p(-weight) + base_gold, math.log(weight) + specialist_gold,
        )
    for arm, scale in LORA.items():
        logp[arm] = gold_logp(scaled_lora(model, lora, before, ids, rope, scale))

    start = row.get("prompt_length", 1) - 1
    records = []
    for arm in ARMS:
        nll = -logp[arm].flatten().double()
        record = {"arm": arm, "domain": domain, "id": row["id"],
                  "tokens": nll.numel() - start, "nll": float(nll[start:].sum())}
        if domain == "gsm8k":
            answer_start = row["answer_start"] - 1
            record.update(answer_tokens=nll.numel() - answer_start, answer_nll=float(nll[answer_start:].sum()))
        if not all(math.isfinite(record[key]) for key in ("nll", "answer_nll") if key in record):
            raise ValueError(f"Nonfinite score for {arm}/{domain}/{row['id']}")
        records.append(record)
    return records


def score_matrix(indexed, docs, domain, count_key, nll_key, rng):
    grouped = [[indexed[domain, row["id"], arm] for arm in ARMS] for row in docs]
    lengths = np.array([group[0][count_key] for group in grouped])
    if any(any(row[count_key] != expected for row in group)
           for group, expected in zip(grouped, lengths, strict=True)):
        raise ValueError(f"Mismatched paired target counts in {domain}")
    values = np.array([[row[nll_key] for row in group] for group in grouped])
    return paired_interval(values, rng, lengths)


def summarize(records, test, general):
    indexed = {(row["domain"], row["id"], row["arm"]): row for row in records}
    expected = {(row.get("domain", "gsm8k"), row["id"], arm) for row in test + general for arm in ARMS}
    if len(records) != len(indexed) or set(indexed) != expected:
        raise ValueError("Incomplete or duplicated paired interventions")
    rng = np.random.default_rng(smoke.SEED)
    math_nll, math_draws = score_matrix(indexed, test, "gsm8k", "tokens", "nll", rng)
    answer = np.array([sum(indexed["gsm8k", r["id"], arm]["answer_nll"] for r in test)
                       / sum(indexed["gsm8k", r["id"], arm]["answer_tokens"] for r in test) for arm in ARMS])
    general_domains, general_bootstrap = {}, []
    for domain in GENERAL_DOMAINS:
        docs = [row for row in general if row["domain"] == domain]
        point, draws = score_matrix(indexed, docs, domain, "tokens", "nll", rng)
        general_domains[domain] = point
        general_bootstrap.append(draws)
    general_nll = np.mean(list(general_domains.values()), axis=0)
    general_draws = np.mean(general_bootstrap, axis=0)
    learned = ARMS.index("sep_kv")
    stock = ARMS.index("plain")

    def paired_delta(point, draws, left, right):
        return {
            "delta": float(point[left] - point[right]),
            "ci95": np.quantile(draws[:, left] - draws[:, right], (0.025, 0.975)).tolist(),
        }

    metrics = {}
    for i, arm in enumerate(ARMS):
        metrics[arm] = {
            "math_solution_nll": float(math_nll[i]), "math_answer_nll": float(answer[i]),
            "general_macro_nll": float(general_nll[i]),
            "general_nll_by_domain": {domain: float(point[i]) for domain, point in general_domains.items()},
            "general_delta_vs_plain": paired_delta(general_nll, general_draws, i, stock),
            "general_delta_vs_learned": paired_delta(general_nll, general_draws, i, learned),
            "math_solution_delta_vs_learned": paired_delta(math_nll, math_draws, i, learned),
        }

    ceiling = float(general_nll[learned])
    under_ceiling = {}
    for name, grid in (("fixed_gate", FIXED), ("lora_scale", LORA)):
        feasible = [arm for arm in ("plain", *grid) if metrics[arm]["general_macro_nll"] <= ceiling]
        under_ceiling[name] = {
            "feasible": feasible,
            "lowest_solution_nll": min(feasible, key=lambda arm: metrics[arm]["math_solution_nll"], default=None),
        }
    return {
        "scope": "paired teacher-forced evaluation on the existing pilot questions and general-text documents",
        "documents": {"gsm8k": len(test), **{d: sum(row["domain"] == d for row in general) for d in GENERAL_DOMAINS}},
        "bootstrap_draws": BOOTSTRAPS, "bootstrap_seed": smoke.SEED,
        "metrics": metrics, "learned_general_macro_nll_ceiling": ceiling,
        "best_tested_under_ceiling": under_ceiling,
        "ceiling_comparison": "observed points, no interpolation; paired intervals are pointwise",
    }


def parity_check(records, previous):
    archive = {(row["domain"], row["id"], row["arm"]): row
               for row in smoke.json_lines((previous / "token-scores.jsonl").read_bytes())}
    totals = {arm: {"rows": 0, "max_mean_nll_error": 0.0} for arm in PARENT_ARMS}
    for row in records:
        if row["arm"] not in PARENT_ARMS:
            continue
        arm, domain = row["arm"], row["domain"]
        expected = archive[domain, row["id"], PARENT_ARMS[arm]]
        metrics = [("tokens", "nll")]
        if domain == "gsm8k":
            metrics.append(("answer_tokens", "answer_nll"))
        errors = []
        for count, loss in metrics:
            if row[count] != expected[count]:
                raise ValueError(f"Archived target count changed for {arm}/{row['id']}")
            errors.append(abs(row[loss] - expected[loss]) / row[count])
        if max(errors) > PARITY_ATOL:
            raise ValueError(f"Archived NLL changed for {arm}/{row['id']}: {max(errors)}")
        totals[arm]["rows"] += 1
        totals[arm]["max_mean_nll_error"] = max(totals[arm]["max_mean_nll_error"], *errors)
    return {"mean_nll_atol": PARITY_ATOL, "arms": totals}


def run(inputs, previous, output, smoke_only):
    _, test, general, provenance = load_inputs(inputs)
    parent = json.loads((previous / "run-scope.json").read_bytes())
    if parent["input_sha256"] != provenance["sha256"]:
        raise ValueError("Pilot input manifest differs from the archived checkpoints")
    torch.manual_seed(smoke.SEED)
    torch.set_float32_matmul_precision("highest")
    model = load_model()
    adapter = Adapter(model.config.hidden_size).to("cuda")
    lora = make_lora(model)
    for arm, module in (("sep_kv", adapter), ("lora", lora)):
        module.load_state_dict(load_file(previous / f"{arm}.safetensors", device="cuda"))
        module.eval().requires_grad_(False)
    if smoke_only:
        test = test[:1]
        general = [next(row for row in general if row["domain"] == domain) for domain in GENERAL_DOMAINS]
    output.mkdir()
    started = perf_counter()
    all_rows = []
    with (output / "token-scores.jsonl").open("x", buffering=1) as stream:
        for i, row in enumerate(test + general, 1):
            results = score_document(model, adapter, lora, row, row.get("domain", "gsm8k"))
            all_rows.extend(results)
            for result in results:
                print(json.dumps(result, allow_nan=False), file=stream)
            if i % 32 == 0 or i == len(test) + len(general):
                print(f"Scored {i}/{len(test) + len(general)} documents", flush=True)
    write_json(output / "parity.json", parity_check(all_rows, previous))
    summary = summarize(all_rows, test, general)
    summary.update(
        input_sha256=provenance["sha256"], checkpoint_sha256={
            arm: smoke.sha256(previous / f"{arm}.safetensors") for arm in ("sep_kv", "lora")
        }, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
        seconds=perf_counter() - started, batch_size=1,
    )
    write_json(output / "evaluation.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.inputs, args.previous, args.output, args.smoke)
