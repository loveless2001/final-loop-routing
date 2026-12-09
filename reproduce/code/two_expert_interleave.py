"""Compare a single-history Math/Code router with sums of two LoRA updates."""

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
from gsm8k_adaptation import load_inputs, make_lora, projections, write_json
from gsm8k_gate_scale import PARITY_ATOL, scaled_lora
from gsm8k_hard_interleave import hard_final
from mbpp_code_pilot import load_code
from prepare_gsm8k_adaptation import GENERAL_DOMAINS
from stage2b import Adapter, frozen_states, load_model, separate_final, token_positions
from stage2b_calibration import BOOTSTRAPS


SCALES = {"000": 0.0, "050": 0.50, "075": 0.75, "100": 1.0}
MERGED = {f"merge_{m}_{c}": (a, b) for m, a in SCALES.items() for c, b in SCALES.items() if a or b}
DIAGONAL = tuple(f"merge_{key}_{key}" for key in SCALES if key != "000")
ROUTED = ("hard_math", "hard_code", "hard_both")
ARMS = ("plain", *ROUTED, *MERGED)
THRESHOLD = 0.65
MIXED_MACRO = ("prefix_prose", "code_solution", "math_solution", "suffix_prose")
REFERENCE = {"plain": "plain", "hard_math": "hard_065", "merge_075_000": "lora_075"}
OFFSET_SCALES = {"025": .25, "050": .50, "075": .75}
OFFSET_ARMS = tuple(f"{arm}_{key}" for key in OFFSET_SCALES for arm in ("hard_code", "hard_both"))


def merged_final(model, math_modules, code_modules, before, ids, rope, scales):
    a, b = scales
    if b == 0:
        return scaled_lora(model, math_modules, before, ids, rope, a)
    if a == 0:
        return scaled_lora(model, code_modules, before, ids, rope, b)
    with ExitStack() as stack:
        for projection, math_part, code_part in zip(projections(model), math_modules, code_modules, strict=True):
            def combined(_projection, args, output, math_part=math_part, code_part=code_part):
                x = args[0].float()
                residual = math_part.up(math_part.down(x)) * a + code_part.up(code_part.down(x)) * b
                return output + residual.to(output.dtype)

            hook = projection.register_forward_hook(combined)
            stack.callback(hook.remove)
        return separate_final(model, before, ids, rope)


@torch.inference_mode()
def route_inputs(before, math_state, code_state, math_gate, code_gate):
    math_probability, code_probability = math_gate.sigmoid(), code_gate.sigmoid()
    math_active, code_active = math_probability > THRESHOLD, code_probability > THRESHOLD
    choose_code = code_active & (code_probability > math_probability)
    choose_math = math_active & ~choose_code
    combined = torch.where(choose_code.unsqueeze(-1), code_state,
                           torch.where(choose_math.unsqueeze(-1), math_state, before))
    return combined, math_active, code_active, choose_math.to(torch.int8) + 2 * choose_code.to(torch.int8)


@torch.inference_mode()
def score_document(model, adapters, loras, row, domain, *, sweep_offsets=False, offsets_only=False):
    tokens = torch.tensor([row["tokens"]], device="cuda")
    gold = tokens[:, 1:].unsqueeze(-1)
    before, base, _ = frozen_states(model, tokens[:, :-1], capture_kv=False)
    math_state, math_gate = adapters[0](before)
    code_state, code_gate = adapters[1](before)
    ids, rope = token_positions(model, before)
    dual, math_active, code_active, choices = route_inputs(before, math_state, code_state, math_gate, code_gate)
    states = {
        "hard_code": hard_final(model, before, code_state, code_active, ids, rope),
        "hard_both": separate_final(model, dual, ids, rope),
    }
    if not offsets_only:
        states.update(plain=base, hard_math=hard_final(model, before, math_state, math_active, ids, rope))
    decisions = {
        "hard_math": math_active.to(torch.int8),
        "hard_code": 2 * code_active.to(torch.int8),
        "hard_both": choices,
    }
    if sweep_offsets:
        code_adapter = adapters[1]
        for key, scale in OFFSET_SCALES.items():
            hook = code_adapter.down.register_forward_hook(lambda _layer, _args, value: value * scale)
            try:
                scaled_state, _ = code_adapter(before)
            finally:
                hook.remove()
            single, combined = f"hard_code_{key}", f"hard_both_{key}"
            states[single] = hard_final(model, before, scaled_state, code_active, ids, rope)
            scaled_dual = torch.where((choices == 2).unsqueeze(-1), scaled_state, dual)
            states[combined] = separate_final(model, scaled_dual, ids, rope)
            decisions[single] = decisions["hard_code"]
            decisions[combined] = decisions["hard_both"]
    regions = row.get("regions", {"main": [row.get("prompt_length", 1), len(row["tokens"])]})
    records = []
    arms = ("hard_code", "hard_both") if offsets_only else ARMS
    if sweep_offsets:
        arms = (*arms, *OFFSET_ARMS)
    for arm in arms:
        hidden = states[arm] if arm in states else merged_final(model, *loras, before, ids, rope, MERGED[arm])
        loss = -model.lm_head(hidden).float().log_softmax(-1).gather(-1, gold).flatten().double()
        if arm in decisions:
            selected = decisions[arm].flatten()
            switches = torch.zeros_like(selected, dtype=torch.bool)
            switches[1:] = selected[1:] != selected[:-1]
        for region, (start, stop) in regions.items():
            part = slice(start - 1, stop - 1)
            record = {"arm": arm, "domain": domain, "region": region, "id": row["id"],
                      "tokens": stop - start, "nll": float(loss[part].sum())}
            if arm in decisions:
                record.update(math_positions=int((selected[part] == 1).sum()),
                              code_positions=int((selected[part] == 2).sum()), switches=int(switches[part].sum()))
            if record["tokens"] <= 0 or not math.isfinite(record["nll"]):
                raise ValueError(f"Invalid region loss for {arm}/{row['id']}/{region}")
            records.append(record)
    return records


def score_tables(records, datasets, arms=ARMS):
    indexed = {(row["domain"], row["id"], row["region"], row["arm"]): row for row in records}
    if len(records) != len(indexed):
        raise ValueError("Duplicated document-region score")
    rng = np.random.default_rng(smoke.SEED)
    domains, means, resamples = {}, {}, {}
    for domain, docs in datasets.items():
        names = tuple(docs[0]["regions"]) if domain == "mixed" else ("main",)
        domains[domain] = {}
        sample = rng.integers(len(docs), size=(BOOTSTRAPS, len(docs)))
        for region in names:
            paired = [[indexed[domain, doc["id"], region, arm] for arm in arms] for doc in docs]
            sizes = np.array([group[0]["tokens"] for group in paired])
            if any(any(r["tokens"] != expected for r in group) for group, expected in zip(paired, sizes, strict=True)):
                raise ValueError(f"Mismatched target counts in {domain}/{region}")
            losses = np.array([[r["nll"] for r in group] for group in paired])
            means[domain, region] = point = losses.sum(axis=0) / sizes.sum()
            resamples[domain, region] = losses[sample].sum(axis=1) / sizes[sample].sum(axis=1)[:, None]
            routing = {}
            for index, arm in enumerate(arms):
                if "math_positions" in paired[0][index]:
                    routing[arm] = {name: sum(group[index][name] for group in paired)
                                    for name in ("math_positions", "code_positions", "switches")}
            domains[domain][region] = {"nll": dict(zip(arms, point.tolist(), strict=True)),
                                       "routing": routing, "tokens": int(sizes.sum()), "documents": len(docs)}

    def macro(statistics, keys):
        return np.mean([statistics[key] for key in keys], axis=0)

    axes = {
        "gsm8k": (("gsm8k", "main"),), "mbpp": (("mbpp", "main"),),
        "general": tuple((domain, "main") for domain in GENERAL_DOMAINS),
        "mixed": tuple(("mixed", name) for name in MIXED_MACRO),
    }
    return domains, {axis: (macro(means, keys), macro(resamples, keys)) for axis, keys in axes.items()}


def summarize(records, datasets):
    domains, axes = score_tables(records, datasets)
    trial = ARMS.index("hard_both")
    points, pairwise = {}, {}
    for axis, (arm_means, samples) in axes.items():
        points[axis] = dict(zip(ARMS, arm_means.tolist(), strict=True))
        pairwise[axis] = {
            arm: {"delta": float(arm_means[trial] - arm_means[i]),
                  "ci95": np.quantile(samples[:, trial] - samples[:, i], (0.025, 0.975)).tolist()}
            for i, arm in enumerate(ARMS) if arm != "hard_both"
        }

    m1 = {}
    for baseline in MERGED:
        cells = [pairwise[axis][baseline] for axis in axes]
        m1[baseline] = {"no_point_loss": all(cell["delta"] <= 0 for cell in cells),
                        "axes_with_negative_ci95": sum(cell["ci95"][1] < 0 for cell in cells)}
    passes = {arm: value["no_point_loss"] and value["axes_with_negative_ci95"] >= 2 for arm, value in m1.items()}
    return {"axes": points, "domains": domains, "hard_both_minus_reference": pairwise, "threshold": THRESHOLD,
            "M1": {"diagonal_passed": all(passes[arm] for arm in DIAGONAL), "cartesian_passed": all(passes.values()),
                   "by_baseline": m1, "scope": "four NLL axes, exploratory pointwise intervals"},
            "bootstrap_draws": BOOTSTRAPS, "seed": smoke.SEED, "batch_size": 1}


def verify_parity(records, previous):
    archive = {(row["domain"], row["id"], row["arm"]): row for row in smoke.json_lines(previous.read_bytes())}
    result = {arm: {"rows": 0, "max_mean_nll_error": 0.0} for arm in REFERENCE}
    for row in records:
        if row["domain"] in ("mbpp", "mixed") or row["arm"] not in REFERENCE:
            continue
        arm = row["arm"]
        saved = archive[row["domain"], row["id"], REFERENCE[arm]]
        error = abs(saved["nll"] - row["nll"]) / row["tokens"]
        if saved["tokens"] != row["tokens"] or error > PARITY_ATOL:
            raise ValueError(f"Math pilot reference changed for {arm}/{row['id']}")
        result[arm]["rows"] += 1
        result[arm]["max_mean_nll_error"] = max(result[arm]["max_mean_nll_error"], error)
    return result


def run(math_inputs, code_inputs, math_weights, code_weights, reference, output, smoke_only):
    _, math, general, math_meta = load_inputs(math_inputs)
    _, code, mixed, code_meta = load_code(code_inputs)
    if code_meta["math_and_general_sha256"] != math_meta["sha256"]:
        raise ValueError("Code inputs use a different Math pilot")
    datasets = {"gsm8k": math, "mbpp": code, **{d: [r for r in general if r["domain"] == d] for d in GENERAL_DOMAINS},
                "mixed": mixed}
    if smoke_only:
        datasets = {key: docs[:1] for key, docs in datasets.items()}
    torch.manual_seed(smoke.SEED)
    torch.set_float32_matmul_precision("highest")
    model = load_model()
    adapters, loras = [], []
    for folder in (math_weights, code_weights):
        adapter = Adapter(model.config.hidden_size).to("cuda")
        lora = make_lora(model)
        for arm, module in (("sep_kv", adapter), ("lora", lora)):
            module.load_state_dict(load_file(folder / f"{arm}.safetensors", device="cuda"))
            module.eval().requires_grad_(False)
        adapters.append(adapter)
        loras.append(lora)
    output.mkdir()
    started = perf_counter()
    records = []
    with (output / "token-scores.jsonl").open("x", buffering=1) as stream:
        for domain, docs in datasets.items():
            for i, row in enumerate(docs, 1):
                scored = score_document(model, adapters, loras, row, domain)
                records.extend(scored)
                for item in scored:
                    print(json.dumps(item, allow_nan=False), file=stream)
                if i % 32 == 0 or i == len(docs):
                    print(f"Scored {domain} {i}/{len(docs)}", flush=True)
    write_json(output / "parity.json", verify_parity(records, reference))
    result = summarize(records, datasets)
    result.update(seconds=perf_counter() - started, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  code_input_sha256=code_meta["input_sha256"], math_input_sha256=math_meta["sha256"],
                  math_checkpoints={arm: smoke.sha256(math_weights / f"{arm}.safetensors") for arm in ("sep_kv", "lora")},
                  code_checkpoints={arm: smoke.sha256(code_weights / f"{arm}.safetensors") for arm in ("sep_kv", "lora")})
    write_json(output / "evaluation.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("math_inputs", "code_inputs", "math_weights", "code_weights", "reference", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.math_inputs, args.code_inputs, args.math_weights, args.code_weights, args.reference, args.output, args.smoke)
