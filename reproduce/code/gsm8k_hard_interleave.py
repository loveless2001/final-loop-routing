"""Evaluate hard expert routing through one causal final-loop history."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.torch import load_file
import torch
from transformers import AutoTokenizer

import smoke
from gsm8k_adaptation import load_inputs, make_lora, paired_interval, write_json
from gsm8k_gate_scale import PARITY_ATOL, scaled_lora
from post_loop_gate import mix
from prepare_gsm8k_adaptation import GENERAL_DOMAINS
from stage2a import MODEL
from stage2b import Adapter, frozen_states, load_model, separate_final, token_positions
from stage2b_calibration import BOOTSTRAPS


THRESHOLDS = {"hard_050": 0.50, "hard_065": 0.65}
BASELINES = ("plain", "sep_kv", "lora_075")
ARMS = (*BASELINES, *THRESHOLDS)
MIXED_ARMS = (*ARMS, "forced_pmp")
MIXED_COUNT = 24
PROSE_TOKENS = 64
BOUNDARY_TOKENS = 16


def prepare_mixed(inputs, destination):
    _, test, general, provenance = load_inputs(inputs)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    separator = tokenizer.encode("\n\n", add_special_tokens=False)
    if not separator:
        raise ValueError("No tokens for the registered separator")
    groups = {domain: [row for row in general if row["domain"] == domain] for domain in GENERAL_DOMAINS}
    rows = []
    for i, question in enumerate(test[:MIXED_COUNT]):
        domain = GENERAL_DOMAINS[i % len(GENERAL_DOMAINS)]
        offset = 2 * (i // len(GENERAL_DOMAINS))
        first, last = groups[domain][offset:offset + 2]
        prefix, suffix = (row["tokens"][:PROSE_TOKENS] for row in (first, last))
        if question["tokens"][-1] != tokenizer.eos_token_id or min(len(prefix), len(suffix)) <= BOUNDARY_TOKENS:
            raise ValueError("Invalid source document for mixed context")
        math_tokens = question["tokens"][:-1]
        math_start = len(prefix) + len(separator)
        math_end = math_start + len(math_tokens)
        suffix_start = math_end + len(separator)
        tokens = prefix + separator + math_tokens + separator + suffix
        rows.append({
            "id": f"mixed/{i:02d}", "tokens": tokens, "math_start": math_start, "math_end": math_end,
            "source": {"prefix": [domain, first["id"]], "gsm8k": question["id"], "suffix": [domain, last["id"]]},
            "regions": {
                "prefix_prose": [1, len(prefix)],
                "math_solution": [math_start + question["prompt_length"], math_end],
                "suffix_prose": [suffix_start, len(tokens)],
                "prose_to_math_16": [math_start, math_start + BOUNDARY_TOKENS],
                "math_to_prose_16": [suffix_start, suffix_start + BOUNDARY_TOKENS],
                "suffix_after_16": [suffix_start + BOUNDARY_TOKENS, len(tokens)],
            },
        })
    destination.mkdir()
    output = destination / "mixed.jsonl"
    with output.open("x") as stream:
        for row in rows:
            print(json.dumps(row), file=stream)
    write_json(destination / "provenance.json", {
        "documents": len(rows), "input_sha256": provenance["sha256"], "mixed_sha256": smoke.sha256(output),
        "separator_ids": separator, "max_prose_tokens_per_segment": PROSE_TOKENS,
        "boundary_tokens": BOUNDARY_TOKENS, "selection": "first 24 GSM8K questions, distinct prose pairs round-robin",
        "eos_removed_from_gsm8k": True, "ranges": "absolute target-token offsets, end exclusive",
    })


def hard_final(model, before, shifted, route, ids, rope):
    inputs = torch.where(route.unsqueeze(-1), shifted, before)
    return separate_final(model, inputs, ids, rope)


@torch.inference_mode()
def check_routes(model, adapter, rows):
    checks = []
    for row in rows:
        tokens = torch.tensor([row["tokens"]], device="cuda")
        before, base, _ = frozen_states(model, tokens, capture_kv=False)
        shifted, gate = adapter(before)
        ids, rope = token_positions(model, shifted)
        off = torch.zeros_like(gate, dtype=torch.bool)
        expected_specialist = separate_final(model, shifted, ids, rope)
        torch.testing.assert_close(hard_final(model, before, shifted, off, ids, rope), base, atol=0, rtol=0)
        torch.testing.assert_close(hard_final(model, before, shifted, ~off, ids, rope),
                                   expected_specialist, atol=0, rtol=0)

        route = (ids >= row["math_start"]) & (ids < row["math_end"])
        split = row["math_end"]
        changing = (ids >= split).unsqueeze(-1)
        altered_before = torch.where(changing, before + 0.125, before)
        altered_shifted = torch.where(changing, shifted - 0.125, shifted)
        original = hard_final(model, before, shifted, route, ids, rope)
        altered = hard_final(model, altered_before, altered_shifted, route ^ changing.squeeze(-1), ids, rope)
        torch.testing.assert_close(original[:, :split], altered[:, :split], atol=0, rtol=0)
        if torch.equal(original[:, split:], altered[:, split:]):
            raise ValueError("Causality fixture did not perturb the future states")
        checks.append({"id": row["id"], "positions": tokens.numel(), "future_changed_after": split,
                       "stock_endpoint_exact": True, "specialist_endpoint_exact": True, "causal_prefix_exact": True})
    return checks


@torch.inference_mode()
def score_document(model, adapter, lora, row, domain):
    tokens = torch.tensor([row["tokens"]], device="cuda")
    gold = tokens[:, 1:].unsqueeze(-1)
    before, base, _ = frozen_states(model, tokens[:, :-1], capture_kv=False)
    shifted, gate = adapter(before)
    ids, rope = token_positions(model, shifted)

    def gold_logp(hidden):
        return model.lm_head(hidden).float().log_softmax(-1).gather(-1, gold).squeeze(-1)

    base_gold = gold_logp(base)
    spec_gold = gold_logp(separate_final(model, shifted, ids, rope))
    logp = {
        "plain": base_gold, "sep_kv": mix(base_gold, spec_gold, gate),
        "lora_075": gold_logp(scaled_lora(model, lora, before, ids, rope, 0.75)),
    }
    probability = gate.sigmoid()
    routes = {arm: probability > threshold for arm, threshold in THRESHOLDS.items()}
    if domain == "mixed":
        routes["forced_pmp"] = (ids >= row["math_start"]) & (ids < row["math_end"])
    for arm, route in routes.items():
        logp[arm] = gold_logp(hard_final(model, before, shifted, route, ids, rope))

    regions = row.get("regions", {"main": [row.get("prompt_length", 1), len(row["tokens"])]})
    records = []
    for arm, predictions in logp.items():
        nll = -predictions.flatten().double()
        if arm in routes:
            positions = routes[arm].flatten()
            switches = torch.zeros_like(positions)
            switches[1:] = positions[1:] != positions[:-1]
        for region, (start, stop) in regions.items():
            subset = slice(start - 1, stop - 1)
            record = {"arm": arm, "domain": domain, "region": region, "id": row["id"],
                      "tokens": stop - start, "nll": float(nll[subset].sum())}
            if arm in routes:
                record.update(specialist_positions=int(positions[subset].sum()), switches=int(switches[subset].sum()))
            if stop <= start or not math.isfinite(record["nll"]):
                raise ValueError(f"Invalid score for {arm}/{domain}/{region}/{row['id']}")
            records.append(record)
    return records


def matrix(scores, docs, domain, region, arms, rng):
    pairs = [[scores[domain, region, row["id"], arm] for arm in arms] for row in docs]
    lengths = np.array([group[0]["tokens"] for group in pairs])
    if any(any(row["tokens"] != n for row in group) for group, n in zip(pairs, lengths, strict=True)):
        raise ValueError(f"Unpaired target counts in {domain}/{region}")
    nlls = np.array([[row["nll"] for row in group] for group in pairs])
    points, draws = paired_interval(nlls, rng, lengths)
    activity = {}
    for i, arm in enumerate(arms):
        if arm in BASELINES:
            continue
        active = sum(group[i]["specialist_positions"] for group in pairs)
        activity[arm] = {"target_positions": int(lengths.sum()), "expert_positions": active,
                         "expert_fraction": active / int(lengths.sum()), "switches": sum(group[i]["switches"] for group in pairs)}
    return points, draws, activity


def comparisons(points, draws, arms):
    return {
        f"{arm}_minus_{ref}": {
            "delta": float(points[i] - points[j]),
            "ci95": np.quantile(draws[:, i] - draws[:, j], (0.025, 0.975)).tolist(),
        }
        for i, arm in enumerate(arms) if arm not in BASELINES
        for j, ref in enumerate(arms) if ref in BASELINES
    }


def summarize(records, test, general, mixed):
    scores = {(row["domain"], row["region"], row["id"], row["arm"]): row for row in records}
    if len(scores) != len(records):
        raise ValueError("Duplicate document-region score")
    rng = np.random.default_rng(smoke.SEED)
    domains = {"gsm8k": test, **{d: [row for row in general if row["domain"] == d] for d in GENERAL_DOMAINS}}
    results, prose_points, prose_draws = {}, [], []
    for domain, docs in domains.items():
        points, draws, activity = matrix(scores, docs, domain, "main", ARMS, rng)
        results[domain] = {"documents": len(docs), "nll": dict(zip(ARMS, points.tolist(), strict=True)),
                           "deltas": comparisons(points, draws, ARMS), "routing": activity}
        if domain in GENERAL_DOMAINS:
            prose_points.append(points)
            prose_draws.append(draws)
    mean, samples = np.mean(prose_points, axis=0), np.mean(prose_draws, axis=0)
    mixed_regions = {}
    for region in mixed[0]["regions"]:
        point, draws, activity = matrix(scores, mixed, "mixed", region, MIXED_ARMS, rng)
        mixed_regions[region] = {"nll": dict(zip(MIXED_ARMS, point.tolist(), strict=True)),
                                 "deltas": comparisons(point, draws, MIXED_ARMS), "routing": activity}
    return {
        "thresholds": THRESHOLDS, "bootstrap_draws": BOOTSTRAPS, "bootstrap_seed": smoke.SEED,
        "pilot_domains": results,
        "general_macro_nll": dict(zip(ARMS, mean.tolist(), strict=True)),
        "general_macro_deltas": comparisons(mean, samples, ARMS),
        "mixed_documents": len(mixed), "mixed_regions": mixed_regions,
        "scope": "packed teacher-forced quality; one causal final-loop state stream; mixed context is descriptive",
    }


def parity_check(records, reference):
    archive = {(row["domain"], row["id"], row["arm"]): row
               for row in smoke.json_lines(reference.read_bytes())}
    stats = {arm: {"rows": 0, "max_mean_nll_error": 0.0} for arm in BASELINES}
    for row in records:
        if row["domain"] == "mixed" or row["arm"] not in BASELINES:
            continue
        arm = row["arm"]
        prior = archive[row["domain"], row["id"], arm]
        error = abs(prior["nll"] - row["nll"]) / row["tokens"]
        if row["tokens"] != prior["tokens"] or error > PARITY_ATOL:
            raise ValueError(f"Archived score changed for {arm}/{row['id']}")
        stats[arm]["rows"] += 1
        stats[arm]["max_mean_nll_error"] = max(stats[arm]["max_mean_nll_error"], error)
    return {"mean_nll_atol": PARITY_ATOL, "arms": stats}


def run(inputs, mixed_input, previous, reference, output, smoke_only):
    _, test, general, provenance = load_inputs(inputs)
    mixed_path = mixed_input / "mixed.jsonl"
    mixed_scope = json.loads((mixed_input / "provenance.json").read_bytes())
    if mixed_scope["mixed_sha256"] != smoke.sha256(mixed_path) or mixed_scope["input_sha256"] != provenance["sha256"]:
        raise ValueError("Mixed context does not match its sealed inputs")
    mixed = smoke.json_lines(mixed_path.read_bytes())
    if len(mixed) != MIXED_COUNT or mixed_scope["documents"] != MIXED_COUNT:
        raise ValueError("Incorrect mixed context sample size")
    torch.manual_seed(smoke.SEED)
    torch.set_float32_matmul_precision("highest")
    model = load_model()
    adapter = Adapter(model.config.hidden_size).to("cuda")
    lora = make_lora(model)
    for arm, module in (("sep_kv", adapter), ("lora", lora)):
        module.load_state_dict(load_file(previous / f"{arm}.safetensors", device="cuda"))
        module.eval().requires_grad_(False)
    output.mkdir()
    write_json(output / "checks.json", {"fixtures": check_routes(model, adapter, mixed[:2])})
    if smoke_only:
        test = test[:1]
        general = [next(row for row in general if row["domain"] == d) for d in GENERAL_DOMAINS]
        mixed = mixed[:2]
    started = perf_counter()
    records = []
    with (output / "token-scores.jsonl").open("x", buffering=1) as stream:
        documents = [(r, "gsm8k") for r in test] + [(r, r["domain"]) for r in general] + [(r, "mixed") for r in mixed]
        for i, (row, domain) in enumerate(documents, 1):
            scores = score_document(model, adapter, lora, row, domain)
            records.extend(scores)
            for score in scores:
                print(json.dumps(score, allow_nan=False), file=stream)
            if i % 32 == 0 or i == len(documents):
                print(f"Scored {i}/{len(documents)} documents", flush=True)
    write_json(output / "parity.json", parity_check(records, reference))
    result = summarize(records, test, general, mixed)
    result.update(input_sha256=provenance["sha256"], mixed_sha256=mixed_scope["mixed_sha256"],
                  seconds=perf_counter() - started, gpu=torch.cuda.get_device_name(), torch=torch.__version__)
    write_json(output / "evaluation.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("inputs", type=Path)
    prepare.add_argument("output", type=Path)
    score = commands.add_parser("score")
    for name in ("inputs", "mixed", "previous", "reference", "output"):
        score.add_argument(name, type=Path)
    score.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare_mixed(args.inputs, args.output)
    else:
        run(args.inputs, args.mixed, args.previous, args.reference, args.output, args.smoke)
