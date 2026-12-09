"""Score frozen token-routed Q/V LoRAs in one packed final loop."""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from code_offset_pilot import contrast, data, load_modules
from gsm8k_adaptation import projections, write_json
from gsm8k_hard_interleave import scaled_lora
import smoke
from stage2b import frozen_states, load_model, separate_final, token_positions
from stage2b_calibration import BOOTSTRAPS
from two_expert_interleave import DIAGONAL, MERGED, THRESHOLD, merged_final, route_inputs, score_tables


ARM = "routed_lora"
REFERENCE = "merge_075_050"
SCALES = MERGED[REFERENCE]
ARMS = ("plain", "hard_both", *MERGED, ARM)


def routed_final(model, loras, before, ids, rope, routes):
    math_mask = (routes == 1).unsqueeze(-1)
    code_mask = (routes == 2).unsqueeze(-1)
    with ExitStack() as stack:
        for projection, math_lora, code_lora in zip(projections(model), *loras, strict=True):
            def apply_experts(_projection, args, output, math_lora=math_lora, code_lora=code_lora):
                # Keep GEMM shapes independent of the number of future tokens routed to each expert.
                x = args[0].float()
                math_residual = math_lora.up(math_lora.down(x)) * SCALES[0]
                code_residual = code_lora.up(code_lora.down(x)) * SCALES[1]
                selected = torch.where(math_mask, math_residual, torch.where(code_mask, code_residual, 0.0))
                return output + selected.to(output.dtype)

            hook = projection.register_forward_hook(apply_experts)
            stack.callback(hook.remove)
        return separate_final(model, before, ids, rope)


def gold_loss(model, state, gold):
    return -model.lm_head(state).float().log_softmax(-1).gather(-1, gold).flatten().double()


def routed_state(model, adapters, loras, before, ids, rope):
    gates = [adapter.gate(adapter.norm(before.float())).squeeze(-1) for adapter in adapters]
    _, _, _, routes = route_inputs(before, before, before, *gates)
    return routed_final(model, loras, before, ids, rope, routes), routes


def fixtures(model, adapters, loras, before, base, ids, rope, routes, routed):
    torch.testing.assert_close(routed_final(model, loras, before, ids, rope, torch.zeros_like(routes)),
                               base, rtol=0, atol=0)
    for choice, (modules, scale) in enumerate(zip(loras, SCALES, strict=True), 1):
        actual = routed_final(model, loras, before, ids, rope, torch.full_like(routes, choice))
        expected = scaled_lora(model, modules, before, ids, rope, scale)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    math_state, math_gate = adapters[0](before)
    code_state, code_gate = adapters[1](before)
    _, _, _, archived_routes = route_inputs(before, math_state, code_state, math_gate, code_gate)
    torch.testing.assert_close(routes, archived_routes, rtol=0, atol=0)
    split = before.size(1) // 2
    changed = before.clone()
    changed[:, split:] += .125
    changed_routes = routes.clone()
    changed_routes[:, split:] = (changed_routes[:, split:] + 1) % 3
    alternate = routed_final(model, loras, changed, ids, rope, changed_routes)
    torch.testing.assert_close(routed[:, :split], alternate[:, :split], rtol=0, atol=0)
    if torch.equal(routed[:, split:], alternate[:, split:]):
        raise ValueError("Causality fixture did not perturb the future states")


@torch.inference_mode()
def score_document(model, adapters, loras, row, domain, parent, smoke_only):
    tokens = torch.tensor([row["tokens"]], device="cuda")
    gold = tokens[:, 1:].unsqueeze(-1)
    before, base, _ = frozen_states(model, tokens[:, :-1], capture_kv=False)
    ids, rope = token_positions(model, before)
    routed, routes = routed_state(model, adapters, loras, before, ids, rope)
    loss = gold_loss(model, routed, gold)
    selected = routes.flatten()
    switches = torch.zeros_like(selected, dtype=torch.bool)
    switches[1:] = selected[1:] != selected[:-1]
    if smoke_only:
        fixtures(model, adapters, loras, before, base, ids, rope, routes, routed)
        reference = gold_loss(model, merged_final(model, *loras, before, ids, rope, SCALES), gold)
    regions = row.get("regions", {"main": [row.get("prompt_length", 1), len(row["tokens"])]})
    records = []
    for region, (start, stop) in regions.items():
        target = slice(start - 1, stop - 1)
        record = {
            "arm": ARM, "domain": domain, "region": region, "id": row["id"],
            "tokens": stop - start, "nll": float(loss[target].sum()),
            "math_positions": int((selected[target] == 1).sum()),
            "code_positions": int((selected[target] == 2).sum()), "switches": int(switches[target].sum()),
        }
        key = domain, row["id"], region
        original = parent[(*key, "hard_both")]
        if record["tokens"] <= 0 or not math.isfinite(record["nll"]):
            raise ValueError(f"Invalid NLL or target count at {key}")
        if any(record[k] != original[k] for k in ("tokens", "math_positions", "code_positions", "switches")):
            raise ValueError(f"Stage B routing changed at {key}")
        if smoke_only and float(reference[target].sum()) != parent[(*key, REFERENCE)]["nll"]:
            raise ValueError(f"Merged LoRA reference changed at {key}")
        records.append(record)
    return records


def summarize(records, datasets):
    domains, tables = score_tables(records, datasets, ARMS)
    trial = ARMS.index(ARM)
    axes = {axis: dict(zip(ARMS, points.tolist(), strict=True)) for axis, (points, _) in tables.items()}
    paired = {arm: {axis: contrast(value, value, trial, i) for axis, value in tables.items()}
              for i, arm in enumerate(ARMS[:-1])}
    passes = {arm: all(row["delta"] <= 0 for row in paired[arm].values())
              and sum(row["ci95"][1] < 0 for row in paired[arm].values()) >= 2 for arm in MERGED}
    return {"axes": axes, "domains": domains, "routed_minus_reference": paired,
            "primary_reference": REFERENCE,
            "M1": {"primary_passed": passes[REFERENCE], "diagonal_passed": all(passes[arm] for arm in DIAGONAL),
                   "cartesian_passed": all(passes.values()), "by_baseline": passes},
            "bootstrap_draws": BOOTSTRAPS, "seed": smoke.SEED, "gate_threshold": THRESHOLD,
            "scales": SCALES, "scope": "packed teacher-forced NLL, dense residual computation with hard masking, "
                                      "exploratory pointwise intervals"}


def run(args):
    datasets = data(args.math_inputs, args.code_inputs, args.smoke)
    document_keys = {(domain, row["id"]) for domain, docs in datasets.items() for row in docs}
    parent = {(r["domain"], r["id"], r["region"], r["arm"]): r
              for r in smoke.json_lines(args.parent_scores.read_bytes()) if (r["domain"], r["id"]) in document_keys}
    torch.manual_seed(smoke.SEED)
    torch.set_float32_matmul_precision("highest")
    model = load_model()
    adapters, loras = load_modules(model, args.math_weights, args.code_weights)
    started = perf_counter()
    args.output.mkdir()
    records = []
    with (args.output / "token-scores.jsonl").open("x", buffering=1) as stream:
        for domain, docs in datasets.items():
            for i, row in enumerate(docs, 1):
                scored = score_document(model, adapters, loras, row, domain, parent, args.smoke)
                records.extend(scored)
                for record in scored:
                    print(json.dumps(record, allow_nan=False), file=stream)
                if i % 64 == 0 or i == len(docs):
                    print(f"Scored {domain} {i}/{len(docs)}", flush=True)
    write_json(args.output / "evaluation.json", summarize([*parent.values(), *records], datasets))
    write_json(args.output / "checks.json", {
        "route_parity_rows": len(records), "batch_size": 1, "seconds": perf_counter() - started,
        "smoke_fixtures": len(document_keys) if args.smoke else 0,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("math_inputs", "code_inputs", "parent_scores", "math_weights", "code_weights", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
