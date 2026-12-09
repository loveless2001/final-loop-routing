"""Train and evaluate residual gates on two frozen Ouro final-loop branches."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
import torch.nn.functional as F

import smoke
from prepare_post_loop_holdout import EXCLUSIONS
from stage2b import Adapter, frozen_states, load_model, specialist_state
from stage2b_calibration import BOOTSTRAPS, DOMAINS, OOD
from stage2b_probe import (
    CALIBRATION_UPDATES, CALIBRATION_WARMUP, CONTEXT, LR, SEQUENCES_PER_UPDATE, calibration_inputs,
)


ARMS = ("gate_dist", "gate_post_h", "gate_post_hp")
G1_MIN_GAIN = 0.002


def write_json(path, data):
    with path.open("x") as stream:
        print(json.dumps(data, indent=2, allow_nan=False), file=stream)


def load_inputs(receipts):
    diagnostic, dev, late, training = [receipts / path for path in EXCLUSIONS]
    train, _, scope = calibration_inputs(training.parent, diagnostic, dev)
    prior = receipts / "S2b-calibration-local"
    adapter_path = prior / "sep_kv.safetensors"
    archived = json.loads((prior / "calibration.json").read_bytes())
    if archived["checkpoint_sha256"]["sep_kv"] != smoke.sha256(adapter_path):
        raise ValueError("The sep_kv checkpoint differs from the sealed calibration")
    return train, smoke.json_lines(dev.read_bytes()), (diagnostic, dev, late, training), scope, adapter_path


def load_holdout(folder, excluded_paths):
    path = folder / "inputs.jsonl"
    scope = json.loads((folder / "provenance.json").read_bytes())
    if scope["inputs_sha256"] != smoke.sha256(path):
        raise ValueError("Holdout does not match its sealed provenance")
    documents, targets, ids, hashes = Counter(), Counter(), set(), set()
    rows = smoke.json_lines(path.read_bytes())
    for row in rows:
        key = row["domain"], row["id"]
        windows = row["windows"]
        digest = row["source_sha256"]
        if key in ids or digest in hashes or not windows:
            raise ValueError(f"Invalid holdout document {key}")
        ids.add(key)
        hashes.add(digest)
        documents[row["domain"]] += 1
        for window in windows:
            size, start = len(window["tokens"]), window["target_start"]
            if not 32 <= size <= CONTEXT or (start is not None and not 1 <= start < size):
                raise ValueError(f"Invalid holdout window {key}")
            targets[row["domain"]] += size - 1
    if documents != scope["documents"] or targets != scope["next_token_targets"] or set(documents) != set(DOMAINS):
        raise ValueError("Holdout counts differ from sealed provenance")
    for name, excluded in zip(EXCLUSIONS, excluded_paths, strict=True):
        if scope["excluded_sha256"][name] != smoke.sha256(excluded):
            raise ValueError(f"Exclusion digest changed for {name}")
        for row in smoke.json_lines(excluded.read_bytes()):
            if (row.get("domain", "fineweb_edu"), row["id"]) in ids or row["source_sha256"] in hashes:
                raise ValueError(f"Holdout overlaps {name}")
    return rows, scope


def make_gates(size):
    widths = (7, 3 * size, 3 * size + 7)
    gates = nn.ModuleDict({arm: nn.Linear(width, 1, device="cuda") for arm, width in zip(ARMS, widths, strict=True)})
    for gate in gates.values():
        nn.init.zeros_(gate.weight)
        nn.init.zeros_(gate.bias)
    return gates


def normalize(hidden):
    return F.rms_norm(hidden.float(), (hidden.shape[-1],), eps=1e-6)


@torch.no_grad()
def features(model, adapter, tokens, arms):
    before, base, cache = frozen_states(model, tokens[:, :-1], capture_kv=False)
    specialist, prior = specialist_state(model, adapter, "sep_kv", before, base, cache)
    base_lp = model.lm_head(base).float().log_softmax(-1)
    spec_lp = model.lm_head(specialist).float().log_softmax(-1)
    signals = {}
    if "gate_post_h" in arms or "gate_post_hp" in arms:
        hidden = torch.cat((normalize(base), normalize(specialist),
                            normalize(specialist.float() - base.float())), dim=-1)
        signals["gate_post_h"] = hidden
    if "gate_dist" in arms or "gate_post_hp" in arms:
        mean_lp = torch.logaddexp(base_lp, spec_lp) - math.log(2)
        base_p, spec_p = base_lp.exp(), spec_lp.exp()
        entropy0 = -(base_p * base_lp).sum(-1) / math.log(base_lp.size(-1))
        entropy1 = -(spec_p * spec_lp).sum(-1) / math.log(spec_lp.size(-1))
        top0 = base_lp.topk(2, dim=-1).values.exp()
        top1 = spec_lp.topk(2, dim=-1).values.exp()
        js = ((base_p * (base_lp - mean_lp)).sum(-1) + (spec_p * (spec_lp - mean_lp)).sum(-1))
        distribution = torch.stack((
            entropy0, entropy1, top0[..., 0], top1[..., 0],
            top0[..., 0] - top0[..., 1], top1[..., 0] - top1[..., 1], js / (2 * math.log(2)),
        ), dim=-1)
        signals["gate_dist"] = distribution
    if "gate_post_hp" in arms:
        signals["gate_post_hp"] = torch.cat((hidden, distribution), dim=-1)
    return base_lp, spec_lp, prior, signals


def mix(base_lp, spec_lp, gate):
    return torch.logaddexp(F.logsigmoid(-gate) + base_lp, F.logsigmoid(gate) + spec_lp)


def fit(model, adapter, gates, train, output, updates):
    optimizer = torch.optim.AdamW([
        {"params": [gate.weight for gate in gates.values()]},
        {"params": [gate.bias for gate in gates.values()], "weight_decay": 0.0},
    ], lr=LR)
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with (output / "updates.jsonl").open("x", buffering=1) as stream:
        for step in range(updates):
            lr = LR * min((step + 1) / CALIBRATION_WARMUP, 1.0)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            totals = torch.zeros(len(ARMS), device="cuda")
            start = step * SEQUENCES_PER_UPDATE
            for row in train[start:start + SEQUENCES_PER_UPDATE]:
                tokens = torch.tensor([row["tokens"]], device="cuda")
                targets = tokens[:, 1:].unsqueeze(-1)
                base_lp, spec_lp, prior, signals = features(model, adapter, tokens, ARMS)
                base_gold = base_lp.gather(-1, targets).squeeze(-1)
                spec_gold = spec_lp.gather(-1, targets).squeeze(-1)
                del base_lp, spec_lp
                losses = []
                for arm in ARMS:
                    gate = prior + gates[arm](signals[arm]).squeeze(-1)
                    losses.append(-mix(base_gold, spec_gold, gate).mean())
                batch_losses = torch.stack(losses) / SEQUENCES_PER_UPDATE
                batch_losses.sum().backward()
                totals += batch_losses.detach()
            grads = [float(nn.utils.clip_grad_norm_(gates[arm].parameters(), 1.0, error_if_nonfinite=True))
                     for arm in ARMS]
            losses = totals.tolist()
            if any(not math.isfinite(loss) for loss in losses) or any(grad <= 0 for grad in grads):
                raise ValueError(f"Invalid gate optimizer update {step + 1}")
            optimizer.step()
            print(json.dumps({"step": step + 1, "learning_rate": lr,
                              "nll": dict(zip(ARMS, losses, strict=True)),
                              "grad_norm": dict(zip(ARMS, grads, strict=True))}, allow_nan=False), file=stream)
    if any(param.grad is not None for module in (model, adapter) for param in module.parameters()):
        raise ValueError("A frozen parameter received a gradient")
    save_file({name: weight.detach().cpu().contiguous() for name, weight in gates.state_dict().items()},
              output / "gates.safetensors")
    return {"updates": updates, "targets_per_arm": updates * SEQUENCES_PER_UPDATE * CONTEXT,
            "seconds": perf_counter() - started, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "learning_rate": LR, "warmup_updates": CALIBRATION_WARMUP, "microbatch": 1,
            "frozen_parameters_received_gradients": False, "optimizer": "AdamW"}


@torch.inference_mode()
def score(model, adapter, gates, rows, arms, path=None, verify_zero=False):
    records = []
    for row in rows:
        totals = {arm: Counter() for arm in ("plain", "sep_kv", *arms)}
        for window in row.get("windows", [row]):
            tokens = torch.tensor([window["tokens"]], device="cuda")
            targets = tokens[:, 1:].unsqueeze(-1)
            base, spec, prior, signals = features(model, adapter, tokens, arms)
            for arm, stats in totals.items():
                gate = prior
                if arm in arms:
                    gate = gate + gates[arm](signals[arm]).squeeze(-1)
                lp = base if arm == "plain" else mix(base, spec, gate.unsqueeze(-1))
                if verify_zero and arm in arms:
                    torch.testing.assert_close(lp, mix(base, spec, prior.unsqueeze(-1)), rtol=0, atol=0)
                nll = -lp.gather(-1, targets).flatten()
                stats.update(tokens=nll.numel(), nll=float(nll.double().sum()))
                if window["target_start"] is not None:
                    start = window["target_start"] - 1
                    exact = (lp[:, start:].argmax(-1) == targets[:, start:, 0]).all()
                    stats.update(target_tokens=nll.numel() - start,
                                 target_nll=float(nll[start:].double().sum()), target_word_exact=int(exact))
                del lp
        records.extend({"domain": row["domain"], "id": row["id"], "arm": arm, **stats}
                       for arm, stats in totals.items())
    if path is not None:
        with path.open("x") as stream:
            for record in records:
                print(json.dumps(record, allow_nan=False), file=stream)
    return records


def summarize(records, candidates):
    arms = ("plain", "sep_kv", *candidates)
    groups = defaultdict(dict)
    stats = {arm: defaultdict(Counter) for arm in arms}
    for row in records:
        domain, identity, arm = row["domain"], row["id"], row["arm"]
        metrics = {key: value for key, value in row.items() if key not in ("domain", "id", "arm")}
        group = groups[domain, identity]
        if arm in group or metrics["tokens"] <= 0 or not all(math.isfinite(v) for v in metrics.values()):
            raise ValueError(f"Invalid score for {domain}/{identity}/{arm}")
        group[arm] = metrics
        stats[arm][domain].update(metrics)
    macro = np.zeros(len(arms))
    bootstrap = np.zeros((BOOTSTRAPS, len(arms)))
    rng = np.random.default_rng(smoke.SEED)
    for domain in DOMAINS:
        docs = [group for (corpus, _), group in groups.items() if corpus == domain]
        if not docs or any(set(doc) != set(arms) or len({m["tokens"] for m in doc.values()}) != 1 for doc in docs):
            raise ValueError(f"Incomplete paired scores for {domain}")
        for arm in arms:
            totals = stats[arm][domain]
            totals["documents"] = len(docs)
            totals["mean_nll"] = totals["nll"] / totals["tokens"]
            totals["ppl"] = math.exp(totals["mean_nll"])
            if totals.get("target_tokens"):
                totals["target_ppl"] = math.exp(totals["target_nll"] / totals["target_tokens"])
        if domain in OOD:
            nll = np.array([[doc[arm]["nll"] for arm in arms] for doc in docs])
            tokens = np.array([doc["plain"]["tokens"] for doc in docs])
            macro += nll.sum(axis=0) / tokens.sum()
            indices = rng.integers(len(docs), size=(BOOTSTRAPS, len(docs)))
            bootstrap += nll[indices].sum(axis=1) / tokens[indices].sum(axis=1)[:, None]
    macro /= len(OOD)
    bootstrap /= len(OOD)
    comparisons = {}
    for i, reference in enumerate(arms[:2]):
        for j in range(i + 1, len(arms)):
            comparisons[f"{reference}_to_{arms[j]}"] = {
                "gain_nats_per_token": float(macro[i] - macro[j]),
                "paired_ci95": np.quantile(bootstrap[:, i] - bootstrap[:, j], [0.025, 0.975]).tolist(),
            }
    return {"documents": len(groups), "ood_macro_nll": dict(zip(arms, macro.tolist(), strict=True)),
            "per_domain": stats, "paired_improvements": comparisons,
            "bootstrap_samples": BOOTSTRAPS, "bootstrap_seed": smoke.SEED}


def run(receipts, output, smoke_only):
    train, dev, excluded, training, adapter_path = load_inputs(receipts)
    torch.manual_seed(smoke.SEED)
    torch.set_float32_matmul_precision("highest")
    model = load_model()
    adapter = Adapter(model.config.hidden_size).to("cuda").eval().requires_grad_(False)
    adapter.load_state_dict(load_file(adapter_path, device="cuda"))
    gates = make_gates(model.config.hidden_size)
    probe_rows = [dev[0], next(row for row in dev if row["domain"] == "lambada")]
    output.mkdir()
    score(model, adapter, gates, probe_rows, ARMS, output / "zero-init.jsonl", verify_zero=True)
    steps = 1 if smoke_only else CALIBRATION_UPDATES
    summary = fit(model, adapter, gates, train, output, steps)
    write_json(output / "training.json", {
        **summary, "training_sha256": training["input_sha256"], "sep_kv_sha256": smoke.sha256(adapter_path),
        "parameters": {arm: sum(param.numel() for param in gate.parameters()) for arm, gate in gates.items()},
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "seed": smoke.SEED,
        "zero_init_exact_on_dev_fixtures": len(probe_rows),
    })
    if smoke_only:
        score(model, adapter, gates, probe_rows, ARMS, output / "one-update-dev.jsonl")
        return
    print("Scoring development set", flush=True)
    dev_results = summarize(score(model, adapter, gates, dev, ARMS, output / "dev-readouts.jsonl"), ARMS)
    write_json(output / "dev.json", dev_results)
    gains = {arm: dev_results["paired_improvements"][f"sep_kv_to_{arm}"]["gain_nats_per_token"] for arm in ARMS}
    winner = max(ARMS, key=gains.__getitem__)
    selected = winner if gains[winner] > 0 else None
    write_json(output / "selection.json", {
        "selected_arm": selected, "dev_gains_vs_sep_kv": gains, "rule": "highest strictly positive OOD gain",
        "tie_order": ARMS, "dev_sha256": smoke.sha256(excluded[1]), "g1_min_gain": G1_MIN_GAIN,
    })
    if selected is None:
        return
    print(f"Confirming {selected}", flush=True)
    heldout, scope = load_holdout(receipts / "post-loop-gate-heldout", excluded)
    torch.cuda.empty_cache()
    results = summarize(score(model, adapter, gates, heldout, (selected,), output / "heldout-readouts.jsonl"),
                        (selected,))
    improvement = results["paired_improvements"][f"sep_kv_to_{selected}"]
    results.update(
        selected_arm=selected, holdout_sha256=scope["inputs_sha256"],
        g1_pass=improvement["gain_nats_per_token"] >= G1_MIN_GAIN and improvement["paired_ci95"][0] > 0,
    )
    write_json(output / "confirmatory.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.receipts, args.output, args.smoke)
