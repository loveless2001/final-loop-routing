"""Score the packed Stage 2B calibration and apply paired document-level gates."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch
import torch.nn.functional as F

import smoke
from stage2b import Adapter, LATE_K8, LEARNED_ARMS, load_model, packed_states, specialist_state
from stage2b_probe import CALIBRATION_UPDATES, CONTEXT, SEQUENCES_PER_UPDATE


ARMS = ("plain", *LEARNED_ARMS)
OOD = ("wikitext103", "humaneval", "math500", "lambada")
DOMAINS = ("fineweb_edu", *OOD)
BOOTSTRAPS = 10_000


def score_document(model, adapter, arm, row, frequencies, rare_cutoff):
    tokens = torch.tensor([row["tokens"]], device="cuda")
    input_ids, targets = tokens[:, :-1], tokens[:, 1:]
    early, base, cache = packed_states(model, input_ids, arm)
    logp = model.lm_head(base).float().log_softmax(-1)
    if adapter is not None:
        specialist, gate = specialist_state(model, adapter, arm, early, base, cache)
        branch = model.lm_head(specialist).float().log_softmax(-1)
        gate = gate.unsqueeze(-1)
        logp = torch.logaddexp(F.logsigmoid(-gate) + logp, F.logsigmoid(gate) + branch)
    nll = -logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)[0]
    rare = frequencies[targets[0]] <= rare_cutoff
    result = {"tokens": targets.numel(), "nll": float(nll.double().sum()),
              "rare_tokens": int(rare.sum()), "rare_nll": float(nll[rare].double().sum())}
    if row["target_start"] is not None:
        start = row["target_start"] - 1
        correct = logp.argmax(-1)[0, start:].eq(targets[0, start:])
        result.update(target_tokens=targets.size(-1) - start, target_nll=float(nll[start:].double().sum()),
                      target_word_exact=int(correct.all()))
    return {"domain": row["domain"], "id": row["id"], "arm": arm, **result}


def summarize(records, candidate="shared_kv"):
    arms = (*ARMS[:3], candidate)
    by_document = defaultdict(dict)
    per_domain = {arm: defaultdict(Counter) for arm in arms}
    for row in records:
        arm = row["arm"]
        key = row["domain"], row["id"]
        if arm in by_document[key]:
            raise ValueError(f"Duplicate document/arm result for {key}")
        by_document[key][arm] = row
        stats = {k: v for k, v in row.items() if k not in ("domain", "id", "arm")}
        if stats["tokens"] <= 0 or not all(math.isfinite(v) for v in stats.values()):
            raise ValueError(f"Invalid metric for {key}")
        per_domain[arm][row["domain"]].update(stats)
    if any(set(group) != set(arms) or len({row["tokens"] for row in group.values()}) != 1
           for group in by_document.values()):
        raise ValueError("A document is missing a paired arm or has mismatched target counts")

    rng = np.random.default_rng(smoke.SEED)
    bootstrap = np.zeros((BOOTSTRAPS, len(arms)))
    macro = np.zeros(len(arms))
    for domain in OOD:
        groups = [group for (corpus, _), group in by_document.items() if corpus == domain]
        if not groups:
            raise ValueError(f"No documents for {domain}")
        nll = np.array([[group[arm]["nll"] for arm in arms] for group in groups])
        tokens = np.array([group["plain"]["tokens"] for group in groups])
        macro += nll.sum(0) / tokens.sum()
        sample = rng.integers(0, len(groups), size=(BOOTSTRAPS, len(groups)))
        bootstrap += nll[sample].sum(1) / tokens[sample].sum(1)[:, None]
    macro /= len(OOD)
    bootstrap /= len(OOD)

    improvements = {}
    for challenger in ("sep_kv", candidate):
        for reference in ("plain", "readout_mos"):
            i, j = arms.index(reference), arms.index(challenger)
            improvements[f"{reference}_to_{challenger}"] = {
                "gain_nats_per_token": float(macro[i] - macro[j]),
                "paired_ci95": np.quantile(bootstrap[:, i] - bootstrap[:, j], [0.025, 0.975]).tolist(),
            }
    retention = {}
    for reference in ("plain", "readout_mos"):
        sep = improvements[f"{reference}_to_sep_kv"]["gain_nats_per_token"]
        gain = improvements[f"{reference}_to_{candidate}"]["gain_nats_per_token"]
        retention[reference] = gain / sep if sep > 0 else None

    def passes_b1(arm):
        plain = improvements[f"plain_to_{arm}"]
        readout = improvements[f"readout_mos_to_{arm}"]
        return plain["paired_ci95"][0] > 0 and readout["paired_ci95"][0] > 0 and readout["gain_nats_per_token"] >= 0.005

    b1 = passes_b1("sep_kv")
    if candidate == LATE_K8:
        ratio = retention["plain"]
        gates = {"late_k8_B1_pass": passes_b1(candidate),
                 "late_k8_quality_pass": passes_b1(candidate) and ratio is not None and ratio >= 0.7}
    else:
        gates = {"B2_shared_kv_pass": b1 and improvements["plain_to_shared_kv"]["paired_ci95"][0] > 0
                 and all(r is not None and r >= 0.5 for r in retention.values())}

    for arm in arms:
        if set(per_domain[arm]) != set(DOMAINS):
            raise ValueError(f"Incomplete domain coverage for {arm}")
        for stats in per_domain[arm].values():
            stats["mean_nll"] = stats["nll"] / stats["tokens"]
            stats["ppl"] = math.exp(stats["mean_nll"])
            if stats["rare_tokens"]:
                stats["rare_ppl"] = math.exp(stats["rare_nll"] / stats["rare_tokens"])
            if stats["target_tokens"]:
                stats["target_ppl"] = math.exp(stats["target_nll"] / stats["target_tokens"])
    return {"documents": len(by_document), "ood_macro_nll": dict(zip(arms, macro.tolist(), strict=True)),
            "per_domain": per_domain, "paired_improvements": improvements, "retention": retention,
            "B1_separate_kv_pass": b1, **gates, "bootstrap_samples": BOOTSTRAPS,
            "bootstrap_seed": smoke.SEED}


@torch.inference_mode()
def run(training, manifest, receipt):
    training_summary = json.loads((receipt / "summary.json").read_bytes())
    updates = smoke.json_lines((receipt / "updates.jsonl").read_bytes())
    if training_summary.get("calibration_eval_sha256") != smoke.sha256(manifest):
        raise ValueError("Evaluation manifest differs from the recorded calibration scope")
    if not training_summary["packed_only"] or training_summary["updates"] != CALIBRATION_UPDATES:
        raise ValueError("Evaluation needs the full packed calibration")
    if len(updates) != CALIBRATION_UPDATES * len(LEARNED_ARMS):
        raise ValueError("Incomplete optimizer transcript")
    for arm in LEARNED_ARMS:
        if [r["step"] for r in updates if r["arm"] == arm] != list(range(1, CALIBRATION_UPDATES + 1)):
            raise ValueError(f"Wrong update sequence for {arm}")
        if training_summary["arms"][arm]["trained_tokens"] != CALIBRATION_UPDATES * CONTEXT * SEQUENCES_PER_UPDATE:
            raise ValueError(f"Wrong training target count for {arm}")
    manifest_rows = smoke.json_lines(manifest.read_bytes())
    if len(manifest_rows) != 268 or sum(len(r["tokens"]) - 1 for r in manifest_rows) != 41_210:
        raise ValueError("Wrong evaluation target count")

    train_manifest = training / "train.jsonl"
    if training_summary["training"]["input_sha256"] != smoke.sha256(train_manifest):
        raise ValueError("Training manifest differs from the completed run")
    training_rows = smoke.json_lines(train_manifest.read_bytes())
    torch.set_float32_matmul_precision("highest")
    model = load_model()
    frequencies = np.bincount([token for row in training_rows for token in row["tokens"][1:]],
                              minlength=model.config.vocab_size)
    observed = np.sort(frequencies[frequencies > 0])
    rare_cutoff = int(observed[math.ceil(0.1 * len(observed)) - 1])
    counts = torch.tensor(frequencies, device="cuda")

    checkpoint_digests, records = {}, []
    with (receipt / "calibration-readouts.jsonl").open("x", buffering=1) as stream:
        for arm in ARMS:
            adapter = None
            if arm != "plain":
                checkpoint = receipt / f"{arm}.safetensors"
                adapter = Adapter(model.config.hidden_size).to("cuda").eval()
                adapter.load_state_dict(load_file(checkpoint, device="cuda"))
                checkpoint_digests[arm] = smoke.sha256(checkpoint)
            for row in manifest_rows:
                result = score_document(model, adapter, arm, row, counts, rare_cutoff)
                records.append(result)
                print(json.dumps(result), file=stream)
            print("Evaluated", arm, len(manifest_rows), flush=True)

    verdict = summarize(records)
    verdict.update(heldout_sha256=smoke.sha256(manifest), checkpoint_sha256=checkpoint_digests,
                   rare_training_type_count_cutoff=rare_cutoff,
                   cached_decode_gate_passed=training_summary["cached_decode_gate_passed"])
    (receipt / "calibration.json").write_text(json.dumps(verdict, indent=2) + "\n")
    print(json.dumps({k: verdict[k] for k in ("ood_macro_nll", "B1_separate_kv_pass", "B2_shared_kv_pass")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    run(args.training, args.manifest, args.receipt)
