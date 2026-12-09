"""Freeze a small adapter-training corpus and run the bounded Stage 2B probe."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

import smoke
from stage2a import MODEL
from stage2b import (Adapter, LATE_K8, LATE_SUFFIX, LEARNED_ARMS, adapter_optimizer, check_full_loop,
                     load_model, mixture_loss, packed_states, separate_final, token_positions)


SOURCE = "HuggingFaceFW/fineweb-edu@87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT/001_00000.parquet"
CONTEXT = 256
SEQUENCES_PER_UPDATE = 16
UPDATES = 64
WARMUP = 6
CALIBRATION_UPDATES = 512
CALIBRATION_WARMUP = 32
LR = 0.0003


def prepare(reserved_manifest, destination):
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    excluded = smoke.json_lines(reserved_manifest.read_bytes())
    document_ids = {r["id"] for r in excluded if r["domain"] == "fineweb_edu"}
    document_hashes = {r["source_sha256"] for r in excluded}
    target = UPDATES * SEQUENCES_PER_UPDATE
    enough = []
    with HfFileSystem().open("datasets/" + SOURCE, "rb") as file:
        batches = pq.ParquetFile(file).iter_batches(batch_size=64, columns=["id", "text"], use_threads=False)
        for batch in batches:
            for row in batch.to_pylist():
                doc_id, article = row["id"], row["text"].rstrip()
                fingerprint = sha256(article.encode()).hexdigest()
                if doc_id in document_ids or fingerprint in document_hashes:
                    continue
                document_ids.add(doc_id)
                document_hashes.add(fingerprint)
                ids = tokenizer.encode(article, add_special_tokens=False)
                for offset in range(0, len(ids) - CONTEXT, CONTEXT + 1):
                    enough.append({"id": doc_id, "source_sha256": fingerprint, "offset": offset,
                                   "tokens": ids[offset:offset + CONTEXT + 1]})
                    if len(enough) == target:
                        break
                if len(enough) == target:
                    break
            if len(enough) == target:
                break
        batches.close()
    if len(enough) != target:
        raise ValueError(f"Expected {target} sequences, collected {len(enough)}")
    destination.mkdir(parents=True)
    training = destination / "train.jsonl"
    with training.open("x") as stream:
        for item in enough:
            print(json.dumps(item), file=stream)
    metadata = {"source": SOURCE, "input_sha256": smoke.sha256(training),
                "excluded_manifest_sha256": smoke.sha256(reserved_manifest), "sequences": target,
                "training_documents": len({row["id"] for row in enough}),
                "targets_per_sequence": CONTEXT, "training_tokens_per_arm": CONTEXT * target}
    (destination / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)


def load_rows(training, reserved, size=UPDATES):
    manifest = training / "train.jsonl"
    provenance = json.loads((training / "provenance.json").read_bytes())
    train_bytes, reserved_bytes = manifest.read_bytes(), reserved.read_bytes()
    if provenance["input_sha256"] != sha256(train_bytes).hexdigest():
        raise ValueError("Training input digest differs from the prepared probe")
    if provenance["excluded_manifest_sha256"] != sha256(reserved_bytes).hexdigest():
        raise ValueError("The evaluation slice differs from the reserved documents")
    rows = smoke.json_lines(train_bytes)
    excluded = smoke.json_lines(reserved_bytes)
    if len(rows) != size * SEQUENCES_PER_UPDATE or any(len(row["tokens"]) != CONTEXT + 1 for row in rows):
        raise ValueError("Unexpected Stage 2B training shape")
    if len(rows) != len({(r["id"], r["offset"]) for r in rows}):
        raise ValueError("Duplicate training sequence identities")
    if {r["id"] for r in rows} & {r["id"] for r in excluded if r["domain"] == "fineweb_edu"}:
        raise ValueError("A reserved FineWeb document overlaps training")
    if {r["source_sha256"] for r in rows} & {r["source_sha256"] for r in excluded}:
        raise ValueError("A reserved document matches training content")
    return rows, excluded, provenance


@torch.inference_mode()
def evaluate(model, adapter, arm, rows):
    from collections import Counter, defaultdict

    totals = defaultdict(Counter)
    for row in rows:
        tokens = torch.tensor([row["tokens"]], device="cuda")
        nll = mixture_loss(model, adapter, arm, tokens)
        count = tokens.numel() - 1
        totals[row["domain"]].update(nll=float(nll) * count, tokens=count)
    return {domain: {**stats, "mean_nll": stats["nll"] / stats["tokens"]} for domain, stats in totals.items()}


def calibration_inputs(training, diagnostic, calibration_eval):
    combined = training / "exclusions.jsonl"
    if combined.read_bytes() != diagnostic.read_bytes() + calibration_eval.read_bytes():
        raise ValueError("Calibration must reserve both the diagnostic and the fresh evaluation slice")
    return load_rows(training, combined, size=CALIBRATION_UPDATES)


def load_late_heldout(training, diagnostic, calibration_eval, manifest):
    meta = json.loads((manifest.parent / "provenance.json").read_bytes())
    expected = {"inputs_sha256": manifest, "training_sha256": training / "train.jsonl",
                "diagnostic_sha256": diagnostic, "earlier_evaluation_sha256": calibration_eval}
    for field, path in expected.items():
        if meta[field] != smoke.sha256(path):
            raise ValueError(f"Late-branch input digest differs for {field}")
    rows = smoke.json_lines(manifest.read_bytes())
    previous = smoke.json_lines((training / "exclusions.jsonl").read_bytes())
    train = smoke.json_lines((training / "train.jsonl").read_bytes())
    ids = {(r["domain"], r["id"]) for r in rows}
    hashes = {r["source_sha256"] for r in rows}
    if len(ids) != len(rows) or len(hashes) != len(rows):
        raise ValueError("Duplicate late-branch evaluation document")
    if ids & ({(r["domain"], r["id"]) for r in previous} | {("fineweb_edu", r["id"]) for r in train}):
        raise ValueError("Late-branch evaluation document identity overlaps a prior split")
    if hashes & {r["source_sha256"] for r in previous + train}:
        raise ValueError("Late-branch evaluation document content overlaps a prior split")
    return rows, meta


@torch.inference_mode()
def check_late_split(model, heldout):
    checks = []
    for index in (0, 61):
        row = heldout[index]
        tokens = torch.tensor([row["tokens"][:16]], device="cuda")
        boundary, base, _ = packed_states(model, tokens, LATE_K8)
        positions, rope = token_positions(model, boundary)
        suffix = separate_final(model, boundary, positions, rope,
                                first_layer=model.config.num_hidden_layers - LATE_SUFFIX)
        torch.testing.assert_close(suffix, base, atol=0, rtol=0)
        checks.append({"id": row["id"], "suffix_layers": LATE_SUFFIX, "zero_offset_packed_matches_stock": True})
    return checks


def run(training, reserved, destination, updates, microbatch, packed_only, calibration_eval=None, late_eval=None):
    from importlib.metadata import version

    from safetensors.torch import save_file

    calibration = calibration_eval is not None
    if late_eval is not None and not calibration:
        raise ValueError("The late branch needs the matched calibration training manifest")
    if calibration:
        if not packed_only:
            raise ValueError("Calibration scope is packed training and evaluation")
        rows, _, provenance = calibration_inputs(training, reserved, calibration_eval)
        heldout = smoke.json_lines(reserved.read_bytes())
    else:
        rows, heldout, provenance = load_rows(training, reserved)
    if late_eval is not None:
        _, late_scope = load_late_heldout(training, reserved, calibration_eval, late_eval)
    warmup = CALIBRATION_WARMUP if calibration else WARMUP
    full = updates == (CALIBRATION_UPDATES if calibration else UPDATES)
    probe_eval = full and not calibration
    torch.manual_seed(smoke.SEED)
    torch.set_float32_matmul_precision("highest")
    model = load_model()
    destination.mkdir(parents=True)
    initial = Adapter(model.config.hidden_size).to("cuda")
    summary = {"model_revision": smoke.OURO, "training": provenance, "updates": updates,
               "warmup_updates": warmup, "microbatch_sequences": microbatch,
               "targets_per_update": SEQUENCES_PER_UPDATE * CONTEXT,
               "learning_rate": LR, "gpu": torch.cuda.get_device_name(0), "torch": version("torch"),
               "optimizer": "AdamW", "seed": smoke.SEED, "packed_only": packed_only, "arms": {}}
    if calibration:
        summary["calibration_eval_sha256"] = smoke.sha256(calibration_eval)
    if late_eval is not None:
        summary.update(late_heldout_sha256=late_scope["inputs_sha256"], suffix_layers=LATE_SUFFIX,
                       cached_decode_gate_passed=None)
    if full:
        if late_eval is not None:
            checks = check_late_split(model, heldout)
        else:
            checks = []
            for index in (0, 61):
                tokens = torch.tensor([heldout[index]["tokens"][:16]], device="cuda")
                checks.extend(check_full_loop(model, tokens, heldout[index]["domain"]))
        (destination / "equivalence.json").write_text(json.dumps(checks, indent=2) + "\n")
        if late_eval is None:
            summary["cached_decode_gate_passed"] = all(check["passed"] for check in checks)
            required_checks = [check for check in checks if not packed_only or check["dtype"] == "torch.float32"]
            if not all(check["passed"] for check in required_checks):
                raise ValueError("The required full-loop equivalence gate failed before the feasibility probe")
        if probe_eval:
            summary["plain"] = evaluate(model, None, "plain", heldout)
    with (destination / "updates.jsonl").open("x", buffering=1) as stream:
        for arm in ((LATE_K8,) if late_eval is not None else LEARNED_ARMS):
            adapter = Adapter(model.config.hidden_size).to("cuda")
            adapter.load_state_dict(initial.state_dict())
            optimizer = adapter_optimizer(adapter, lr=LR)
            result = summary["arms"][arm] = {}
            if probe_eval:
                result["evaluation_before"] = evaluate(model, adapter, arm, heldout)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = perf_counter()
            for step in range(updates):
                learning_rate = LR * min((step + 1) / warmup, 1.0)
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate
                optimizer.zero_grad(set_to_none=True)
                nll = torch.zeros((), device="cuda")
                telemetry = {}
                start = step * SEQUENCES_PER_UPDATE
                examples = rows[start:start + SEQUENCES_PER_UPDATE]
                for index in range(0, SEQUENCES_PER_UPDATE, microbatch):
                    tokens = torch.tensor([r["tokens"] for r in examples[index:index + microbatch]], device="cuda")
                    loss = mixture_loss(model, adapter, arm, tokens, telemetry if index == 0 else None)
                    loss = loss * (microbatch / SEQUENCES_PER_UPDATE)
                    loss.backward()
                    nll += loss.detach()
                gradient = nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
                if not nll.isfinite() or not gradient > 0 or any(p.grad is not None for p in model.parameters()):
                    raise ValueError(f"Invalid optimizer step {step + 1} for {arm}")
                optimizer.step()
                print(json.dumps({"arm": arm, "step": step + 1, "nll": float(nll),
                                  "grad_norm": float(gradient), "learning_rate": learning_rate,
                                  **telemetry}), file=stream)
            torch.cuda.synchronize()
            elapsed = perf_counter() - started
            trained_tokens = updates * SEQUENCES_PER_UPDATE * CONTEXT
            result.update(seconds=elapsed, trained_tokens=trained_tokens, tokens_per_second=trained_tokens / elapsed,
                          peak_allocated_bytes=torch.cuda.max_memory_allocated())
            if probe_eval:
                result["evaluation_after"] = evaluate(model, adapter, arm, heldout)
            save_file({name: weight.cpu().contiguous() for name, weight in adapter.state_dict().items()},
                      destination / f"{arm}.safetensors")
            print(arm, elapsed, flush=True)
            del optimizer, adapter
    (destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    freeze = commands.add_parser("prepare")
    freeze.add_argument("reserved", type=Path)
    freeze.add_argument("destination", type=Path)
    train = commands.add_parser("run")
    train.add_argument("training", type=Path)
    train.add_argument("reserved", type=Path)
    train.add_argument("destination", type=Path)
    train.add_argument("--updates", type=int)
    train.add_argument("--microbatch", type=int, choices=(1, 2, 4, 8, 16), default=4)
    train.add_argument("--packed-only", action="store_true",
                       help="Run full packed training and evaluation as a feasibility probe, with FP32 equivalence required.")
    train.add_argument("--calibration-eval", type=Path,
                       help="Use the reserved evaluation slice for the sealed 512-update calibration.")
    train.add_argument("--late-k8-eval", type=Path,
                       help="Train the eight-layer specialist with a separate sealed evaluation manifest.")
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.reserved, args.destination)
    else:
        cap = CALIBRATION_UPDATES if args.calibration_eval else UPDATES
        updates = cap if args.updates is None else args.updates
        if not 1 <= updates <= cap:
            parser.error(f"--updates must be in [1, {cap}]")
        run(args.training, args.reserved, args.destination, updates, args.microbatch,
            args.packed_only, args.calibration_eval, args.late_k8_eval)
