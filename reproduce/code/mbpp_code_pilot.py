"""Freeze MBPP inputs and train matched singleton Code adapters."""

import argparse
import ast
import json
from pathlib import Path
import random

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
from safetensors.torch import save_file
import torch
from torch import nn
from transformers import AutoTokenizer

import smoke
from gsm8k_adaptation import WARMUP, fit, initial_equivalence, load_inputs, make_lora, write_json
from prepare_gsm8k_adaptation import GENERAL_DOMAINS, TRAIN_EXAMPLES
from stage2a import MODEL
from stage2b import Adapter, load_model
from stage2b_probe import CONTEXT, SEQUENCES_PER_UPDATE


CODE_REVISION = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
DATASET = "google-research-datasets/mbpp"
MIXED_COUNT = 24
PROSE_TOKENS = 64


def source_rows(metadata, kind):
    data = metadata["mbpp"]["files"][kind]
    path = Path(hf_hub_download(DATASET, data["file"], revision=CODE_REVISION, repo_type="dataset"))
    if smoke.sha256(path) != data["sha256"]:
        raise ValueError(f"Pinned MBPP bytes changed for {kind}")
    return pq.read_table(path).to_pylist()


def code_record(tokenizer, source, split):
    description = source.get("text", source.get("prompt", "")).strip()
    checks = source["test_list"]
    if len(checks) < 2:
        raise ValueError("MBPP problem has no checks held back from the prompt")
    prompt = "Write Python code for the following task. Output only Python code.\n"
    prompt += f"Task: {description}\nExample:\n{checks[0]}\nCode:\n"
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    code = source["code"].strip() + "\n"
    try:
        ast.parse(code)
    except SyntaxError:
        return None
    tokens = prefix + tokenizer.encode(code, add_special_tokens=False) + [tokenizer.eos_token_id]
    if len(tokens) > CONTEXT:
        return None
    return {
        "id": f"{split}/{source['task_id']}", "tokens": tokens, "prompt_length": len(prefix),
        "hidden_checks": checks[1:], "setup": source.get("test_setup_code") or "\n".join(source.get("test_imports", [])),
    }


def mixed_records(tokenizer, math, code, general):
    separator = tokenizer.encode("\n\n", add_special_tokens=False)
    prose_groups = {domain: [r for r in general if r["domain"] == domain] for domain in GENERAL_DOMAINS}
    for i, (program, question) in enumerate(zip(code[:MIXED_COUNT], math[:MIXED_COUNT], strict=True)):
        domain = GENERAL_DOMAINS[i % len(GENERAL_DOMAINS)]
        offset = 2 * (i // len(GENERAL_DOMAINS))
        intro, outro = prose_groups[domain][offset:offset + 2]
        opening, closing = (row["tokens"][:PROSE_TOKENS] for row in (intro, outro))
        for row in (program, question):
            if row["tokens"][-1] != tokenizer.eos_token_id:
                raise ValueError("Cannot strip the end token from a mixed document")
        code_start = len(opening) + len(separator)
        code_end = code_start + len(program["tokens"]) - 1
        math_start = code_end + len(separator)
        math_end = math_start + len(question["tokens"]) - 1
        suffix_start = math_end + len(separator)
        tokens = opening + separator + program["tokens"][:-1] + separator + question["tokens"][:-1] + separator + closing
        yield {
            "id": f"mixed/{i:02d}", "tokens": tokens,
            "sources": {"prefix": [domain, intro["id"]], "code": program["id"], "math": question["id"],
                        "suffix": [domain, outro["id"]]},
            "regions": {
                "prefix_prose": [1, len(opening)],
                "code_solution": [code_start + program["prompt_length"], code_end],
                "math_solution": [math_start + question["prompt_length"], math_end],
                "suffix_prose": [suffix_start, len(tokens)],
                "into_code_16": [code_start, code_start + 16],
                "into_math_16": [math_start, math_start + 16],
                "back_to_prose_16": [suffix_start, suffix_start + 16],
            },
        }


def prepare(audit_path, math_inputs, output):
    audit = json.loads(audit_path.read_bytes())
    if audit["mbpp"]["revision"] != CODE_REVISION or audit["mbpp"]["dataset"] != DATASET:
        raise ValueError("The source screen names a different MBPP revision")
    _, math_test, general, parent = load_inputs(math_inputs)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    eligible = set(audit["eligible_train_ids"])
    raw = {
        "train": [r for r in source_rows(audit, "mbpp-train") if f"mbpp-train/{r['task_id']}" in eligible],
        "test": source_rows(audit, "mbpp-test"),
    }
    if len(raw["train"]) != len(eligible):
        raise ValueError("Missing source-selected training problems")
    prepared, exclusions = {}, {}
    for split, records in raw.items():
        prepared[split], exclusions[split] = [], []
        for source in records:
            row = code_record(tokenizer, source, split)
            if row is None:
                exclusions[split].append(source["task_id"])
            else:
                prepared[split].append(row)
    train_ids = {r["id"].split("/")[-1] for r in prepared["train"]}
    test_ids = {r["id"].split("/")[-1] for r in prepared["test"]}
    if train_ids & test_ids or min(len(train_ids), len(test_ids)) < MIXED_COUNT:
        raise ValueError("The prepared train and test splits overlap or are too small")
    rng = random.Random(smoke.SEED)
    sampled = []
    while len(sampled) < TRAIN_EXAMPLES:
        epoch = prepared["train"].copy()
        rng.shuffle(epoch)
        sampled.extend(epoch)
    train = sampled[:TRAIN_EXAMPLES]
    test = sorted(prepared["test"], key=lambda row: int(row["id"].split("/")[-1]))
    mixed = list(mixed_records(tokenizer, math_test, test, general))
    output.mkdir()
    files = {"train.jsonl": train, "test.jsonl": test, "mixed.jsonl": mixed}
    for name, rows in files.items():
        with (output / name).open("x") as stream:
            for row in rows:
                print(json.dumps(row), file=stream)
    write_json(output / "provenance.json", {
        "dataset": DATASET, "revision": CODE_REVISION, "source_audit_sha256": smoke.sha256(audit_path),
        "input_sha256": {name: smoke.sha256(output / name) for name in files},
        "math_and_general_sha256": parent["sha256"], "eligible_train_tasks": len(train_ids),
        "unique_train_tasks_used": len({r["id"] for r in train}),
        "training_examples": len(train), "training_targets": sum(len(r["tokens"]) - r["prompt_length"] for r in train),
        "test_tasks": len(test_ids), "excluded_by_context_or_syntax": exclusions, "mixed_documents": len(mixed),
        "context": CONTEXT, "seed": smoke.SEED, "hidden_checks_used_in_input": False,
    })


def load_code(inputs):
    meta = json.loads((inputs / "provenance.json").read_bytes())
    for name, fingerprint in meta["input_sha256"].items():
        if smoke.sha256(inputs / name) != fingerprint:
            raise ValueError(f"Code input changed for {name}")
    train, test, mixed = (smoke.json_lines((inputs / name).read_bytes())
                          for name in ("train.jsonl", "test.jsonl", "mixed.jsonl"))
    return train, test, mixed, meta


def train_local(inputs, output, smoke_only, *, short_epoch=False):
    train, _, _, meta = load_code(inputs)
    if len(train) != TRAIN_EXAMPLES:
        raise ValueError("Unexpected Code training example count")
    if short_epoch:
        train = train[:320]
        if len({row["id"] for row in train}) != 320:
            raise ValueError("Short Code run requires 320 unique problems")
    warmup = 4 if short_epoch else WARMUP
    expected_targets = sum(len(row["tokens"]) - row["prompt_length"] for row in train)
    if not short_epoch and expected_targets != meta["training_targets"]:
        raise ValueError("Unexpected full Code target count")
    torch.manual_seed(smoke.SEED)
    torch.set_float32_matmul_precision("highest")
    model = load_model()
    adapter = Adapter(model.config.hidden_size).to("cuda")
    nn.init.zeros_(adapter.down.weight)
    modules = {"sep_kv": adapter, "lora": make_lora(model)}
    sizes = {arm: sum(param.numel() for param in module.parameters()) for arm, module in modules.items()}
    if sizes != {"sep_kv": 2_101_249, "lora": 2_101_248}:
        raise ValueError(f"Unexpected Code train parameter counts {sizes}")
    output.mkdir()
    initial_equivalence(model, modules, train[:2], output)
    updates = 1 if smoke_only else len(train) // SEQUENCES_PER_UPDATE
    training = {}
    with (output / "updates.jsonl").open("x", buffering=1) as stream:
        for arm, module in modules.items():
            print(f"Training Code {arm}", flush=True)
            result = fit(model, arm, module, train, stream, updates, warmup_updates=warmup)
            save_file({k: v.detach().cpu().contiguous() for k, v in module.state_dict().items()},
                      output / f"{arm}.safetensors")
            if not smoke_only and result["solution_targets"] != expected_targets:
                raise ValueError("Code optimizer did not consume the full frozen budget")
            training[arm] = result
    write_json(output / "training.json", {
        "arms": training, "parameters": sizes, "input_sha256": meta["input_sha256"],
        "scheduled_examples": len(train), "scheduled_targets": expected_targets, "warmup_updates": warmup,
        "unique_scheduled_tasks": len({row["id"] for row in train}), "short_epoch": short_epoch,
        "checkpoint_sha256": {arm: smoke.sha256(output / f"{arm}.safetensors") for arm in modules},
        "frozen_parameters_received_gradients": False, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    for name in ("source_audit", "math_inputs", "output"):
        prep.add_argument(name, type=Path)
    train = commands.add_parser("train")
    train.add_argument("inputs", type=Path)
    train.add_argument("output", type=Path)
    train.add_argument("--smoke", action="store_true")
    train.add_argument("--short-epoch", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.source_audit, args.math_inputs, args.output)
    else:
        train_local(args.inputs, args.output, args.smoke, short_epoch=args.short_epoch)
