"""Inputs and evidence checks for the unmodified LoopAhead greedy smoke."""

import hashlib
import json
import math
from pathlib import Path

LOOPAHEAD = "562719e77e944e9e3df2365a98dcd54c3b8cf51c"
LOOPSPEC = "41aa710ed7c9ce908cffa03597be5d1df19d7b56"
OURO = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
OURO_MODEL = "ByteDance/Ouro-1.4B"
OURO_WEIGHTS_SHA256 = "58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af"
GSM8K = "e53f048856ff4f594e959d75785d2c2d37b678ee"
TASK = "gsm8k"
SEED = 271828
COUNT = 8
METHODS = ("ar", "loopspec", "ours")
UPSTREAM_CONFIG = "configs/models/ouro_1p4b.json"
UPSTREAM_INPUTS = "work/ouro_1p4b/evaluation_inputs.jsonl"
WEIGHT_FILE = "model.safetensors"
MODEL_CODE_FILES = (
    "config.json", "configuration_ouro.py", "modeling_ouro.py", "merges.txt",
    "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_lines(data):
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def verify_results(inputs, output):
    """Require one complete result per method and bit-for-bit token ID parity."""
    prompts = json_lines(inputs)
    ids = [str(row["sample_id"]) for row in prompts]
    if len(ids) != COUNT or len(set(ids)) != COUNT:
        raise ValueError(f"Expected {COUNT} distinct frozen prompt IDs, got {ids!r}")
    by_id = {sample_id: {} for sample_id in ids}
    for item in json_lines(output):
        sample_id = str(item["sample_id"])
        if (
            sample_id not in by_id or item["task"] != TASK or item["model"] != "ouro_1p4b"
            or item["temperature"] != 0 or item["sampling_seed"] != SEED
        ):
            raise ValueError(f"Unexpected smoke result for {sample_id}")
        for method, result in item["results"].items():
            if method not in METHODS or method in by_id[sample_id]:
                raise ValueError(f"Unexpected or duplicate method {method} for {sample_id}")
            tokens = result["token_ids"]
            if not tokens or any(type(token) is not int or token < 0 for token in tokens):
                raise ValueError(f"Invalid token IDs for {sample_id}, {method}")
            by_id[sample_id][method] = tokens

    for sample_id, results in by_id.items():
        if set(results) != set(METHODS):
            raise ValueError(f"Incomplete results for {sample_id}: {sorted(results)}")
        baseline = results["ar"]
        for method in METHODS[1:]:
            tokens = results[method]
            if tokens != baseline:
                offset = next(
                    (i for i, pair in enumerate(zip(baseline, tokens)) if pair[0] != pair[1]),
                    min(len(baseline), len(tokens)),
                )
                raise ValueError(
                    f"Greedy mismatch for {sample_id}, {method}, output offset {offset}: "
                    f"AR {baseline[offset:offset + 1]}, candidate {tokens[offset:offset + 1]}"
                )
    return {"sample_ids": ids, "parity_by_method": {method: COUNT for method in METHODS[1:]}}


def decode_timings(output):
    totals = {method: [0, 0.0] for method in METHODS}
    for item in json_lines(output):
        for method, result in item["results"].items():
            seconds = result.get("decode_seconds")
            tokens = result.get("decode_tokens")
            if type(tokens) is int and tokens >= 0 and type(seconds) in (float, int):
                if seconds >= 0 and math.isfinite(seconds):
                    totals[method][0] += tokens
                    totals[method][1] += seconds
    return {
        method: {"decode_tokens": tokens, "decode_seconds": seconds, "tok_per_second": tokens / seconds}
        for method, (tokens, seconds) in totals.items() if seconds > 0
    }
