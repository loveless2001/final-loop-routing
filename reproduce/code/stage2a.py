"""Frozen Ouro readouts and a reference implementation of shared-prefix attention."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys
from time import perf_counter

import torch
import torch.nn.functional as F

import smoke


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / ".upstream/LoopAhead/assets"
MODEL = ASSETS / "models/Ouro-1.4B"
ROWS_PER_DOMAIN = 16
WINDOW = 192
WIKI = ("Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3",
        "wikitext-103-raw-v1/test-00000-of-00001.parquet")
LAMBADA = ("EleutherAI/lambada_openai", "900124bf3b8235c6daf21033af9948b3f07346c4",
           "data/lambada_test.jsonl")
FINEWEB = "HuggingFaceFW/fineweb-edu@87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT/000_00000.parquet"


def prepare(fineweb, output):
    from datasets import load_from_disk
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)

    def pinned(source):
        repo, revision, path = source
        return Path(hf_hub_download(repo, path, revision=revision, repo_type="dataset"))

    def docs():
        for row in smoke.json_lines(fineweb.read_bytes()):
            yield "fineweb_edu", row["id"], row["text"], 128
        for i, row in enumerate(pq.read_table(pinned(WIKI), columns=["text"]).to_pylist()):
            yield "wikitext103", str(i), row["text"], 128
        for row in load_from_disk(ASSETS / "datasets/humaneval")["test"]:
            yield "humaneval", row["task_id"], row["prompt"] + row["canonical_solution"], 48
        for row in load_from_disk(ASSETS / "datasets/math500")["test"]:
            yield "math500", row["unique_id"], row["problem"] + "\n" + row["solution"], 128
        lambada = pinned(LAMBADA)
        if smoke.sha256(lambada) != "4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226":
            raise ValueError("Unexpected LAMBADA release checksum")
        for i, row in enumerate(smoke.json_lines(lambada.read_bytes())):
            yield "lambada", str(i), row["text"], 16

    counts, rows = Counter(), []
    for domain, identity, text, minimum in docs():
        if counts[domain] == ROWS_PER_DOMAIN:
            continue
        text = text.rstrip()
        tokens = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, target_start = tokens.input_ids, None
        if len(ids) < minimum:
            continue
        if domain == "lambada":
            if len(ids) > WINDOW:
                continue
            target = re.search(r"\S+$", text)
            target_start = next(i for i, (_, end) in enumerate(tokens.offset_mapping) if end > target.start())
            if target_start < 1:
                raise ValueError("LAMBADA target lacks context")
        rows.append({"domain": domain, "id": identity, "tokens": ids[:WINDOW],
                     "target_start": target_start, "source_sha256": sha256(text.encode()).hexdigest()})
        counts[domain] += 1
    if counts != dict.fromkeys(("fineweb_edu", "wikitext103", "humaneval", "math500", "lambada"), ROWS_PER_DOMAIN):
        raise ValueError(f"Did not build all frozen corpus slices: {counts}")
    with output.open("x") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=stream)


def mask_attention(q, general_k, general_v, self_k, self_v):
    length = q.size(-2)
    prefix = torch.ones((length, length), device=q.device, dtype=torch.bool).tril(diagonal=-1)
    diagonal = torch.eye(length, device=q.device, dtype=torch.bool)
    mask = torch.cat((prefix, diagonal), dim=-1)
    key = torch.cat((general_k, self_k), dim=-2)
    value = torch.cat((general_v, self_v), dim=-2)
    return F.scaled_dot_product_attention(q.float(), key.float(), value.float(), attn_mask=mask).to(q.dtype)


def cache_attention(q, prefix_k, prefix_v, self_k, self_v):
    key = torch.cat((prefix_k, self_k), dim=-2)
    value = torch.cat((prefix_v, self_v), dim=-2)
    return F.scaled_dot_product_attention(q.float(), key.float(), value.float()).to(q.dtype)


def lse_attention(q, general_k, general_v, self_k, self_v):
    q, output_dtype = q.float(), q.dtype
    scale = q.size(-1) ** -0.5
    prefix_scores = (q @ general_k.float().transpose(-1, -2)) * scale
    length = q.size(-2)
    invalid = torch.ones((length, length), device=q.device, dtype=torch.bool).triu()
    prefix_scores = prefix_scores.masked_fill(invalid, -torch.inf)
    self_scores = (q * self_k.float()).sum(-1, keepdim=True) * scale
    log_normalizer = torch.logaddexp(prefix_scores.logsumexp(-1, keepdim=True), self_scores)
    result = (prefix_scores - log_normalizer).exp() @ general_v.float()
    return (result + (self_scores - log_normalizer).exp() * self_v.float()).to(output_dtype)


def check_attention(q, general_k, general_v, self_k, self_v, name):
    batched = mask_attention(q, general_k, general_v, self_k, self_v)
    cache_k, cache_v = torch.empty_like(general_k), torch.empty_like(general_v)
    steps = []
    for t in range(q.size(-2)):
        steps.append(cache_attention(q[:, :, t:t + 1], cache_k[:, :, :t], cache_v[:, :, :t],
                                     self_k[:, :, t:t + 1], self_v[:, :, t:t + 1]))
        cache_k[:, :, t] = general_k[:, :, t]
        cache_v[:, :, t] = general_v[:, :, t]
    serial = torch.cat(steps, dim=-2)
    merged = lse_attention(q, general_k, general_v, self_k, self_v)
    limit = 1e-6 if q.dtype == torch.float32 else 1e-3
    eq = lambda left, right: float((left.float() - right.float()).abs().max())
    errors = {"mask_vs_cache": eq(batched, serial), "lse_vs_cache": eq(merged, serial)}
    if q.size(-2) > 1:
        changed = self_v.clone()
        changed[..., 0, :] += 3
        perturbed = mask_attention(q, general_k, general_v, self_k, changed)
        errors["earlier_specialist_leak"] = eq(perturbed[..., 1:, :], batched[..., 1:, :])
    if max(errors.values()) > limit:
        raise ValueError(f"{name} exceeded {limit}: {errors}")
    return {"case": name, "dtype": str(q.dtype), "shape": list(q.shape), "atol": limit, **errors}


def projected_attention(model, tokens):
    """Use real first-block projections and RoPE at the input to loop 4."""
    from transformers.cache_utils import DynamicCache

    # Give the pinned Transformers cache one entry per Ouro layer/loop pair.
    general_cache = DynamicCache()
    general_cache.append_new_layers(model.config.num_hidden_layers * model.config.total_ut_steps - 1)
    outputs, states, _ = model.model(tokens, use_cache=True, past_key_values=general_cache)
    h = states[2]
    layer = model.model.layers[0]
    attn = layer.self_attn
    rotary = sys.modules[type(attn).__module__].apply_rotary_pos_emb
    positions = torch.arange(tokens.size(-1), device=tokens.device).unsqueeze(0)
    cos, sin = model.model.rotary_emb(h, positions)
    specialist = layer.input_layernorm(h + 0.08 * torch.randn_like(h))

    def heads(projected):
        return projected.view(*h.shape[:-1], -1, attn.head_dim).transpose(1, 2)

    q, k = rotary(heads(attn.q_proj(specialist)), heads(attn.k_proj(specialist)), cos, sin)
    v = heads(attn.v_proj(specialist))
    final_offset = 3 * model.config.num_hidden_layers
    general_k = outputs.past_key_values.layers[final_offset].keys
    general_v = outputs.past_key_values.layers[final_offset].values
    return [check_attention(*(x.to(dtype) for x in (q, general_k, general_v, k, v)), "ouro_loop4_layer0")
            for dtype in (torch.float32, torch.bfloat16)]


def readouts(model, rows, destination):
    domains = defaultdict(lambda: [Counter() for _ in range(4)])
    first = rows[0]
    token_ids = torch.tensor([first["tokens"]], device="cuda")
    _, hidden, _ = model.model(token_ids, use_cache=False)
    expected = model(token_ids, use_cache=False).logits
    torch.testing.assert_close(model.lm_head(hidden[-1]), expected, rtol=0, atol=0)
    del hidden, expected
    torch.cuda.synchronize()
    started = perf_counter()
    with (destination / "readouts.jsonl").open("x", buffering=1) as stream:
        for row in rows:
            ids = torch.tensor([row["tokens"]], device="cuda")
            _, hidden, _ = model.model(ids, use_cache=False)
            target = ids[0, 1:]
            stats = []
            for loop, states in enumerate(hidden):
                logits = model.lm_head(states[0, :-1]).float()
                nll = F.cross_entropy(logits, target, reduction="none")
                correct = logits.argmax(-1) == target
                result = {"nll": float(nll.sum()), "tokens": target.numel(), "correct": int(correct.sum())}
                if row["target_start"] is not None:
                    start = row["target_start"] - 1
                    result.update(target_nll=float(nll[start:].sum()), target_tokens=target[start:].numel(),
                                  target_word_exact=int(correct[start:].all()))
                domains[row["domain"]][loop].update(result)
                stats.append(result)
            print(json.dumps({"domain": row["domain"], "id": row["id"], "loops": stats}), file=stream)
    torch.cuda.synchronize()
    for scores in domains.values():
        for s in scores:
            s["ppl"] = math.exp(s["nll"] / s["tokens"])
            if s["target_tokens"]:
                s["target_ppl"] = math.exp(s["target_nll"] / s["target_tokens"])
    return {"domains": domains, "wall_seconds_local_readout_pass": perf_counter() - started}


@torch.inference_mode()
def run(manifest, destination):
    from importlib.metadata import version
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import AutoModelForCausalLM

    data = manifest.read_bytes()
    rows = smoke.json_lines(data)
    torch.manual_seed(271828)
    torch.set_float32_matmul_precision("highest")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, trust_remote_code=True, local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    ).eval().to("cuda")
    destination.mkdir(parents=True)
    hidden_dim, layers, loops = model.config.hidden_size, model.config.num_hidden_layers, model.config.total_ut_steps
    with sdpa_kernel(SDPBackend.MATH):
        checks = []
        for length in (1, 7, 33):
            inputs = [torch.randn((2, 4, length, 16), device="cuda") for _ in range(5)]
            for dtype in (torch.float32, torch.bfloat16):
                checks.append(check_attention(*(x.to(dtype) for x in inputs), f"synthetic_{length}"))
        checks.extend(projected_attention(model, torch.tensor([rows[0]["tokens"][:16]], device="cuda")))
    result = {"input_sha256": sha256(data).hexdigest(), "model_revision": smoke.OURO,
              "gpu": torch.cuda.get_device_name(0), "torch": version("torch"),
              "flash_attention": version("flash-attn"), "hidden_dim": hidden_dim, "layers": layers, "loops": loops,
              "kv_bytes_per_token_stock_or_shared": 2 * loops * layers * hidden_dim * 2,
              "kv_bytes_per_token_separate": 2 * (loops + 1) * layers * hidden_dim * 2,
              "attention_checks": checks, **readouts(model, rows, destination),
              "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated()}
    (destination / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    (prepare if args.mode == "prepare" else run)(args.input, args.output)
