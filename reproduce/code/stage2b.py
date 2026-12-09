"""Frozen Ouro final-loop specialists and the local Stage 2B feasibility checks."""

import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import smoke
from stage2a import MODEL, cache_attention, mask_attention


LEARNED_ARMS = ("readout_mos", "sep_kv", "shared_kv")
LATE_K8 = "late_k8"
LATE_SUFFIX = 8
WIDTH = 512


class Adapter(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size)
        self.up = nn.Linear(hidden_size, WIDTH, bias=False)
        self.down = nn.Linear(WIDTH, hidden_size, bias=False)
        self.gate = nn.Linear(hidden_size, 1)
        nn.init.normal_(self.down.weight, std=0.001)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, math.log(1 / 9))

    def forward(self, hidden, telemetry=None):
        normalized = self.norm(hidden.float())
        offset = self.down(F.silu(self.up(normalized)))
        gate = self.gate(normalized).squeeze(-1)
        if telemetry is not None:
            try:
                probability = gate.detach().sigmoid()
                telemetry.update(mean_gate=float(probability.mean()), std_gate=float(probability.std(unbiased=False)),
                                 offset_rms=float(torch.linalg.vector_norm(offset.detach())) / math.sqrt(offset.numel()))
            except RuntimeError:
                telemetry["adapter_telemetry"] = "unavailable"
        return hidden + offset.to(hidden.dtype), gate


def adapter_optimizer(adapter, lr):
    return torch.optim.AdamW([
        {"params": [adapter.up.weight, adapter.down.weight, adapter.gate.weight]},
        {"params": [adapter.norm.weight, adapter.gate.bias], "weight_decay": 0.0},
    ], lr=lr)


def new_cache(model):
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache()
    cache.append_new_layers(model.config.num_hidden_layers * model.config.total_ut_steps - 1)
    return cache


@torch.no_grad()
def frozen_states(model, input_ids, capture_kv, *, position_ids=None):
    layers = model.config.num_hidden_layers
    cache = new_cache(model) if capture_kv else None
    outputs, states, _ = model.model(
        input_ids, use_cache=capture_kv, past_key_values=cache, position_ids=position_ids,
    )
    final_kv = ()
    if capture_kv:
        final_kv = tuple((layer.keys, layer.values) for layer in outputs.past_key_values.layers[-layers:])
    return states[-2], states[-1], final_kv


@torch.no_grad()
def packed_states(model, input_ids, arm):
    if arm != LATE_K8:
        return frozen_states(model, input_ids, capture_kv=arm == "shared_kv")
    boundary = []

    def capture(_layer, args, kwargs):
        if kwargs["current_ut"] == model.config.total_ut_steps - 1:
            boundary.append(args[0])

    cut = model.config.num_hidden_layers - LATE_SUFFIX
    hook = model.model.layers[cut].register_forward_pre_hook(capture, with_kwargs=True)
    try:
        _, base, _ = frozen_states(model, input_ids, capture_kv=False)
    finally:
        hook.remove()
    if len(boundary) != 1:
        raise ValueError("Expected one final-loop split state")
    return boundary[0], base, ()


class SharedLayer(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, hidden, positions, general_k, general_v, attention_mode):
        layer = self.layer
        attn = layer.self_attn
        x = layer.input_layernorm(hidden)

        def heads(values):
            return values.view(*hidden.shape[:-1], -1, attn.head_dim).transpose(1, 2)

        rotary = sys.modules[type(attn).__module__].apply_rotary_pos_emb
        q, k = rotary(heads(attn.q_proj(x)), heads(attn.k_proj(x)), *positions)
        v = heads(attn.v_proj(x))
        if attention_mode == "rows":
            result = torch.cat([
                cache_attention(q[:, :, t:t + 1], general_k[:, :, :t], general_v[:, :, :t],
                                k[:, :, t:t + 1], v[:, :, t:t + 1])
                for t in range(q.size(-2))
            ], dim=-2)
        else:
            attention = cache_attention if attention_mode == "cached" else mask_attention
            result = attention(q, general_k, general_v, k, v)
        flat = result.transpose(1, 2).reshape(*hidden.shape)
        hidden = hidden + layer.input_layernorm_2(attn.o_proj(flat))
        ffn = layer.mlp(layer.post_attention_layernorm(hidden))
        return hidden + layer.post_attention_layernorm_2(ffn)


def with_dtype(module, hidden, *args):
    """Use a layer's own arithmetic, with optional per-layer FP32 weights for the check."""
    if next(module.parameters()).dtype == hidden.dtype:
        return module(hidden, *args)
    params = {name: param.to(hidden.dtype) for name, param in module.named_parameters()}
    return torch.func.functional_call(module, params, (hidden, *args))


def shared_final(model, hidden, general_kv, positions, offset=None, attention_mode="packed"):
    for layer, (key, value) in zip(model.model.layers, general_kv, strict=True):
        if offset is not None:
            key, value = key[:, :, :offset], value[:, :, :offset]
            attention_mode = "cached"
        hidden = with_dtype(SharedLayer(layer), hidden, positions, key, value, attention_mode)
    return with_dtype(model.model.norm, hidden)


def separate_final(model, hidden, position_ids, positions, first_layer=0):
    for index in range(first_layer, len(model.model.layers)):
        layer = model.model.layers[index]
        hidden = layer(hidden, position_ids=position_ids, position_embeddings=positions,
                       attention_mask=None, use_cache=False, current_ut=model.config.total_ut_steps - 1)
    return model.model.norm(hidden)


def token_positions(model, hidden):
    ids = torch.arange(hidden.size(1), device=hidden.device).expand(hidden.size(0), -1)
    return ids, model.model.rotary_emb(hidden, ids)


def compare(left, right):
    error = left.float() - right.float()
    return {"max_abs": float(error.abs().max()), "rms": float(error.square().mean().sqrt())}


@torch.no_grad()
def check_full_loop(model, token_ids, fixture):
    before, baseline, general_kv = frozen_states(model, token_ids, capture_kv=True)
    ids, positions = token_positions(model, before)
    separate_zero = separate_final(model, before, ids, positions)
    torch.testing.assert_close(separate_zero, baseline, rtol=0, atol=0)
    stock_cache = new_cache(model)
    stock_steps = []
    for t in range(token_ids.size(1)):
        # Supply the actual key length to FA2 when the query has only one token.
        mask = {"full_attention": torch.ones((token_ids.size(0), t + 1), device=token_ids.device, dtype=torch.bool)}
        output, _, _ = model.model(token_ids[:, t:t + 1], attention_mask=mask,
                                   use_cache=True, past_key_values=stock_cache)
        stock_steps.append(output.last_hidden_state)
    stock_serial = torch.cat(stock_steps, dim=1)
    stock_serial_logits = model.lm_head(stock_serial)
    stock_packed_logits = model.lm_head(baseline)
    stock_control = {"hidden": compare(baseline, stock_serial),
                     "logits": compare(stock_packed_logits, stock_serial_logits),
                     "greedy_exact": int((stock_packed_logits.argmax(-1) == stock_serial_logits.argmax(-1)).sum())}
    offset = torch.randn_like(before.float()) * 0.08
    results = []
    for dtype in (torch.float32, torch.bfloat16):
        initial = (before.float() + offset).to(dtype)
        _, positions = token_positions(model, initial)
        with sdpa_kernel(SDPBackend.MATH):
            parallel = shared_final(model, initial, general_kv, positions)
            serial = torch.cat([
                shared_final(model, initial[:, t:t + 1], general_kv,
                             tuple(x[:, t:t + 1] for x in positions), offset=t)
                for t in range(initial.size(1))
            ], dim=1)
            serial_attention = shared_final(model, initial, general_kv, positions, attention_mode="rows")
            perturbed = initial.clone()
            perturbed[:, 0] += 0.125 * offset[:, 0].sign().to(dtype)
            after = shared_final(model, perturbed, general_kv, positions)
            if not torch.equal(after[:, 1:], parallel[:, 1:]) or torch.equal(after[:, 0], parallel[:, 0]):
                raise ValueError("Specialist perturbation crossed token positions or failed to change self")
        weights = model.lm_head.weight
        a = F.linear(parallel, weights.to(dtype))
        b = F.linear(serial, weights.to(dtype))
        hidden_error, logit_error = compare(parallel, serial), compare(a, b)
        # Packed and one-token GEMMs round independently across 24 layers.
        hidden_atol, logits_atol = (5e-5, 2e-4) if dtype == torch.float32 else (0.03125, 0.125)
        packed_top, serial_top = a.argmax(-1, keepdim=True), b.argmax(-1, keepdim=True)
        disagree = packed_top != serial_top
        greedy_exact = token_ids.numel() - int(disagree.sum())
        packed_margin = (a.gather(-1, packed_top) - a.gather(-1, serial_top))[disagree].float()
        serial_margin = (b.gather(-1, serial_top) - b.gather(-1, packed_top))[disagree].float()
        margins = list(zip(packed_margin.tolist(), serial_margin.tolist(), strict=True))
        passed = (hidden_error["max_abs"] <= hidden_atol and logit_error["max_abs"] <= logits_atol
                  and greedy_exact == token_ids.numel())
        result = {"fixture": fixture, "dtype": str(dtype), "tokens": token_ids.numel(), "layers": len(general_kv),
                  "hidden": hidden_error, "logits": logit_error, "hidden_atol": hidden_atol,
                  "logits_atol": logits_atol, "earlier_specialist_leak": 0.0,
                  "greedy_exact": greedy_exact, "passed": passed, "disagreement_margins": margins,
                  "shared_serial_attention_same_projection_shape": compare(parallel, serial_attention),
                  "stock_bf16_control": stock_control,
                  "separate_zero_offset_matches_stock": True}
        if dtype == torch.bfloat16:
            relative = all(result[field][metric] <= 1.25 * stock_control[field][metric]
                           for field in ("hidden", "logits") for metric in ("max_abs", "rms"))
            result["proposed_stock_relative_pass"] = relative and all(max(pair) <= 0.125 for pair in margins)
        print(json.dumps(result), flush=True)
        results.append(result)
    return results


def specialist_state(model, adapter, arm, before, base, cache, telemetry=None):
    specialist, gate = adapter(base if arm == "readout_mos" else before, telemetry)
    if arm != "readout_mos":
        position_ids, positions = token_positions(model, specialist)
        if arm in ("sep_kv", LATE_K8):
            cut = model.config.num_hidden_layers - LATE_SUFFIX if arm == LATE_K8 else 0
            specialist = separate_final(model, specialist, position_ids, positions, first_layer=cut)
        else:
            specialist = shared_final(model, specialist, cache, positions)
    return specialist, gate


def mixture_loss(model, adapter, arm, tokens, telemetry=None):
    input_ids, target = tokens[:, :-1], tokens[:, 1:]
    before, base, cache = packed_states(model, input_ids, arm)
    base_logits = model.lm_head(base).float()
    logp0 = -F.cross_entropy(base_logits.transpose(1, 2), target, reduction="none")
    if arm == "plain":
        return -logp0.mean()
    specialist, gate = specialist_state(model, adapter, arm, before, base, cache, telemetry)
    specialist_logits = model.lm_head(specialist).float()
    logp1 = -F.cross_entropy(specialist_logits.transpose(1, 2), target, reduction="none")
    return -torch.logaddexp(F.logsigmoid(-gate) + logp0, F.logsigmoid(gate) + logp1).mean()


def load_model():
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, trust_remote_code=True, local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    ).eval().to("cuda")
    return model.requires_grad_(False)


def local(manifest, receipt, precision_audit=False):
    from importlib.metadata import version

    torch.manual_seed(smoke.SEED)
    torch.set_float32_matmul_precision("highest")
    rows = smoke.json_lines(manifest.read_bytes())
    model = load_model()
    receipt.mkdir(parents=True)
    checks = []
    indices = (0, 61, 4, 16, 32, 52, 64) if precision_audit else (0, 61)
    for index in indices:
        tokens = torch.tensor([rows[index]["tokens"][:16]], device="cuda")
        fixture = f"{rows[index]['domain']}:{rows[index]['id']}"
        checks.extend(check_full_loop(model, tokens, fixture))
    (receipt / "equivalence.json").write_text(json.dumps(checks, indent=2) + "\n")
    if precision_audit:
        return
    initial = Adapter(model.config.hidden_size).to("cuda")
    fixtures = [torch.tensor([row["tokens"][:65]], device="cuda") for row in rows[:5]]
    arms = {}
    for arm in LEARNED_ARMS:
        adapter = Adapter(model.config.hidden_size).to("cuda")
        adapter.load_state_dict(initial.state_dict())
        optimizer = adapter_optimizer(adapter, lr=0.0003)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        steps = []
        for i, tokens in enumerate(fixtures):
            optimizer.zero_grad(set_to_none=True)
            nll = mixture_loss(model, adapter, arm, tokens)
            nll.backward()
            grad = nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
            if not nll.isfinite() or grad <= 0 or any(p.grad is not None for p in model.parameters()):
                raise ValueError(f"Invalid frozen/adapter gradient on {arm} step {i}")
            optimizer.step()
            steps.append({"nll": float(nll.detach()), "adapter_grad_norm": float(grad), "tokens": tokens.numel() - 1})
        torch.cuda.synchronize()
        arms[arm] = {"steps": steps, "seconds": perf_counter() - started,
                     "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
        print(arm, json.dumps(arms[arm]), flush=True)
    summary = {"model_revision": smoke.OURO, "input_sha256": smoke.sha256(manifest),
               "gpu": torch.cuda.get_device_name(0), "torch": version("torch"),
               "adapter_params": sum(p.numel() for p in initial.parameters()), "arms": arms}
    (receipt / "gradient-smoke.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--precision-audit", action="store_true")
    args = parser.parse_args()
    local(args.manifest, args.receipt, args.precision_audit)
