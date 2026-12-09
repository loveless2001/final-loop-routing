"""Compare two final-loop adaptation methods on the same GSM8K pilot."""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.torch import save_file
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer

import smoke
from post_loop_gate import mix
from prepare_gsm8k_adaptation import (
    FINAL_LINE, GENERAL_DOMAINS, MAX_NEW_TOKENS, TRAIN_EXAMPLES, TEST_EXAMPLES, answer_from_text,
)
from stage2a import MODEL
from stage2b import Adapter, adapter_optimizer, frozen_states, load_model, separate_final, token_positions
from stage2b_calibration import BOOTSTRAPS
from stage2b_probe import LR, SEQUENCES_PER_UPDATE


ARMS = ("plain", "sep_kv", "lora")
WARMUP = 16
GENERATION_BATCH = 8
MATH_EQUIVALENCE_MARGIN = 0.05


class LowRankProjection(nn.Module):
    def __init__(self, projection, rank):
        super().__init__()
        self.down = nn.Linear(projection.in_features, rank, bias=False)
        self.up = nn.Linear(rank, projection.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, _projection, inputs, output):
        residual = self.up(self.down(inputs[0].float()))
        return output + residual.to(output.dtype)


def projections(model):
    for layer in model.model.layers:
        yield layer.self_attn.q_proj
        yield layer.self_attn.v_proj


def make_lora(model):
    # Q rank 11 on every layer and V rank 11 on nine evenly spaced layers.
    high_rank_values = {i * model.config.num_hidden_layers // 9 for i in range(9)}
    return nn.ModuleList([
        LowRankProjection(projection, 11 if i % 2 == 0 or i // 2 in high_rank_values else 10)
        for i, projection in enumerate(projections(model))
    ]).to("cuda")


def lora_final(model, modules, before, ids, rope):
    with ExitStack() as stack:
        for projection, module in zip(projections(model), modules, strict=True):
            hook = projection.register_forward_hook(module)
            stack.callback(hook.remove)
        return separate_final(model, before, ids, rope)


def distributions(model, arm, module, tokens, positions=None):
    position_ids = None
    if tokens.size(0) > 1:
        # FlashAttention's packed path needs one sequence boundary per batch row.
        position_ids = torch.arange(tokens.size(1), device=tokens.device).expand_as(tokens)
    before, base, _ = frozen_states(model, tokens, capture_kv=False, position_ids=position_ids)
    if arm == "lora":
        ids, rope = token_positions(model, before)
        base = lora_final(model, module, before, ids, rope)
    if positions is not None:
        rows = torch.arange(tokens.size(0), device=tokens.device)
        base = base[rows, positions]
    base_lp = model.lm_head(base).float().log_softmax(-1)
    if arm != "sep_kv":
        return base_lp
    shifted, gate = module(before)
    ids, rope = token_positions(model, shifted)
    specialist = separate_final(model, shifted, ids, rope)
    if positions is not None:
        specialist, gate = specialist[rows, positions], gate[rows, positions]
    return mix(base_lp, model.lm_head(specialist).float().log_softmax(-1), gate.unsqueeze(-1))


def write_json(path, document):
    with path.open("x") as stream:
        print(json.dumps(document, indent=2, allow_nan=False), file=stream)


def load_inputs(folder):
    provenance = json.loads((folder / "provenance.json").read_bytes())
    train, test, general = [
        smoke.json_lines((folder / name).read_bytes()) for name in ("train.jsonl", "test.jsonl", "general.jsonl")
    ]
    for name, digest in provenance["sha256"].items():
        if smoke.sha256(folder / name) != digest:
            raise ValueError(f"Input checksum changed for {name}")
    if len(train) != TRAIN_EXAMPLES or len(test) != TEST_EXAMPLES:
        raise ValueError("Unexpected GSM8K pilot sample size")
    keys = [row["question_sha256"] for row in train + test]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate GSM8K question across frozen samples")
    return train, test, general, provenance


@torch.inference_mode()
def initial_equivalence(model, modules, rows, output):
    maxima = {arm: 0.0 for arm in ARMS[1:]}
    for row in rows:
        ids = torch.tensor([row["tokens"][:-1]], device="cuda")
        plain = distributions(model, "plain", None, ids)
        for arm, module in modules.items():
            proposal = distributions(model, arm, module, ids)
            torch.testing.assert_close(plain, proposal, rtol=0, atol=4e-6)
            if not torch.equal(plain.argmax(-1), proposal.argmax(-1)):
                raise ValueError("Zero-init greedy token changed")
            maxima[arm] = max(maxima[arm], float((plain - proposal).abs().max()))
    write_json(output / "initialization.json", {"fixtures": len(rows), "max_abs_logp": maxima})


def fit(model, arm, module, train, output, updates, *, warmup_updates=WARMUP):
    if arm == "sep_kv":
        optimizer = adapter_optimizer(module, LR)
    else:
        optimizer = torch.optim.AdamW(module.parameters(), lr=LR)
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    targets_seen = 0
    for step in range(updates):
        lr = LR * min((step + 1) / warmup_updates, 1.0)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        first = step * SEQUENCES_PER_UPDATE
        examples = train[first:first + SEQUENCES_PER_UPDATE]
        targets = sum(len(row["tokens"]) - row["prompt_length"] for row in examples)
        total = torch.zeros((), device="cuda")
        for row in examples:
            tokens = torch.tensor([row["tokens"]], device="cuda")
            first_target = row["prompt_length"] - 1
            lp = distributions(model, arm, module, tokens[:, :-1])[:, first_target:]
            gold = tokens[:, row["prompt_length"]:].unsqueeze(-1)
            loss = -lp.gather(-1, gold).sum() / targets
            loss.backward()
            total += loss.detach()
        gradient = float(nn.utils.clip_grad_norm_(module.parameters(), 1.0, error_if_nonfinite=True))
        loss = float(total)
        if gradient <= 0 or not math.isfinite(loss):
            raise ValueError(f"Unexpected gradient or loss for {arm} update {step + 1}")
        optimizer.step()
        targets_seen += targets
        print(json.dumps({"arm": arm, "step": step + 1, "nll": loss, "grad_norm": gradient,
                          "solution_targets": targets, "learning_rate": lr}, allow_nan=False), file=output)
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise ValueError("Frozen Ouro received a gradient")
    return {"updates": updates, "solution_targets": targets_seen, "seconds": perf_counter() - started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated()}


@torch.inference_mode()
def score_teacher_forced(model, arm, module, rows, stream, split):
    for row in rows:
        tokens = torch.tensor([row["tokens"]], device="cuda")
        lp = distributions(model, arm, module, tokens[:, :-1])
        nll = -lp.gather(-1, tokens[:, 1:].unsqueeze(-1)).flatten().double()
        start = row.get("prompt_length", 1) - 1
        data = {"arm": arm, "id": row["id"], "domain": row.get("domain", split),
                "tokens": nll.numel() - start, "nll": float(nll[start:].sum())}
        if split == "gsm8k":
            answer_start = row["answer_start"] - 1
            data.update(answer_tokens=nll.numel() - answer_start,
                        answer_nll=float(nll[answer_start:].sum()))
        print(json.dumps(data, allow_nan=False), file=stream)


def generation_rows(arm, tokenizer, batch, outputs, finished):
    texts = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    return [{
        "arm": arm, "id": row["id"], "answer": row["answer"], "predicted": answer_from_text(text),
        "generated_tokens": len(tokens), "reached_limit": not done, "text": text,
    } for row, tokens, text, done in zip(batch, outputs, texts, finished, strict=True)]


@torch.inference_mode()
def generate(model, arm, module, tokenizer, batch, limit, observe=None, *, predict=distributions):
    prompts = [row["tokens"][:row["prompt_length"]] for row in batch]
    outputs = [[] for _ in batch]
    finished = [False] * len(batch)
    prompt_width = max(map(len, prompts))
    eos = tokenizer.eos_token_id
    for step in range(limit):
        width = prompt_width + step
        inputs = [prompt + output for prompt, output in zip(prompts, outputs, strict=True)]
        ids = torch.tensor([row + [eos] * (width - len(row)) for row in inputs], device="cuda")
        positions = torch.tensor([len(row) - 1 for row in inputs], device="cuda")
        next_ids = predict(model, arm, module, ids, positions).argmax(-1).tolist()
        for i, token in enumerate(next_ids):
            if finished[i]:
                continue
            if token == eos:
                finished[i] = True
                continue
            outputs[i].append(token)
            text = tokenizer.decode(outputs[i], skip_special_tokens=True)
            if text.endswith("\n") and FINAL_LINE.search(text):
                finished[i] = True
        if observe is not None:
            observe(step + 1, outputs, finished)
        if all(finished):
            break
    return generation_rows(arm, tokenizer, batch, outputs, finished)


def paired_interval(values, rng, lengths=None):
    sample = rng.integers(len(values), size=(BOOTSTRAPS, len(values)))
    if lengths is None:
        return values.mean(axis=0), values[sample].mean(axis=1)
    return values.sum(axis=0) / lengths.sum(), values[sample].sum(axis=1) / lengths[sample].sum(axis=1)[:, None]


def summary_metrics(output, test, general):
    def indexed(name):
        rows = smoke.json_lines((output / name).read_bytes())
        results = {(row["arm"], row["domain"], row["id"]): row for row in rows}
        if len(results) != len(rows):
            raise ValueError(f"Duplicate readout in {name}")
        return results

    teacher = indexed("token-scores.jsonl")
    generated = smoke.json_lines((output / "generations.jsonl").read_bytes())
    predictions = {(row["arm"], row["id"]): row for row in generated}
    if len(generated) != len(predictions) or len(predictions) != len(test) * len(ARMS):
        raise ValueError("Incomplete paired greedy generations")
    rng = np.random.default_rng(smoke.SEED)
    correct = np.array([
        [predictions[arm, row["id"]]["predicted"] == row["answer"] for arm in ARMS] for row in test
    ], dtype=float)
    accuracy, math_draws = paired_interval(correct, rng)
    math_nll = {}
    for arm in ARMS:
        rows = [teacher[arm, "gsm8k", row["id"]] for row in test]
        math_nll[arm] = {
            "solution_nll": sum(row["nll"] for row in rows) / sum(row["tokens"] for row in rows),
            "answer_nll": sum(row["answer_nll"] for row in rows) / sum(row["answer_tokens"] for row in rows),
        }
    prose, prose_draws, by_domain = [], [], {}
    for domain in GENERAL_DOMAINS:
        docs = [row for row in general if row["domain"] == domain]
        lengths = np.array([len(row["tokens"]) - 1 for row in docs])
        paired = [[teacher[arm, domain, row["id"]] for arm in ARMS] for row in docs]
        if any(any(score["tokens"] != length for score in group)
               for group, length in zip(paired, lengths, strict=True)):
            raise ValueError(f"Unpaired general-text lengths in {domain}")
        point, draws = paired_interval(np.array([[score["nll"] for score in group] for group in paired]), rng, lengths)
        prose.append(point)
        prose_draws.append(draws)
        by_domain[domain] = {arm: float(point[i]) for i, arm in enumerate(ARMS)}
    prose = np.mean(prose, axis=0)
    prose_draws = np.mean(prose_draws, axis=0)
    effects = {}
    for i, arm in enumerate(ARMS):
        for j in range(i + 1, len(ARMS)):
            effects[f"{ARMS[j]}_minus_{arm}"] = {
                "gsm8k_accuracy_delta": float(accuracy[j] - accuracy[i]),
                "gsm8k_accuracy_ci95": np.quantile(math_draws[:, j] - math_draws[:, i], [0.025, 0.975]).tolist(),
                "general_macro_nll_delta": float(prose[j] - prose[i]),
                "general_macro_nll_ci95": np.quantile(prose_draws[:, j] - prose_draws[:, i], [0.025, 0.975]).tolist(),
            }
    match_ci = effects["lora_minus_sep_kv"]["gsm8k_accuracy_ci95"]
    matched = (
        all(effects[f"{arm}_minus_plain"]["gsm8k_accuracy_ci95"][0] > 0 for arm in ARMS[1:])
        and max(map(abs, match_ci)) <= MATH_EQUIVALENCE_MARGIN
    )
    return {
        "math_documents": len(test), "general_documents": len(general), "bootstrap_samples": BOOTSTRAPS,
        "math_metrics": {arm: {
            "accuracy": float(accuracy[i]), "correct": int(correct[:, i].sum()), **math_nll[arm],
            "parsed": sum(predictions[arm, row["id"]]["predicted"] is not None for row in test),
            "hit_token_limit": sum(predictions[arm, row["id"]]["reached_limit"] for row in test),
        } for i, arm in enumerate(ARMS)},
        "general_nll_by_domain": by_domain, "general_macro_nll": dict(zip(ARMS, prose.tolist(), strict=True)),
        "paired_deltas": effects, "math_equivalence_margin": MATH_EQUIVALENCE_MARGIN,
        "retention_at_matched_positive_accuracy_gain_evaluable": matched,
    }


def run(inputs, output, smoke_only):
    train, test, general, provenance = load_inputs(inputs)
    torch.manual_seed(smoke.SEED)
    torch.set_float32_matmul_precision("highest")
    model = load_model()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    adapter = Adapter(model.config.hidden_size).to("cuda")
    nn.init.zeros_(adapter.down.weight)
    modules = {"sep_kv": adapter, "lora": make_lora(model)}
    sizes = {arm: sum(parameter.numel() for parameter in module.parameters()) for arm, module in modules.items()}
    if sizes != {"sep_kv": 2_101_249, "lora": 2_101_248}:
        raise ValueError(f"Unexpected pilot parameter budgets {sizes}")
    output.mkdir()
    initial_equivalence(model, modules, train[:2], output)
    updates = 1 if smoke_only else TRAIN_EXAMPLES // SEQUENCES_PER_UPDATE
    training = {}
    with (output / "updates.jsonl").open("x", buffering=1) as stream:
        for arm, module in modules.items():
            print(f"Training {arm}", flush=True)
            training[arm] = fit(model, arm, module, train, stream, updates)
            save_file({name: value.detach().cpu().contiguous() for name, value in module.state_dict().items()},
                      output / f"{arm}.safetensors")
    if not smoke_only and any(record["solution_targets"] != provenance["train_solution_targets"]
                              for record in training.values()):
        raise ValueError("A training arm did not consume the frozen target budget")
    write_json(output / "training.json", {"parameters": sizes, "arms": training, "input_sha256": provenance["sha256"],
                                         "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                                         "frozen_parameters_received_gradients": False})
    if smoke_only:
        test, general = train[16:18], general[:1]
    with (output / "token-scores.jsonl").open("x", buffering=1) as scores, (
        output / "generations.jsonl"
    ).open("x", buffering=1) as generations:
        for arm in ARMS:
            print(f"Scoring {arm}", flush=True)
            module = modules.get(arm)
            score_teacher_forced(model, arm, module, general, scores, "general")
            score_teacher_forced(model, arm, module, test, scores, "gsm8k")
            for start in range(0, len(test), GENERATION_BATCH):
                limit = 4 if smoke_only else MAX_NEW_TOKENS
                for result in generate(model, arm, module, tokenizer, test[start:start + GENERATION_BATCH], limit):
                    print(json.dumps(result, allow_nan=False), file=generations)
    if not smoke_only:
        write_json(output / "evaluation.json", summary_metrics(output, test, general))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.inputs, args.output, args.smoke)
