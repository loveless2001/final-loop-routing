"""Freeze paired inputs for the local GSM8K adaptation pilot."""

import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import unicodedata

from datasets import load_from_disk
from transformers import AutoTokenizer

import smoke
from stage2a import ASSETS, MODEL


TRAIN_EXAMPLES = 2048
TEST_EXAMPLES = 96
CONTEXT = 256
MAX_NEW_TOKENS = 96
GENERAL_DOMAINS = ("fineweb_edu", "wikitext103", "lambada")
NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
FINAL_LINE = re.compile(rf"####\s*({NUMBER})(?=\s*(?:\n|$))")
FALLBACK_ANSWER = re.compile(rf"(?:the (?:final )?answer is|\\boxed\{{)\s*\$?({NUMBER})(?![\d,]|\.\d)", re.I)


def question_hash(question):
    canonical = " ".join(unicodedata.normalize("NFKC", question).casefold().split())
    return sha256(canonical.encode()).hexdigest()


def number_text(number):
    return str(Decimal(number.replace(",", "")).normalize())


def answer_from_text(text):
    matches = list(FINAL_LINE.finditer(text)) or list(FALLBACK_ANSWER.finditer(text))
    return number_text(matches[-1][1]) if matches else None


def encode(tokenizer, row, split, index):
    question = row["question"].strip()
    rationale, answer = row["answer"].strip().rsplit("####", 1)
    answer = answer.strip()
    if re.fullmatch(NUMBER, answer) is None:
        raise ValueError(f"Unexpected GSM8K gold answer for {split}/{index}")
    rationale = re.sub(r"<<[^>]*>>", "", rationale).strip()
    prompt = (
        "Solve the math problem. Put the final number on a line starting with ####.\n"
        f"Question: {question}\nAnswer:"
    )
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    rationale_ids = tokenizer.encode(" " + rationale, add_special_tokens=False)
    answer_ids = tokenizer.encode("\n#### " + answer + "\n", add_special_tokens=False)
    tokens = prompt_ids + rationale_ids + answer_ids + [tokenizer.eos_token_id]
    return {"id": f"{split}/{index}", "question_sha256": question_hash(question), "answer": number_text(answer),
            "tokens": tokens, "prompt_length": len(prompt_ids), "answer_start": len(prompt_ids) + len(rationale_ids)}


def sampled_rows(dataset, split, tokenizer, size, excluded):
    first = 8 if split == "test" else 0
    positions = list(range(first, len(dataset)))
    random.Random(smoke.SEED).shuffle(positions)
    result = []
    for index in positions:
        row = encode(tokenizer, dataset[index], split, index)
        if (row["question_sha256"] in excluded or len(row["tokens"]) > CONTEXT
                or (split == "test" and row["prompt_length"] + MAX_NEW_TOKENS > CONTEXT)):
            continue
        excluded.add(row["question_sha256"])
        result.append(row)
        if len(result) == size:
            return result
    raise ValueError(f"Too few disjoint eligible GSM8K {split} documents")


def prepare(receipts, output):
    source = ASSETS / "datasets/gsm8k_main"
    dataset = load_from_disk(str(source))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    if tuple(len(dataset[split]) for split in ("train", "test")) != (7473, 1319):
        raise ValueError("Unexpected pinned GSM8K split sizes")
    for split in ("train", "test"):
        releases = dataset[split].info.download_checksums
        if not any(f"gsm8k@{smoke.GSM8K}/main/{split}-" in source_name for source_name in releases):
            raise ValueError(f"Unexpected source revision for GSM8K {split}")
    test_hashes = {question_hash(row["question"]) for row in dataset["test"]}
    train = sampled_rows(dataset["train"], "train", tokenizer, TRAIN_EXAMPLES, test_hashes)
    smoke_hashes = {question_hash(dataset["test"][i]["question"]) for i in range(8)}
    test = sampled_rows(dataset["test"], "test", tokenizer, TEST_EXAMPLES, smoke_hashes)
    general_source = receipts / "S2b-calibration-eval/inputs.jsonl"
    general = [row for row in smoke.json_lines(general_source.read_bytes()) if row["domain"] in GENERAL_DOMAINS]
    if set(row["domain"] for row in general) != set(GENERAL_DOMAINS):
        raise ValueError("Incomplete general-text comparison")
    output.mkdir()
    files = {"train.jsonl": train, "test.jsonl": test, "general.jsonl": general}
    for name, rows in files.items():
        with (output / name).open("x") as stream:
            for row in rows:
                print(json.dumps(row), file=stream)
    provenance = {
        "gsm8k_revision": smoke.GSM8K, "ouro_revision": smoke.OURO, "seed": smoke.SEED,
        "gsm8k_source_arrow": {split: smoke.sha256(source / split / "data-00000-of-00001.arrow")
                              for split in ("train", "test")},
        "general_source_sha256": smoke.sha256(general_source),
        "sha256": {name: smoke.sha256(output / name) for name in files},
        "train_documents": len(train), "test_documents": len(test),
        "train_solution_targets": sum(len(row["tokens"]) - row["prompt_length"] for row in train),
        "general_documents": dict(Counter(row["domain"] for row in general)),
        "context": CONTEXT, "max_new_tokens": MAX_NEW_TOKENS,
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.receipts, args.output)
