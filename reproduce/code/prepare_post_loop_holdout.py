"""Seal a fresh document-level holdout for the post-loop gate comparison."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy

import pyarrow.parquet as pq

import smoke


EXCLUSIONS = (
    "S2a-local-r1/inputs.jsonl",
    "S2b-calibration-eval/inputs.jsonl",
    "late-k8-heldout/inputs.jsonl",
    "S2b-calibration-train/train.jsonl",
)
DOMAINS = ("fineweb_edu", "wikitext103", "humaneval", "math500", "lambada")


def wiki_articles(path, heading):
    lines = pq.read_table(path, columns=["text"])["text"].to_pylist()
    starts = [i for i, line in enumerate(lines) if heading.fullmatch(line)]
    for start, end in zip(starts, starts[1:] + [len(lines)], strict=True):
        title = " ".join(lines[start].strip().strip("=").split()).casefold()
        yield start, title, "".join(lines[start:end])


def prepare(output):
    receipts = Path("receipts")
    reference = receipts / "S2b-calibration-eval/prepare_s2b_calibration_eval.py"
    prior = runpy.run_path(str(reference))
    exclusions = {name: (receipts / name).read_bytes() for name in EXCLUSIONS}
    blocked_ids, blocked_hashes = set(), set()
    for data in exclusions.values():
        for row in smoke.json_lines(data):
            blocked_ids.add((row.get("domain", "fineweb_edu"), row["id"]))
            blocked_hashes.add(row["source_sha256"])

    wiki_source = (*prior["WIKI"][:2], "wikitext-103-raw-v1/validation-00000-of-00001.parquet")
    wiki_test = prior["pinned"](prior["WIKI"])
    wiki_validation = prior["pinned"](wiki_source)
    heading = prior["TOP_LEVEL"]
    test_titles = {title for _, title, _ in wiki_articles(wiki_test, heading)}
    wiki = ((f"validation-article-at-row-{i}", text)
            for i, title, text in wiki_articles(wiki_validation, heading) if title not in test_titles)
    lambada = prior["pinned"](prior["LAMBADA"])
    if smoke.sha256(lambada) != "4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226":
        raise ValueError("Unexpected LAMBADA release")
    datasets = prior["ASSETS"] / "datasets"
    sources = {
        "fineweb_edu": prior["fineweb_articles"](),
        "wikitext103": wiki,
        "humaneval": ((r["task_id"], r["prompt"] + r["canonical_solution"])
                      for r in prior["load_from_disk"](datasets / "humaneval")["test"]),
        "math500": ((r["unique_id"], r["problem"] + "\n" + r["solution"])
                    for r in prior["load_from_disk"](datasets / "math500")["test"]),
        "lambada": ((str(i), row["text"]) for i, row in enumerate(smoke.json_lines(lambada.read_bytes()))),
    }
    tokenizer = prior["AutoTokenizer"].from_pretrained(prior["MODEL"], local_files_only=True)
    rows, documents, targets = [], Counter(), Counter()
    for domain, source in sources.items():
        for identity, text in source:
            text = text.rstrip()
            fingerprint = sha256(text.encode()).hexdigest()
            if (domain, identity) in blocked_ids or fingerprint in blocked_hashes:
                continue
            is_lambada = domain == "lambada"
            encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=is_lambada)
            tokens, target_start = encoded.input_ids, None
            if len(tokens) < 32 or (is_lambada and len(tokens) > 256):
                continue
            if is_lambada:
                word = re.search(r"\S+$", text)
                target_start = next(i for i, (_, end) in enumerate(encoded.offset_mapping) if end > word.start())
                if target_start < 1:
                    continue
            starts = (0, 256) if domain == "wikitext103" and len(tokens) >= 288 else (0,)
            windows = [{"tokens": tokens[start:start + 256], "target_start": target_start} for start in starts]
            rows.append({"domain": domain, "id": identity, "source_sha256": fingerprint, "windows": windows})
            blocked_ids.add((domain, identity))
            blocked_hashes.add(fingerprint)
            documents[domain] += 1
            targets[domain] += sum(len(window["tokens"]) - 1 for window in windows)
            if domain != "humaneval" and targets[domain] >= 8192:
                break
        minimum_docs = 16 if domain == "wikitext103" else 32
        minimum_targets = 4096 if domain == "humaneval" else 8192
        if documents[domain] < minimum_docs or targets[domain] < minimum_targets:
            raise ValueError(f"Insufficient distinct input for {domain}: {documents[domain]} docs, {targets[domain]} targets")

    output.mkdir()
    inputs = output / "inputs.jsonl"
    with inputs.open("x") as stream:
        for row in rows:
            print(json.dumps(row), file=stream)
    provenance = {
        "inputs_sha256": smoke.sha256(inputs),
        "excluded_sha256": {name: sha256(data).hexdigest() for name, data in exclusions.items()},
        "documents": documents,
        "next_token_targets": targets,
        "source_fineweb": prior["FINEWEB"],
        "source_wikitext": wiki_source,
        "wikitext_pinned_test_sha256": smoke.sha256(wiki_test),
        "wikitext_validation_sha256": smoke.sha256(wiki_validation),
        "source_lambada": prior["LAMBADA"],
        "builder_dependency_sha256": smoke.sha256(reference),
        "bootstrap_unit": "source document; WikiText windows aggregate before resampling",
        "selection": "first eligible documents to 8192 targets per domain, all eligible HumanEval",
        "freshness": "domain and document ID, source hash, and WikiText test title exclusion",
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args().output)
