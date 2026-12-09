"""Compare a full inference replay against the paper's retained results."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def record(path):
    return json.loads(path.read_bytes())


def verify_nll(output):
    archive = ROOT / "data/routed-nll"
    checks = record(output / "checks.json")
    if checks["route_parity_rows"] != 680:
        raise ValueError("Expected all 680 routed score rows")
    for name in ("token-scores.jsonl", "evaluation.json"):
        if (output / name).read_bytes() != (archive / name).read_bytes():
            raise ValueError(f"Replay differs from the archived {name}")
    print("NLL replay exactly matches the sealed 680 rows and evaluation")


def verify_greedy(output):
    archived = record(ROOT.parent / "evidence/estimates.json")["greedy"]
    summary = record(output / "evaluation.json")
    if (summary["cap"], summary["batch_size"], summary["bootstrap_draws"]) != (256, 1, 10_000):
        raise ValueError("Greedy replay does not use the recorded cap, batch or bootstrap")
    if any(summary[key] != value for key, value in archived.items()):
        raise ValueError("Greedy replay differs from the paper's archived paired summaries")
    checks = record(output / "checks.json")
    if any(len(checks["exact_comparator_replay"][domain]) != 2 for domain in ("gsm8k", "mbpp")):
        raise ValueError("Expected four exact greedy comparator replays")
    if not record(output / "sandbox.json")["sealed_reference_parity"]:
        raise ValueError("Missing canonical Code parity")
    print("Greedy replay matches all three archived paired summaries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("nll", "greedy"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    {"nll": verify_nll, "greedy": verify_greedy}[args.mode](args.output)
