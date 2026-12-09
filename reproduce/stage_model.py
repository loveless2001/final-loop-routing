"""Place the verified Ouro revision where the original runner expects it."""

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DESTINATION = ROOT / "code/.upstream/LoopAhead/assets/models/Ouro-1.4B"


def model_hashes():
    return {name: digest for digest, name in
            (line.split(maxsplit=1) for line in (ROOT / "MODEL_SHA256SUMS").read_text().splitlines())}


def verify(folder, hashes):
    for name, expected in hashes.items():
        path = folder / name
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Backbone checksum mismatch: {path}")


def stage(existing):
    hashes = model_hashes()
    if existing is not None:
        existing = existing.resolve(strict=True)
        verify(existing, hashes)
        if DESTINATION.exists() or DESTINATION.is_symlink():
            if DESTINATION.resolve() != existing:
                raise FileExistsError(f"{DESTINATION} already points at a different location")
        else:
            DESTINATION.parent.mkdir(parents=True, exist_ok=True)
            DESTINATION.symlink_to(existing, target_is_directory=True)
    elif not DESTINATION.is_symlink():
        from huggingface_hub import hf_hub_download

        source = json.loads((ROOT / "source.json").read_text())
        for name in hashes:
            hf_hub_download(source["model_repository"], filename=name, revision=source["model_revision"],
                            local_dir=DESTINATION, token=False)
        verify(DESTINATION, hashes)
    else:
        verify(DESTINATION, hashes)
    print(f"Backbone verified at {DESTINATION}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing", type=Path, help="Reuse a directory containing the pinned Ouro files")
    stage(parser.parse_args().existing)
