# Replay the frozen routed LoRA results

This bundle replays the main hard-routed LoRA comparisons in the paper. It contains the prepared inputs, two gate/input-offset checkpoints, two LoRA checkpoints, and the sealed Stage B references needed by the original runners. These runs use the frozen checkpoints. The earlier training runs, ablations, and speculative-decoding experiments in Appendix A have separate evidence under [evidence](../evidence/).

## Prerequisites

- Linux x86-64 or WSL with an NVIDIA GPU that supports BF16 and FlashAttention 2 and a driver compatible with CUDA 12.6. The reference GPU is an RTX 3060 Laptop GPU.
- Bash, GNU coreutils, Python 3.11+ and [uv](https://docs.astral.sh/uv/). The model runners use isolated Python 3.10 with the [original top-level dependency pins](runtime.txt).
- MBPP requires /usr/bin/bwrap, /usr/bin/python3, and libseccomp, with user namespaces available to bubblewrap. The greedy runner performs the sandbox preflight before processing completions.
- Roughly 3 GB for the pinned public backbone, plus the Python/CUDA wheel cache. The model download and inference run locally.

## Commands

From the repository root:

    ./reproduce/run.sh verify
    ./reproduce/run.sh setup
    ./reproduce/run.sh smoke outputs/smoke
    ./reproduce/run.sh nll outputs/routed-nll
    ./reproduce/run.sh greedy outputs/routed-greedy

The setup downloads nine pinned Ouro files from Hugging Face and verifies every SHA-256 checksum. To reuse an existing download, run:

    ./reproduce/run.sh setup --existing /path/to/Ouro-1.4B

Each run writes to a fresh output path. Smoke checks one NLL document per domain and exercises the greedy pipeline on two Math and four Code cases at cap 4, with four exact comparator replays at cap 256. Full NLL verifies all 680 document-region scores and their paired aggregate against the archive. Full greedy generates the routed arm on 96 GSM8K and 248 MBPP cases at cap 256, reuses the archived merged LoRA completions after replay checks, and compares all three paired outcome summaries to the paper. The original runs took about four minutes for NLL and about 1 hour 43 minutes for greedy.

The runtime checks compare the reported results exactly on the reference configuration. A different GPU or software stack can change BF16 outputs and cause a parity check to fail. A failure leaves the output directory available for inspection.

## Provenance

- [Source scope](source.json) identifies the experiment commit and upstream model revision. The Python files in [code](code/) are copied byte for byte from the sealed routed greedy bundle. The shared scoring path is the one used in the paper.
- [SHA256SUMS](SHA256SUMS) binds the vendored scripts, checkpoint files, prepared inputs, and comparison records. [MODEL_SHA256SUMS](MODEL_SHA256SUMS) binds the external model bytes.
- The prepared datasets are tokenized and screened subsets of [GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/e53f048856ff4f594e959d75785d2c2d37b678ee) (MIT) and [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp/tree/4bb6404fdc6cacfda99d4ac4205087b89d32030c) (CC BY 4.0), along with windows from [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9) (ODC-By), [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3) (CC BY-SA and GFDL as listed by the distributor), and [LAMBADA](https://huggingface.co/datasets/EleutherAI/lambada_openai/tree/900124bf3b8235c6daf21033af9948b3f07346c4). Prepared inputs retain their provenance and source identifiers. See the paper's bibliography for citations.
