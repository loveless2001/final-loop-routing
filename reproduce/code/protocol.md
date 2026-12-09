# Experiment protocol

## Upstream smoke

Use the first eight Ouro-1.4B GSM8K evaluation rows in the authors' order,
the authors' three-shot prompts and stopping rules, and their unchanged greedy
evaluator at seed 271828. Capture all 24 method rows, exact token-sequence
agreement, raw decode timings, and the runtime versions. Compare throughput
descriptively for these eight prompts. A mismatch or incomplete result blocks
using this run as the reference for a scheduler comparison.

## What a scheduler change would test

LoopAhead Appendix A.5 describes the greedy Ouro policy using three additional
LAD tokens per eligible call, with retention limited to free slots. We propose
changing which paths receive those slots. The upstream greedy scheduler already
offers the R2 top-1 alternative when it differs from R1. The proposed extra
candidate is the R1 runner-up, available before R2 feedback. The full-depth
verifier determines the committed sequence in all arms.

First estimate the additional candidate's oracle headroom while retaining R2
feedback. Then compare the upstream greedy policy, a length-only control based
on the existing sampling admission rule, and adaptive width versus lookahead at
the same row cap. Time only a variant that improves held-out replay. Keep the
verified baseline and input manifest available throughout.

Gemini reviewed the upstream smoke and proposed disjoint prompts across math,
code, prose, and BBH. The larger trace split and its run budget remain separate
from the eight-prompt smoke. Before timing, freeze calibration and evaluation
IDs and charge executed, discarded, and padded rows. For a timed comparison,
target at least 5% higher pooled decode throughput with exact greedy token
parity and report p95 latency by domain.

[LoopAhead Appendix A.5](https://arxiv.org/html/2610.21594v2#A1.SS5)

## Gate 1A local trace

The measurement targets the paper's description of native proposals and LAD
drafts entering the same candidate tree. In the pinned `fill_native`, each
eligible node contributes its first-loop winner and, when different, its
second-loop winner. Record a possible runner-up or copy child at the R1 readout
step. Keep the native proposal, suspension, and verifier code intact.

The triage slice fixes five math, code, BBH, and prose prompts per domain before
reading any traces. It uses the IDs in `trace_gate1.py`, skips prompts above
1,024 input tokens, and limits generation to 96 tokens. B0 prompts are excluded
from the triage. The first B0 prompt is used separately for a local readiness
check. The GPU buffer capacity follows each trace manifest to fit the local
RTX 3060. The native CUDA 12.6 baseline and vocabulary are pinned to B0-r1.

In untimed runs, the instrumentation returns the original native readout and
collects diagnostic top-three IDs with the existing logits method. Count the R1
runner-up only when the diagnostic winner agrees with the native winner and the
first two ranks are unambiguous. Count a copy match only over a causal prefix
with lookup lengths 4, 3 and 2, and cap the copied span at four tokens. Compare
each correct first token against the earliest stock child on the same parent.
Use the commit step for a restart. A same-step match is already available for
the next scheduler step and earns zero lead. Report both proposal sources,
overlap, original commit source, and lead in steps. The availability screen
does not execute the counterfactual provider workload or model its latency.

### Copy availability at node creation

The original receipt measures both providers at the R1 readout. Preserve that
measurement as the common-readout control. The offline audit also scores copy
when the stock anchor is created, when its token and branch prefix first exist.
For a span of up to four tokens, count a target once if a fully matching copy
prefix from any stock anchor arrives before the target child on its stock
parent. The audit distinguishes anchors on the verified prefix at creation
from speculative anchors that later match. Stock survival is observed in
hindsight. No counterfactual slot allocation or execution is simulated.

The code-length control keeps the five Gate 1A HumanEval prompts and extends
their cap from 96 to 256 tokens. It is a calibration check of how much copy
coverage comes from the echoed signature and docstring. The native stop
rules, verifier and scheduler stay fixed.

## Gate 1B paired scheduler interventions

LoopAhead §3.2 states, “Native proposals and LAD drafts enter the same tree.”
The experimental overlay adds candidate sources at that interface. Each arm
uses the stock tree, duplicate-child sharing, conflict checks, and full-depth
verification, with at most 32 retained nodes and 16 executed per batch.

The no-policy overlay must reproduce the saved stock tokens and row counts.
The R1 oracle admits an unambiguous runner-up only on the AR reference path and
after the native first and second candidates receive their slots. Copy looks up
the prompt and the candidate's own causal path. It considers newly retained
native anchors, uses the nearest eligible matching anchor, and proposes up to
three tokens once per step before the stock LAD admission. A copied child can
take LAD's place on its anchor. The prefill root is also eligible. The copy arm
never receives the AR answer.

Compare per-prompt greedy parity, pipeline steps, executed, discarded and padded
rows, delayed execution and proposal commits by actual child origin. Use the
18-prompt Gate 1A slice and report the five longer code controls separately.
The R1 arm is an oracle intervention. The local runs are untimed calibration.

The copy-width ablation changes the suffix minimum from two to three tokens.
It holds the three-token proposal cap, anchor order, prompts, and scheduler
fixed. Compare against the already paired stock and width-two receipts.

[LoopAhead §3.2](https://arxiv.org/html/2610.21594v2#S3.SS2)

## Experiment 2 · Shared Prefix KV

Final-Loop Mixtures §3.1 says, “Each branch attends only to its own earlier
states, and all branches share loops 1, ..., L−1.” In the shared-KV arm, every
specialist final-loop layer attends to that layer's generalist K/V at positions
strictly before the query, plus the specialist's current K/V. Persist only
the generalist's cache. Compare the same shared-KV rule in masked full-sequence
attention and in token-by-token attention over a cache. Compare its quality
separately to a specialist that attends to its own earlier K/V.

### Stage 2A · Frozen diagnostics

Use the pinned Ouro-1.4B weights and the same output head for each normalized
loop state. Score the same shifted token IDs at all four depths and verify the
L4 projection against the ordinary frozen forward. Freeze 16 rows per corpus
before inference. Use windows up to 192 tokens from the pinned first shard of
FineWeb-Edu 10BT, WikiText-103 raw test, HumanEval prompt plus reference code,
and MATH500 problem plus solution. Use complete English LAMBADA passages and
report last-word token NLL and whole-word greedy exact match separately.
These small slices are calibration. Reserve the frozen document IDs from any
later adapter training. HumanEval and MATH500 are language-modeling probes.
The L3-to-L4 comparison characterizes the stock checkpoint's loop readouts.

For attention, compare an explicit mask and an LSE merge to a serial strict
prefix with a separate self slot. Use synthetic shapes and the frozen first
layer's actual final-loop projections and RoPE. Both arithmetic tests use
FP32 accumulation and either FP32 or BF16 inputs and outputs. Record the
maximum absolute error and test that earlier specialist values do not leak
into later rows. Full-specialist decoding and optimized-kernel equivalence
remain Stage 2B checks.

### Stage 2B · Matched always-on arms

Compare plain, a post-loop readout mixture, separate-KV final-loop branching,
and shared-KV final-loop branching. Freeze the base. Match the three learned
arms on adapter parameters, initialization, token order, optimizer and update
count. Mix normalized distributions using FP32 log-softmax and logaddexp.
Evaluate paired mean NLL by held-out corpus and frequency bucket. Derive rare
token buckets from the future training corpus. Report document-bootstrap
intervals, PPL, and LAMBADA word metrics. Exclude the diagnostic and held-out
documents from adapter training.

The primary OOD score is the unweighted average of per-corpus mean NLL
on WikiText-103, HumanEval, MATH500 and LAMBADA passages. Resample the same
documents for both paired arms within each corpus, then average the four
corpus losses. The separate-KV improvement over plain and the readout
mixture must have a positive lower bound in the paired 95% interval. Its
point improvement over the readout mixture must reach 0.005 nat/token.
The shared-KV improvement over plain must also have a positive lower bound.
The shared-KV point gain must retain at least half the separate-KV point gain
against each of plain and the readout mixture before sparse routing. Report
LAMBADA target-word measures and rare-token buckets alongside the primary
score. The cache ratio counts persistent K/V only. Record scratch memory and
runtime separately. Compute the readout certificate on a qualifying trained
mixture in a separate analysis.

Begin with a 262,144-token feasibility probe per learned arm, then use at
most 2,097,152 tokens per learned arm for a small calibration if the probe
validates execution. The feasibility probe checks exactness, gradients,
memory and throughput. Apply the quality gates at calibration. Use a matched
512-wide bottleneck, 256-token sequences and 4,096 tokens per optimizer
update. Use 6 linear warmup updates for the 64-update probe and 32 for the
512-update calibration. Run the frozen prefix and
ordinary final loop without gradients. Allow gradients through the frozen
specialist final loop into the offset network. Interpret a null result within
the tested token budget.

`stage2b.py` checks full-loop equivalence on two 16-token frozen fixtures and
checks adapter gradients locally. Report the FP32 and BF16 results, the stock
packed versus cache control, and the specialist influence outside its own
position. `stage2b_probe.py prepare` freezes the 262,144 targets per arm from a
second pinned FineWeb-Edu shard. It verifies separation from the Stage 2A
documents by ID and content hash. `stage2b_probe.py run` consumes this manifest,
uses the same examples in every arm, and writes adapter weights and runtime
measurements. The full probe checks the full-loop precision gate before
training. A shorter local run verifies optimizer execution at the registered
sequence length and tokens per update.

Record gate mean, gate standard deviation and offset RMS on the first
microbatch of each optimizer update when available. Exclude the adapter norm
weight and gate bias from weight decay. The precision audit also records a
candidate stock-relative test on five fresh fixtures spanning the five
corpora. It checks hidden and logit maximum and RMS errors against 1.25 times
their matching stock BF16 errors, plus both cross-argmax margins against
0.125 logit. Treat the original two fixtures separately as calibration for
this proposal. The cached-decode comparison retains the registered equivalence
criteria.

The explicitly scoped local `--packed-only` probe uses packed sequences for
training and evaluation. It requires FP32 full-loop equivalence and records
the registered BF16 cached-decode outcome. Use the reserved Stage 2A slice
to inspect loss and the optimizer log to inspect the adapter, gate, memory
and throughput. Apply the Stage 2B quality gates and cached-decode criteria
to their original comparisons.

The 512-update calibration starts each adapter from the same initialized
weights. It uses linear warmup to 0.0003 over 32 updates and holds that rate
for the remaining updates. The evaluation uses the sealed 268-document slice
after training all three arms. Score each document with the FP32 normalized
mixture and draw 10,000 paired document bootstrap replicates with seed
271828. Flag rare targets using the bottom decile of observed training type
counts, including any unseen target IDs. Keep targets tied at the cutoff.
Report coverage for that bucket. The B1/B2 quality results apply to packed
scoring, and cached-decode equivalence has its own gate.

Planning rates on 7 Dec 2026 give $0.00066972 per second for one A100-40GB,
two physical CPU cores and 16 GiB of RAM. Assume 500–2,000 processed tokens/s,
163,840 held-out evaluation tokens across two rounds and four arms, and
120–300 seconds of startup. The feasibility probe is about $0.40–1.48 and
the larger calibration about $2.24–8.85 in compute charges. These estimates
depend on measured training throughput and the final execution configuration.
Price storage and transfer separately.

[Final-Loop Mixtures §3.1](https://arxiv.org/html/2612.04683v1#S3.SS1)

[Modal published prices](https://modal.com/pricing)

## Proposed follow-on · Branch inside the final loop

The Final-Loop Mixtures placement ablation says, “Everything after the split
runs once per branch,” and tests splits at loop boundaries. Test an internal
split in Ouro's fourth loop with the same frozen backbone, optimizer and
adapter. Reuse the stock hidden state before the last `k` layers as the
specialist's starting point. The specialist reruns those layers with its own
causal K/V. Apply the outer loop norm after the suffix, in its stock position.
Multi-Branch Transformer provides related work on sharing early transformer
layers before independently parameterized branches. [Final-Loop Mixtures §5.2](https://arxiv.org/html/2612.04683v1#S5.SS2) · [Multi-Branch Transformer](https://arxiv.org/abs/2611.19800)

| Arm | Separate suffix layers | Persistent BF16 KV per token | Extra linear MACs vs plain |
|---|---:|---:|---:|
| Readout mixture | 0 | 768 KiB | 2.0% |
| Late specialist | 4 | 800 KiB | 6.1% |
| Late specialist | 8 | 832 KiB | 10.2% |
| Full separate KV | 24 | 960 KiB | 26.5% |

Linear MAC estimates charge the attention projections, FFNs, both LM heads
for mixtures and the adapter. Measure attention-score work, realized peak
memory, training throughput and decode latency separately. The frozen
four-loop generalist prefix still runs on each training example. Each
separate suffix needs earlier suffix K/V at decode time. The greedy
certificate can save its second readout when the bound applies.

Start with `k=8`. Verify zero-offset parity with the frozen stock path,
actual suffix cache bytes, and packed versus cached top-1 before timing.
Use the same 2,097,152 training targets per learned arm for the quality
comparison. Treat the existing 268 documents as development data and freeze
a fresh document-disjoint evaluation before scoring the final comparison.
Rescore the existing plain, readout-mixture and `k=24` checkpoints on that
same set. Require the B1 quality checks and a point gain against plain at
least 70% of the `k=24` gain when that reference gain is positive. Consider
`k=4` after the `k=8` development comparison, with final testing specified
before accessing the new evaluation results.

The frozen preflight used two 16-position fixtures with synthetic offsets.
Zero-offset packed output matched stock for `k=4`, `k=8` and `k=24`. The
actual additional cache was 32, 64 and 192 KiB per token, respectively.
BF16 packed and cached top-1 matched 32/32, 32/32 and 31/32 on these fixtures.
Maximum logit drift was 0.125, 0.15625 and 0.25. The diagnostics use the
frozen checkpoint ahead of adapter training. Keep the held-out trained
parity test as a separate decision. [Frozen preflight](receipts/late-layer-preflight/summary.json)

The pinned WikiText-103 raw test contains 27 candidate articles after
excluding articles used in both earlier evaluations. For a larger token
sample from these articles, use non-overlapping windows and sum document
losses and token counts before the document-level bootstrap.

The sealed `k=8` comparison uses 249 fresh documents and 46,833 targets per
arm, including two non-overlapping windows from each of the 27 WikiText
articles. Reserve the evaluation manifest by document ID and source text
hash against the training and previously scored manifests. The local run
trains one fresh `k=8` adapter with the registered 512-update schedule and
then scores all four paired arms. It records zero-offset packed parity as
a startup check and leaves trained cached-decode equivalence unassessed.

## Post-loop gate on the frozen full separate-KV branch

Section 3.1 defines the pre-loop gate in the sentence that begins “Every
branch runs the shared last loop and the shared readout.” In Eq. (4), the
gate is a function of the state before the last loop. Add a residual to
that gate's logit and let the residual see the results from the two
branches. Keep Ouro, the `sep_kv` offset and the original gate frozen.
[Final-Loop Mixtures §3.1](https://arxiv.org/html/2612.04683v1#S3.SS1)

Each residual is a zero-initialized linear map to one logit. The
`gate_dist` map sees each branch's entropy divided by log vocabulary
size, top probability and top-two probability gap, plus Jensen–Shannon
divergence divided by log 2. The `gate_post_h` map sees the concatenated
RMS-normalized base state, specialist state and their difference.
`gate_post_hp` sees both sets of features. Use the original gate logit
in all three arms to give them an identical starting distribution.
Use one no-gradient dual branch forward per sequence, FP32 log
probabilities, and matched AdamW updates at a peak learning rate of
0.0003 with 32 steps of linear warmup. Train on the same 2,097,152 ordered
targets over 512 updates as the original calibration.

Rank the three arms by OOD macro NLL gain against `sep_kv` on the existing
268-document development set. Select the arm with the largest strictly
positive gain, with ties in the order listed above. If no arm gains, end
after development. Otherwise score just the selected arm, `sep_kv` and
`plain` on the new holdout. Require at least 0.002 nat per token of OOD
macro gain over `sep_kv` and a positive lower bound from a paired 95%
confidence interval. Resample 10,000 times by document within each domain,
take token-weighted NLL for each domain and average the four OOD domains.

Freeze the new holdout before training. Exclude IDs and source text digests
from Stage 2A, the original calibration train and dev sets, and the 249
late-branch holdout documents. Use the pinned WikiText-103 raw validation
split and exclude the raw test article titles. Sum the nonoverlapping
WikiText windows within each article before resampling. Use all remaining
eligible HumanEval documents. Keep the model's evaluations of this
holdout behind the recorded dev selection.

This experiment measures packed next-token quality. The hidden-state gate
can be computed before the readout. The distribution gates use both
readouts. Cached decode, certificate skip rates and latency require
separate measurement.

## Cached decode for the trained full separate-KV branch

Section 6.2 says that “in generation its branches run side by side as one
batch.” Start with the trained calibration `sep_kv` checkpoint, using the
native Ouro cache for stock and an independent cache for layers 72–95 of
the specialist. Check this serial reference before implementing the
batched last loop. [Final-Loop Mixtures §6.2](https://arxiv.org/html/2612.04683v1#S6.SS2)

Use the first 32 positions of Stage 2A diagnostic rows 0, 16, 32, 48, 61
and 64, in zero-based order. Compare packed and one-token cached BF16
for the same prefixes. Report stock control errors, specialist errors,
and normalized mixture top-1 agreement. Also read out the collected
cached states with the packed head shape to diagnose projection rounding.
Reuse the Stage 2B BF16 limits of 0.03125 for specialist hidden states
and 0.125 for specialist logits. Require exact specialist and mixture
top-1 and zero false certificates on these fixtures. Verify actual K/V
bytes from the populated cache slots.

Only after that comparison passes, check greedy parity with the batched
last loop and the same path with certificate enabled. Preserve the
specialist cache at every token, including tokens with a certified base
winner. Compare these paths with stock Ouro L4 on local batch-size-one
prompts with fixed decode lengths. Measure p50 and p95 decode time,
certificate coverage and peak GPU memory.

## GSM8K adaptation with a final-loop specialist or LoRA

Section 3.1 says that “Each branch attends only to its own earlier states”
and shares the first `L-1` loops. Test whether the specialist's separate
last loop preserves general-text quality when adapted to math. Use
the same frozen Ouro checkpoint for `plain`, a fresh `sep_kv` adapter,
and LoRA on the Q and V projections applied only in Loop 4. Both learned
arms begin with a zero update to the plain distribution. Compare
2,101,249 specialist parameters with 2,101,248 LoRA parameters. Use rank
11 for Q throughout and rank 11 for V in nine evenly spaced layers,
with V rank 10 elsewhere. [Final-Loop Mixtures §3.1](https://arxiv.org/html/2612.04683v1#S3.SS1) · [LoRA](https://arxiv.org/abs/2106.09685)

Freeze 2,048 GSM8K train questions and 96 questions from the original
test split before training, using the pinned corpus already on disk.
Exclude the upstream first eight test rows and exact normalized question
matches across splits. Use one question per causal window, train only
on the solution and end-of-sequence targets, and use the same token order
and 128 AdamW updates in both arms. Use 16 questions per update and warm
up to 0.0003 over the first 16 updates. Evaluate only the final checkpoint
of each arm. [GSM8K](https://github.com/openai/grade-school-math)

Score numeric-answer exact match with packed greedy generation for at
most 96 tokens. Record parse coverage, the length cap, and teacher-forced
solution and answer NLL against the same gold targets. For retention,
score FineWeb-Edu, WikiText-103 and LAMBADA from the sealed calibration
slice, averaging their per-domain token-weighted NLL. Use paired
document bootstrap intervals with 10,000 draws and seed 271828.
An interpretation at matched math gain requires a positive lower CI
bound for each arm against plain and a paired 95% CI for the difference
between adapted arms within ±5 percentage points in math accuracy. If
that condition fails, report the measured gains and general-text
changes at the fixed training budget.

This pilot uses packed evaluation because trained separate-KV cached
equivalence did not pass. It measures adaptation quality and general-text
retention on these slices. The Loop 4 LoRA placement and its fixed
training schedule bound the comparison.

### GSM8K cap sensitivity

GSM8K §4.1 says that “Test performance is determined by a single low
temperature (T = 0) sample for each test problem.” The original greedy
pilot used one row of position IDs for a batch of eight. The pinned
packed FlashAttention path uses the position IDs to locate the start
of each sequence, so the original greedy scores and their math-matching
verdict are invalid. Teacher-forced training, NLL and gate measurements
used one sequence per call. [Training Verifiers to Solve Math Word Problems §4.1](https://arxiv.org/pdf/2110.14168)

Rescore all 96 pilot questions with the same stock checkpoint and both
saved adapters. Pass one position-ID row per sequence to the native
forward and final-loop attention. Keep the original prompts,
greedy sampling, answer parser and stopping rules. Before
scoring, compare batch 8 with singleton calls on the first eight
prompts at their maximum prompt width and at the longest generation
width. Require finite log probabilities, exact top-1 and no more than
0.125 absolute log probability error on those comparisons.
The corrected batch exceeded this bound and disagreed at top-1 for
both adapted arms at the longest width. Use the packed singleton
reference for the official evaluation.
Record the corrected output at step 96 on the same trajectory that
continues to step 256. Preserve the prior greedy receipt and the aborted
replay as historical artifacts.

Report counts correct, parse coverage and the cap-hit rate for each arm.
Use paired question bootstrap intervals for the arm differences at
256 and for the change from 96 to 256. Apply the same ±5 percentage
point matching criterion at cap 256. This uses the same questions as the
pilot to measure sensitivity to the cap. Use the archived teacher-forced
NLL as the paired text-retention measurement.

For the trained specialist, record mean gate weight on teacher-forced
GSM8K solution targets and on FineWeb-Edu, WikiText-103 and LAMBADA text
targets. Report the document counts and within-domain bootstrap
intervals. These describe gate weights under the given prefixes.

### GSM8K checkpoint gate and LoRA scale interventions

Section 5.1 reports that fixing the gate at one-half retains part of
the full mixture's gain. On the frozen GSM8K specialist checkpoint,
measure what changing the mixture weight does with the two learned
branch distributions held fixed. [Final-Loop Mixtures §5.1](https://arxiv.org/html/2612.04683v1#S5.SS1)

Score the learned gate and fixed specialist weights in the grid
`{0, 0.25, 0.5, 0.75, 1}`. Use the same grid to multiply the FP32 LoRA
residual before casting it to the projection dtype. The zero endpoints
share the frozen stock forward. Keep the two trained checkpoints and
all pilot inputs frozen. Evaluate packed at batch size one and verify
stock, learned gate and unscaled LoRA against the archived per-document
teacher-forced NLL.

The primary axes are target-weighted solution NLL on 96 GSM8K
questions and the macro NLL across FineWeb-Edu, WikiText-103 and LAMBADA
on 168 documents. Record GSM8K answer NLL and each text domain alongside
them. Use 10,000 paired document bootstrap draws with seed 271828
for contrasts on each primary axis. Among points with general-text
NLL at or below the learned-gate point estimate, report the lowest
observed solution NLL within each comparison family. Comparisons
use the fixed grid and pointwise intervals. The experiment measures
teacher-forced NLL on previously scored slices.

### Hard expert interleaving in a single final-loop history

Section 3.1 says that “Each branch attends only to its own earlier
states, and all branches share loops 1, …, L−1.” In this intervention
each token chooses the stock state or the learned specialist offset
before the final loop, using the frozen gate and a threshold of
0.50 or 0.65. Run the native final loop over this one mixed sequence.
Its causal attention sees earlier states produced in the same mixed
history. [Final-Loop Mixtures §3.1](https://arxiv.org/html/2612.04683v1#S3.SS1)

Evaluate in packed batch size one on the same 96 GSM8K questions and
168 text documents. Compare with stock, the learned soft mixture and
Loop 4 LoRA at scale 0.75. Reproduce the archived teacher-forced NLL
of all three references. Before scoring, check the all-stock and
all-specialist endpoints and verify that changing the routed future
preserves the causal prefix on two fixed mixed fixtures.

Freeze 24 prose–math–prose sequences before scoring. Take the first
24 GSM8K prompts and solutions, removing their final end-of-sequence
tokens. Use distinct pairs of prose windows from the three general
domains in round-robin order. Use at most 64 tokens per prose segment.
Also score an intervention that routes the entire math span to the
specialist and both prose spans to stock. Measure NLL over the math
solution, prelude, following prose, the first 16 targets in each new
span and the rest of the following prose. Record the observed expert
fraction and switches in each scoring region.

Use paired document bootstrap intervals with 10,000 draws and seed
271828. The mixed-context results describe changes under the same
stitched prefixes. This is an evaluation of packed next-token quality.
One final-loop history is the design. Cached equivalence, memory
allocation and decode latency require separate measurement.

### Greedy evaluation of hard interleaving

Run hard routing at threshold 0.65 and Loop 4 LoRA at residual scale
0.75 on the same 96 GSM8K questions as the corrected singleton pilot.
Use the native first three loops with no cache, followed by one
final loop per packed evaluation. Verify the three-loop prefix and
both experimental readouts bit-for-bit against the original full
prefix replay at four fixed prompt or solution widths. Preserve the
original greedy parser and stopping rules. Record cap 96 on the same
trajectory that continues to cap 256, and record the route selected
for each next-token prediction.

Compare against the sealed batch-one scores for stock, the learned
soft mixture and full-scale LoRA. Use 10,000 paired question bootstrap
draws with seed 271828. H1 requires the lower 95% confidence bound
for hard routing minus the soft mixture at cap 256 to reach −5
percentage points. Its repetition check flags any completion whose
last 64 tokens repeat a period of one to eight tokens. H1 also
requires zero such flags for hard routing. Record parse coverage
and token caps. Keep the proposed two-expert training behind H1.

### Exploratory Math and Code interleaving

The new authorization in lab message 28340 opens this experiment
after H1 missed its registered lower bound. It preserves the H1 result.
Test a single causal final-loop history with stock, Math and Code states.
At each position, select the largest frozen expert gate above 0.65, with
ties going to Math. Use stock when neither exceeds the threshold. Compare
this router with the corresponding single-expert hard arms.
[Final-Loop Mixtures §3.1](https://arxiv.org/html/2612.04683v1#S3.SS1)

Use the screened IDs from official MBPP full train and the pinned
sanitized test. Filter for valid solution syntax and at most 256 tokens
including instructions, one public assertion, solution and EOS. Preserve
the remaining tests for an isolated evaluation. Use the same seeded
epoch shuffles to make 2,048 examples for fresh Code separate-KV and
Code Q/V LoRA in Loop 4. Both arms start at the stock distribution and
use the same 128 updates and singleton optimizer as the Math pilot.
Keep the existing Math weights frozen.
[MBPP at the selected revision](https://huggingface.co/datasets/google-research-datasets/mbpp/tree/4bb6404fdc6cacfda99d4ac4205087b89d32030c)

Score a Cartesian grid of residual scales `{0, 0.5, 0.75, 1.0}` for
Math and Code LoRA, using stock for `(0,0)`. Sum the two residuals in FP32
before the projection cast. Compare solution NLL on 96 GSM8K questions
and the eligible MBPP test problems, general macro NLL on the 168 text
documents, and mixed macro NLL on 24 prose–code–math–prose contexts.
Weight the four scored segments equally in the mixed macro, and record
routing counts and the first 16 targets at each transition. Resample
all regions of a mixed document together for 10,000 paired draws.

Report the exploratory M1 criterion against the three diagonal merges
and separately across the full nonzero grid. It requires no increase
in point NLL on the four axes and a pointwise CI95 below zero on at
least two axes for each reference. Treat this as a screen on the
registered NLL slices. Greedy accuracy and functional Code correctness
are separate evaluations.

#### Exploratory functional comparison after the NLL screen

Compare the raw two-expert router with the tested LoRA merge having
the lowest MBPP solution NLL. This selects Math 0.75 and Code 0.50
on the existing NLL slice. Use the same 96 GSM8K prompts and the 248
MBPP test prompts at cap 256, with packed greedy decoding at batch
size one. Match the native three-loop prefix and final-loop readouts
on fixed Math and Code fixtures before scoring. Use the prior GSM8K
answer parser. Generate each Code completion as a single sample and
run the held-back assertions with Python in a local sandbox.

Check sandbox isolation, syscall restrictions, resource limits and
success and failure reporting before running completions. Run the
canonical Code solutions in the same sandbox first. Report pass@1
across all Code tasks and across the common subset whose canonical
solutions pass. Keep paired question bootstrap intervals. The Code
scope is held-back asserted behavior under this runner. Selection of
the LoRA comparator on the same data makes this a pilot comparison.

#### Code offset and short-schedule diagnostic

Scale only the frozen Code specialist's learned FP32 offset before
casting to the backbone dtype and adding it to the pre-loop state.
Use scales 0.25, 0.50, 0.75 and 1.0 in both hard Code alone and hard
Math/Code. The same gate chooses routes at all scales. Reproduce unit
scale exactly against the Stage B archive. [Final-Loop Mixtures §1](https://arxiv.org/html/2612.04683v1#S1)

After that comparison, train a fresh matched Code adapter and LoRA
pair using the first 320 distinct entries of the sealed Code order.
Train for 20 updates over 16 sequences per update, with a four-update
linear warmup to 0.0003 and the original optimizer thereafter.
Keep the Math checkpoints fixed. Repeat the same offset sweep and
Cartesian LoRA grid under the short Code schedule. Compare matching
arms between schedules with paired document bootstrap intervals.
The shorter schedule changes both exposure and warmup.

On each schedule, report the best tested LoRA merge by MBPP NLL and
the hard-routing differences on all four existing NLL axes. Report
M1 under the existing criteria. Consider greedy follow-up only if a
routed variant is at most 0.01 nat/token worse on each axis than
that schedule's Code-best LoRA point. This exploratory point-estimate
screen is fixed before full scoring.

#### Frozen hard-routed Q/V LoRA

Reuse the full Stage B gate and LoRA checkpoints and the original
Plain/Math/Code choices at threshold 0.65. In the packed final loop,
apply only the selected Math 0.75 or Code 0.50 LoRA residual to each
token's Q/V projections. Plain applies neither residual. Compute both
residual arrays at fixed shape and select before adding them to Q/V.
Run one causal history. Use the sealed Stage B documents and check the three
constant-route endpoints, causality, and route parity.

Compare to the sealed merged Math 0.75 / Code 0.50 LoRA using the same
paired four-axis NLL reduction and 10,000 bootstrap draws. Report M1
against that comparator, the diagonal, and the full tested grid.
This diagnostic uses frozen weights and packed scoring.

##### Frozen routed LoRA greedy follow-up

The packed NLL pilot misses M1 and is within +0.01 nat/token of the
fixed merged comparator on each of the four axes. Run an exploratory
functional comparison on the same 96 GSM8K and 248 MBPP cases with
singleton packed greedy at cap 256. Generate only the frozen routed
arm. Pair it against the sealed merged LoRA 0.75/0.50 generations after
replaying Math and Code fixtures at cap 256. Retain the original parser
and the same isolated MBPP assertions. Rerun the canonical MBPP
solutions and confirm their verdicts agree before scoring completions.
Report paired 95% intervals on GSM8K, all MBPP, and the canonical-valid
MBPP subset. The follow-up does not change the registered M1 result.
