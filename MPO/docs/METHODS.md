# Training methods

The release consolidates model-specific training drivers behind one interface. It retains the original pairing, token alignment, gradient kernels, credit functions, rollout nodes and prompt logic. The shared runner replaces cluster dispatch, external paths and private sampler caches. Some older comparison runs used recovery branches for which full launch records were unavailable. The runnable recipes describe the choices made here.

## Where to look

| Module | Responsibility |
|---|---|
| `configs/backbones.json` and `configs/methods.json` | Model and method settings |
| `mpo/config.py` | Overrides, schedules, short and coverage protocols |
| `mpo/budget.py` and `mpo/layout.py` | Rollout nodes and balanced PPO minibatches |
| `mpo/prompts.py` | Training prompts and second-turn instructions |
| `mpo/groups.py` | On-policy collection, rewards, probes, alignment and load distribution |
| `mpo/slicer.py` and `mpo/pairing.py` | Balanced, token-exact states and suffix matches |
| `mpo/reentry.py` and `mpo/crossq.py` | FIFO re-entry and global donor assignment |
| `mpo/kernels.py` and `mpo/grad_guard.py` | Chunked forward KL, detached teacher and gradient control |
| `mpo/dapo.py` and `mpo/credit.py` | Length shaping, group filtering and comparison-method credit |
| `mpo/update.py` | Frozen old-policy and reference scores, PPO and auxiliary optimization |
| `mpo/training.py` | Data parallelism, training state, checkpoint and resume |
| `mpo/sampling.py`, `mpo/worker.py` and `mpo/resident_merge.py` | Live HF sampling or a synchronized BF16 vLLM replica |
| `k16_16k/` | Shared benchmark protocol, answer verification and paired statistics |

## Default MPO

Use rank-32 LoRA, scale 64, zero dropout, no bias, AdamW without weight decay and BF16 on GPU. Qwen targets all seven attention and MLP projections. Phi uses its four fused projection types. A collection draws eight responses per group with temperature 0.7, top-p 0.95, top-k disabled and a 2,048-token training limit. Binary correctness uses the last boxed answer.

1. Consume the next original problems in frozen order. For seeds other than 42, shuffle that order with a seeded Python RNG. Pop old clean contexts first, up to the floor of one eighth of the collection. Re-entry draws from previously harvested states, with no direct access to gold solution text.
2. In original groups with correct and incorrect responses, cut correct trajectories at a balanced token boundary between 30% and 60% of their decoded length, as close to the midpoint as possible. Leave at least 32 suffix tokens. Prefer failed drafts with parsed answers, remove the final-answer segment, and enforce the history-length checks. The first valid match enters the FIFO. At most two distinct matches per group enter screening.
3. In the standard 4B and 7B configuration, clean re-entry supplies RL only. Form a clean and a dirty prefix that end at the same state. Teacher-force both policies on the same successful suffix, for up to 1,024 tokens. Only the dirty logits receive the auxiliary gradient. The full-vocabulary forward KL is averaged over tokens within each pair, then over pairs. `mpo/kernels.py` computes the exact dirty-logit gradient in 64-token blocks.
4. Keep the old policy fixed while scoring all minibatches of the collected data. Score the frozen reference with LoRA disabled. Center and standardize rewards within each group using population standard deviation plus `1e-6`. The clipped surrogate uses bounds 0.8 and 1.2. Reference K3 uses `expm1(d) - d` for reference minus current log-probability, normally clamped in FP32 to [−15, 15]. Use coefficient 0.01 and equal weight per response.
5. Distribute whole groups into updates of at most 48 groups for the Qwen MPO runs. Balanced splitting apportions clean groups by rounded cumulative counts, including partial batches. Reduce RL and screening gradients separately over all ranks. Multiply the screening gradient by 0.05 and cap its norm at 20% of the RL norm. Skip the auxiliary term when the RL norm vanishes. Combine, clip the global norm at 1 and step AdamW.

The budget nodes for the Qwen MPO schedule are 3,840, 19,200, 44,112, 88,224 and 132,336 responses. Use a peak rate of `1e-5`, a 5% generated-budget warmup and cosine decay to `1e-6`. Hold the floor after 132,336 responses until all originals are consumed. With the observed FIFO supply, the main endpoint was 101 collections, 151,008 responses and 394 updates. The matched-budget endpoint was 88 collections, 132,336 responses and 345 updates. Actual completion counts depend on harvested pairs.

## Variants and comparisons

| `--method` | Change |
|---|---|
| `MPO` | Main recipe with one-eighth clean re-entry |
| `MPO-0` | Turn off re-entry and retain same-question mixed-suffix KL |
| `CrossQ` | As MPO-0, with failure histories reassigned across distinct problems |
| `MPO-Mixed` | Increase the clean allowance to three eighths with mixed-suffix screening |
| `MPO-Dense` | Three-eighths allowance and screening for all group types, including re-entry |
| `MPO-CE`, `MPO-0-CE` | Dirty successful-suffix cross-entropy instead of the soft teacher, with and without re-entry |
| `MPO-Sign`, `MPO-PCGrad` | Hard sign gating or projection onto the plane orthogonal to the RL gradient on conflict |
| `GRPO` | Group-relative policy update without screening or re-entry |
| `DAPO` | Mixed-group selection, a 512-token overlong buffer, asymmetric upper clip 1.28 and accepted-token normalization |
| `MRT` | Two main trajectories, two initial probes and two continuation probes at each trajectory midpoint |
| `VinePPO` | Same eight samples, with separate pre-cut and post-cut token advantages |
| `SCoRe` | Four first attempts and four corresponding revisions, with two optimization stages |
| `RISE` | Two-turn success-weighted regression, an additional comparison outside the five main competitors |

CrossQ minimizes squared tokenizer-length differences with a linear assignment and dummy slots. It excludes donors with the same question, normalized question or history. It retries after excluding infeasible context lengths. Each donor can be used once per assignment. The original successful suffix and working state stay fixed.

MRT adds the change in estimated success probability between the midpoint and the initial state to the terminal reward, then centers the two returns. VinePPO assigns `V(mid) − V(initial)` before the cut and `reward − V(mid)` after it. Probe outputs consume the generation budget and do not enter the surrogate. SCoRe uses the first 30% of collections for the revision stage, with reference coefficients 0.1 and 0.01. Stage two uses revision reward plus progress and includes the first-attempt return. The RISE extension assigns a positive log-likelihood weight only to verified attempts. The exact functions are in `mpo/credit.py` and `mpo/groups.py`.

## Model-specific choices

- **Qwen3-4B.** The default 4B training prompt is the plain-text state template. The historical G0, MPO-0 and CrossQ comparisons used unclamped K3. Select `--protocol matched` for uniformly clipped controls or specify `--k3-clip` directly. The later CE and no-re-entry CE controls use the clipped objective. The dense A1 variant is balanced. Pass `--layout sequential` for the earlier U0 order.
- **Qwen2.5-7B.** The A3 coverage driver uses the plain-text training template. The comparison driver uses the system/user chat prompt and eight groups per collection, yielding 2,068 collections. The GRPO control uses FP32 K3 clipping, `3e-5` through step 621 and a `5e-6` cosine tail from step 622. Other historical 7B branches had different recovery points. This release provides the shared initial rate and a configurable `--lr`, without asserting the historical intervention times.
- **Phi-4-mini.** The main fixed-budget B192 profile uses a chat prompt, 192 groups per update and 87 collections. The learning rate is `3e-5`, except for stabilized DAPO at `5e-6` and the extra RISE run at `5e-7`. The archived B192 group function calls the pairer on clean rows before the mixed-suffix mode check. The `main` profile preserves that behavior for Phi MPO. Use `--no-reuse-clean-screen` for a strict RL-only control. The extended Phi `coverage` profile uses the 48-group optimizer schedule and a separate state prompt.
- **Sampling.** The native Qwen3 eight-worker schedule uses seed plus `4096 × collection + 192 × rank + local draw`. The chat comparator schedule uses the group number, rank and draw offsets. Smaller world sizes change request assignment. Standard training, public evaluation, triplet evaluation and updates use distinct prompts.
- **DAPO.** The 4B driver can accumulate accepted mixed groups across collections while the policy stays frozen and drops excess groups after an update. The Phi fixed-budget driver filters without refilling. The shared 7B driver filters within the collection. Unusable groups remain charged against the response budget.

## Reading the artifacts

`updates.jsonl` records IDs, view assignments, response counts, effective optimizer updates, per-kind alignment counts, gradient norms, conflict cosines, clipping, reference KL and timing. `step-NNNNN/stream.json` stores the FIFO and any pending DAPO groups. Its contents can contain model-generated text. Checkpoints are for local resumption and adapter evaluation. Publish derived scores only after reviewing the data terms and provenance.
