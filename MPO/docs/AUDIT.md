# Result provenance and interpretation

## What the offline replay checks

Run `python replay_table.py` from the code root. The input `replay/counts.npz` contains question-level success counts from the archived evaluations. The three triplet rows count successes out of 16 for Clean, Unrelated and Wrong. A fourth row stores 16 for a nonzero Wrong count and zero otherwise. Public columns store successes out of 16 in dataset order. The replay checks the 825 IDs, the five public dataset sizes and the Wrong pass indicator. It independently recalculates the 21 policy rows in `replay/table1.csv`, with 11 numeric columns each. The check allows half a unit in the last displayed decimal place.

`replay/sources.json` lists digests of the numerical source files. The bundled counts omit raw completions, public question text, user identities, checkpoints and job records. `--paired` adds a paired Wrong contrast for each family using a fixed resampling procedure. Those additional intervals and unadjusted p values describe the supplied counts. A manuscript table that uses a different bootstrap sequence or multiplicity family can report different endpoints.

## Qwen3-4B provenance exception

The archived evaluation manifest for the historical 101-collection row named E43 while its wrapper selected A3 at step 101. The response logs do not bind each item to an adapter digest. The numbers below preserve what can be checked. The recovery data have a distinct generation run and per-response adapter binding. Compare each policy with the control in the same block.

| Evaluation source | Policy | Clean | Unrelated | Wrong | Wrong Pass@16 |
|---|---|---:|---:|---:|---:|
| Historical table | GRPO | 55.11 | 28.39 | 21.52 | 50.18 |
| Historical table, adapter identity unresolved | MPO label | 56.25 | 36.70 | 38.86 | 65.82 |
| Recovery, verified adapter | GRPO | 55.21 | 28.40 | 22.07 | 51.76 |
| Recovery, verified adapter | MPO | 56.52 | 36.23 | 38.66 | 65.58 |

The historical Wrong difference is +17.33 pp. The recovery comparison is +16.59 pp. The table replay supports a check of the arithmetic only. The historical identity discrepancy remains unresolved.

## Phi fixed-budget exception

`replay/screen_pairs.csv` holds per-collection counts derived from the optimizer logs. These give the following auxiliary training pairs.

| Main checkpoint | Collections | Mixed suffix | Clean re-entry | Total |
|---|---:|---:|---:|---:|
| Phi-4-mini | 87 | 8,895 | 4,086 | 12,981 |
| Qwen3-4B | 101 | 13,847 | 0 | 13,847 |
| Qwen2.5-7B | 101 | 13,390 | 0 | 13,390 |

The 87-collection Phi checkpoint trains on some clean re-entry pairs as well as successful mixed suffixes. The `main` profile reflects the archived dispatch order in the pair selector. A strict RL-only clean re-entry run is a separate control and uses `--no-reuse-clean-screen`. The two Qwen main profiles already apply the strict rule.

## Other choices

- The paper-facing Phi DAPO row uses the stabilized `5e-6` run. The 7B GRPO row uses the `7B_GRPO_fair_s42` control with 2,068 collections. Earlier uncapped and lower-rate controls are outside this row.
- The paper-facing MPO method corresponds to the A3 family. All-group, high-re-entry variants are identified separately as MPO-Dense.
- Archived training variants have different update counts and engine versions. The shared implementation preserves the objectives and reporting units. Some original machine-specific comparison launch settings, optimizer interventions and restarts could not be recovered in full. The release exposes its settings through `--describe`. Reproduction of the individual stochastic trajectories is unverified.
- The 300-question intervention is a separate supplemental evaluation. It is excluded from Table 1.
