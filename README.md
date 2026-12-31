# When a Wrong Draft Lingers
## Markov-Consistent Policy Optimization for LLM Reasoning

Can a model ignore a failed draft once it has a valid working state? On 825 matched problems, MPO improves accuracy after a wrong draft over GRPO on all three backbones.

[Training and inference](MPO/) · [OOD-History-Triplet](OOD-History-Triplet/) · [Results CSV](MPO/replay/table1.csv) · [Result provenance](MPO/docs/AUDIT.md)

### Why discarded drafts matter

<p align="center"><img src="figures/motivation.png" width="540" alt="A model repeats a discarded sum of 6 despite a corrected state giving roots 1 and 2."></p>

**Figure 1.** The correct roots sum to 3. The earlier draft can still steer the model toward 6.

### How MPO trains

![MPO training on Qwen](figures/method.png)

**Figure 2.** MPO pairs successful and failed attempts on the same problem, encourages consistent predictions across histories, and reuses working states without the failed draft.

### Table 1. Recovery and single-turn performance

Scores are Avg@16 (%) except for Wrong Pass@16. G_sem is Unrelated minus Wrong in percentage points, computed before rounding. Math Avg weights the four math benchmarks equally.

| Model | Policy | Clean | Unrelated | Wrong | G_sem ↓ | Wrong Pass@16 | MATH-500 | Minerva Math | OlympiadBench | AIME 24–25 | Math Avg | GPQA-Diamond |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Phi-4-mini-Instruct | Base | 37.83 | 37.37 | 27.42 | 9.95 | 59.03 | 52.95 | 20.08 | 25.07 | 5.62 | 25.93 | 23.67 |
|  | GRPO | 41.24 | 38.67 | 27.06 | 11.61 | 57.09 | 59.99 | 21.85 | 26.62 | 6.35 | 28.70 | 26.26 |
|  | DAPO | 40.70 | 39.18 | 27.54 | 11.64 | 58.06 | 61.04 | 22.22 | 27.33 | 5.42 | 29.00 | 25.63 |
|  | MRT | 37.85 | 37.97 | 27.12 | 10.85 | 58.42 | 54.15 | 19.49 | 24.99 | 5.10 | 25.93 | 21.97 |
|  | VinePPO | 40.43 | 39.25 | 28.00 | 11.25 | 58.18 | 58.25 | 20.54 | 26.87 | 6.67 | 28.08 | 23.71 |
|  | SCoRe | 40.73 | 37.90 | 27.50 | 10.40 | 58.79 | 58.31 | 21.74 | 26.49 | 5.73 | 28.07 | 23.90 |
|  | **MPO** | 39.93 | 39.08 | 31.54 | 7.54 | 62.18 | 61.06 | 22.43 | 27.83 | 5.94 | 29.31 | 23.99 |
| Qwen3-4B-Base | Base | 49.83 | 31.09 | 23.00 | 8.09 | 54.42 | 67.39 | 24.61 | 30.84 | 8.23 | 32.77 | 16.35 |
|  | GRPO | 55.11 | 28.39 | 21.52 | 6.86 | 50.18 | 75.51 | 31.11 | 39.00 | 11.35 | 39.25 | 19.26 |
|  | DAPO | 54.92 | 23.20 | 17.83 | 5.36 | 44.48 | 75.38 | 31.50 | 38.97 | 11.04 | 39.22 | 21.46 |
|  | MRT | 53.42 | 30.76 | 23.22 | 7.54 | 52.61 | 74.31 | 29.14 | 36.52 | 9.38 | 37.34 | 18.88 |
|  | VinePPO | 54.04 | 26.82 | 21.89 | 4.92 | 51.15 | 74.56 | 29.71 | 37.38 | 10.42 | 38.02 | 17.99 |
|  | SCoRe | 52.48 | 34.38 | 24.14 | 10.23 | 52.61 | 72.92 | 28.47 | 35.91 | 9.06 | 36.59 | 21.15 |
|  | **MPO** | 56.25 | 36.70 | 38.86 | -2.16 | 65.82 | 75.91 | 32.77 | 38.37 | 11.25 | 39.57 | 24.12 |
| Qwen2.5-7B-Instruct | Base | 53.97 | 51.83 | 35.97 | 15.86 | 59.27 | 74.86 | 30.15 | 37.51 | 10.00 | 38.13 | 32.17 |
|  | GRPO | 54.14 | 51.98 | 34.80 | 17.18 | 57.94 | 74.41 | 31.25 | 37.91 | 9.69 | 38.32 | 32.48 |
|  | DAPO | 53.37 | 51.10 | 34.45 | 16.64 | 57.58 | 74.24 | 31.02 | 37.36 | 9.38 | 38.00 | 33.59 |
|  | MRT | 53.16 | 51.19 | 34.76 | 16.43 | 59.15 | 73.70 | 30.08 | 37.15 | 10.52 | 37.86 | 33.05 |
|  | VinePPO | 53.29 | 51.48 | 38.30 | 13.18 | 60.36 | 73.85 | 31.27 | 36.06 | 10.31 | 37.87 | 31.66 |
|  | SCoRe | 53.86 | 51.96 | 35.60 | 16.36 | 60.73 | 74.62 | 31.46 | 37.30 | 9.06 | 38.11 | 35.13 |
|  | **MPO** | 54.33 | 52.86 | 50.51 | 2.36 | 73.45 | 75.53 | 30.54 | 38.22 | 9.06 | 38.34 | 32.80 |

The Qwen3-4B MPO row uses the archived Wrong score of **38.86%**. Re-evaluation yielded **38.66%**. See the [audit notes](MPO/docs/AUDIT.md) for details.

### Reproduce the table offline

With the [code dependencies](MPO/README.md) installed, run the following from the repository root.

```bash
cd MPO
python replay_table.py
```

This recomputes the table from archived question-level counts. For fresh evaluations, see the [benchmark instructions](OOD-History-Triplet/README.md) and [data card](OOD-History-Triplet/DATA_CARD.md).
