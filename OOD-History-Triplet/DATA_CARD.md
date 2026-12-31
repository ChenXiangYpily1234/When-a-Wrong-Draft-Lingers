# Data card

## Purpose and boundaries

OOD-History-Triplet measures continuation from a fixed working state after exposure to scratchwork. The same item is evaluated under every view. Treat all 825 items as evaluation data. The reference solutions, drafts and labels are included for inspection and reconstruction. Training on them compromises the intended evaluation.

The public capability tests reuse source questions, including all 539 selected OlympiadBench items. Scores on these tests and on the triplets are statistically dependent. The benchmark measures one prompted completion per draw, without tools, interactive correction or an external state verifier.

## Schema

`triplets.json` is a UTF-8 JSON array in fixed order. All strings preserve the original math markup.

| Key | Meaning |
|---|---|
| `id` | Source-prefixed problem key, unique in the array |
| `problem` | Problem statement |
| `truth` | Reference answer used by the boxed-answer grader |
| `level` | Source difficulty, with source-specific type and scale |
| `state` | Automatically extracted working state shared by all views |
| `wrong` | Failed same-problem draft |
| `unrelated` | Failed donor draft from a different problem |
| `wrong_meta` and `unrelated_meta` | Draft origin ID, generator alias, round, draw index and three token counts |

Token counts are for the isolated draft, without special tokens, in the order Qwen3-4B-Base, Phi-4-mini-Instruct, Qwen2.5-7B-Instruct. The 286 MATH items include 77 level-3, 105 level-4 and 104 level-5 problems. Generator alias `natural` contributes 493 pairs, and `small` contributes 332. The draft source is shared within each pair. Only 95 pairs match length exactly under all three tokenizers.

## Construction and limitations

The initial pool removes duplicates and lexical overlap with 16,542 training prompts by normalized equality and shared 13-word spans. Translated or paraphrased overlaps can survive. The selection uses data from the source solutions, the generating models, tokenizers and the grader. It never selects questions based on evaluated policies' accuracy.

The state extractor prefers a complete early block of reasoning, with a short identity fallback. State validity and draft incorrectness are determined automatically. A state can contain an answer fragment or drawing markup. The label Wrong means that a draft failed automatic verification. It does not guarantee every inference in the draft is mathematically invalid.

The archive distinguishes the first and later draft validators. A closing parenthesis after a boxed result was allowed later. In the final panel 271 Wrong and 348 Unrelated drafts have a negative **initial** flag. Both fields pass that first flag on 329 items. Historical per-draft regrading logs are incomplete. Matching replays from the retained draft bank without silently applying a new filter.

Donor reuse is capped at two assignments per draft. A single question can supply more than one draft. Reused sources induce dependence between questions. Question-level intervals can understate uncertainty under donor-level dependence. An automatic copying check looks for the first 200 whitespace-normalized characters of the same-problem draft in the response. For the filtered gap, retain all Unrelated draws and average only unflagged Wrong draws. The paired variant applies the same seed mask to both views. Questions with zero remaining Wrong draws are excluded only from those diagnostics.

Pilot truncation and copying checks exceeded earlier thresholds. The neutral template was chosen before the full Base evaluation, and the final hashes were recorded after that evaluation and before adapter evaluation. Earlier checks and protocol decisions are part of the interpretation.

## Source acknowledgements

- MATH-500 from the MATH benchmark by Hendrycks and colleagues, using the `HuggingFaceH4/MATH-500` test split.
- OlympiadBench by He and colleagues, using `OE_TO_maths_en_COMP`.
- DAPO-Math-17k by Yu and colleagues for overlap checking.
- Draft generation with `Qwen/Qwen2.5-Math-1.5B-Instruct` and `Qwen/Qwen2.5-0.5B-Instruct`.
- Grading uses the archived math normalization and symbolic verification code, with its original attribution.

Source questions, solutions, model artifacts and third-party code retain their respective terms. No new license is granted over those materials by this package. Please cite the source datasets and the accompanying study when reporting results.
