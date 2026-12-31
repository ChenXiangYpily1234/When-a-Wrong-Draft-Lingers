# Supplemental update intervention

This independent panel contains 300 problems with a single verifiable integer target, four prompts per problem and eight draws per prompt. Its questions can overlap with the main panel. Do not pool the results.

The registration releases IDs, derivations, labels, template and hashes. Full prompts are regenerated locally from the included 917-question source pool and an external MATH-500 test export. The export can be JSONL, a list of original rows, or the complete dataset viewer JSON. Each original row needs `unique_id`, `problem`, `answer`, `solution` and `level`.

Run from the benchmark root.

```bash
python updates/rebuild.py
python updates/rebuild.py --math MATH-500.jsonl --output updates-local.json
```

The first command evaluates the mathematical certificates and checks the selected answer transitions. The second verifies all 1,200 prompt hashes and writes the reconstructed local panel. Add `--train ../MPO/data/train.jsonl` and install `rapidfuzz==3.14.7` to replay the full training-overlap check.

The candidate index fixes the 1,086-item order. The first 300 IDs are from the prior registration, then remaining MATH-500 items and the eligible OlympiadBench pool in public evaluation order. The filter retains 503 items. It checks numerical answer format, literal leaks, ambiguity, diagrams, lexical overlap, and near duplicates with RapidFuzz ratio at least 90. Manual certificates or rejection reasons cover the first 314 eligible slots. Ten failed during mathematical review. Slots 128, 168, 240 and 287 had original answer zero with no valid parameter edit. Scaling and squaring would preserve zero and shifting would reveal the new answer. The first 300 qualifying slots were used. There are 172 parameter edits, 43 shifts, 31 scalings and 54 squarings. Model performance plays no role in selection.

- `updates.csv` records the selected IDs, old and new answers, edit messages, proof notes and hashes.
- `candidate_filter.json` fixes order and screening decisions, and `update_exclusions.json` records the 14 reviewed exclusions.
- `certificates.py` evaluates the problem-specific arithmetic. `updates_frozen.json` records the original sealed artifacts and historical source hashes. The portable builder uses the released index instead of the original local job paths. The distributable file hashes are in the root `SHA256SUMS`.

Generate with `qwen3` or `qwen25`. Use the same backbone and decoding settings in any paired contrast.

```bash
python infer.py --panel updates --data updates-local.json --family qwen3 \
  --model "$BASE_MODEL" --adapter "$ADAPTER" --output responses.jsonl
python score.py --panel updates --data updates-local.json --workers 8 \
  --out update_scores responses.jsonl
```

The update message is identical in Active, Discarded and Unmarked. No update omits it. The primary statistic `S` is the Active new-answer rate minus the Discarded new-answer rate in percentage points. Unmarked has no prescribed correct interpretation. The score file distinguishes old, new, other, invalid and ambiguous answers, with truncation and grading errors as separate flags. All 9,600 keys are required by default. `compare.py` provides paired differences conditional on the two policies.
