# Validation and reproduction scope

## Checks you can repeat

Run `python verify.py` in the extracted package and `python -m unittest discover -s tests -v` in the Python environment described in the README.

- The budget tests exercise the 87-, 88-, 101- and 2,068-collection schedules. They check actual allocation and optimizer counts under an explicitly sufficient FIFO.
- The objective tests check the stop-gradient teacher, analytic forward-KL gradient, 20% cap, zero-RL skip, asymmetric clipping, overlong penalty, SCoRe stages, MRT returns, VinePPO token credit, and balanced clean slots.
- Random small Qwen3, Qwen2 and Phi3 model instances are created locally. Controlled rollouts exercise both successes and failures. Each tested method must update real trainable parameters. The screening methods must also produce a nonzero auxiliary gradient. These are synthetic tests.
- The score tests check the last boxed answer, the three controlled prompts, copy filtering, pass rates, the update contrast and public scoring. They deliberately supply duplicate keys, missing predictions, a mixed adapter grid, an unexpected seed and a reversed question order.
- The CPU example in the README runs actual generation and adapter loading. To exercise resume, repeat the training command with `--max-collections 2 --resume demo/run/step-00001 --out demo/resumed`, replacing the original stop and output flags. For a two-process CPU check, replace `python train.py` with `torchrun --standalone --nproc_per_node=2 train.py` and select a fresh output directory.

## Checks made during packaging

| Check | Evidence |
|---|---|
| Input preparation | Rebuilt the 16,542-question training file and 1,699-question public file with identical SHA-256 hashes |
| Template parity | Compared 14,922 model-specific rendered inputs against the original evaluation scripts, across three backbones for triplets and public sets, and two for updates |
| Historical evaluation | Regraded a complete Phi GRPO evaluation, covering 39,600 triplet and 27,184 public responses. All 15 triplet arrays and public ID, average and pass arrays matched |
| Training and resume | Local random tiny model, CPU training, saving, loading for inference, scoring and a two-process CPU run. Continuous two-collection training and one-plus-one resumption produced identical adapter and stream files |
| Statistical replay | Recalculated 231 displayed numeric cells and kept the 4B recovery block separate |

The packaging checks used Python 3.11, PyTorch 2.10.0, Transformers 4.57.6, PEFT 0.18.1, NumPy 1.26.4 and SymPy 1.14.0. The archived production setup used different training and inference environments for some runs. The optional vLLM integration targets version 0.17.0. Full-size multi-GPU training and fresh generations for all paper checkpoints were outside these packaging tests. CPU checks establish neither GPU performance nor exact stochastic equivalence.

## Operating assumptions

Use local trusted model files. The training code accepts safetensors for the base model and a PEFT adapter when resuming. Keep optimizer checkpoints and rollout text in a private working directory. The symbolic math grader is intended for trusted offline inputs. Process untrusted submissions in an isolated environment without credentials or access to sensitive files.

The reference aggregates are scoped to the supplied paper draft. Review [AUDIT.md](AUDIT.md) for the 4B identity discrepancy and the Phi clean-pair exception before interpreting the results.
