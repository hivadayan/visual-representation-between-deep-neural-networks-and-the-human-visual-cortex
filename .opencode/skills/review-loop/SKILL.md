---
name: Review Loop
description: Review the latest saved code with an automated developer/reviewer loop. The reviewer model is chosen per invocation (e.g. `review-big-pickle`); if none is given, ask the user which model to use. Produces an evidence-based 90% code-validation gate and a report after every iteration.
---

# Review Loop

Use this skill when the user asks for `Review`, `review-<model>`, `Review <model>`, or the `/Review` command. It runs against the **most recently saved code**: Git uncommitted/staged/untracked changes first, then the latest commit, then filesystem modification times. Explicit targets override that.

## 1. Choose the reviewer model — every run

The developer is fixed to the model in `.opencode/review-loop.json` (default `opencode/deepseek-v4.1-flash-free`). The reviewer is an independent model that must differ from the developer and is chosen **per invocation**. No reviewer model is hard-coded.

Accept a model from any of these forms:

- `review-big-pickle` (ordinary chat message)
- `Review big-pickle`
- `/review big-pickle`
- `Review` with no model

A bare name such as `big-pickle` means `opencode/big-pickle`. A value containing `/` is used as written (`provider/model`), and `#variant` is allowed.

If the user did **not** name a model, do not guess and do not reuse the previous choice. Ask with the question tool, offering the available chat models from the `opencode` provider (use the models tool, or run `opencode models`). Keep the question short: "Which reviewer model for this Review run?".

## 2. Execute the runner

From the project root run exactly one orchestrator process:

```text
python .opencode/skills/review-loop/scripts/review_loop.py --root . --reviewer-model <model>
```

Use `python3` on systems where that is the correct launcher. Add `--target path/to/file` for each file the user names, `--max-iterations N` for a short smoke run, and `--resume` to continue the last halted run with the same models. Never substitute a different model silently; if the CLI or the model is unavailable, report the real error and the log path.

The runner invokes the OpenCode CLI itself (from `PATH`, `OPENCODE_BIN`, or the bundled desktop build). It calls the `review-developer` agent with the developer model and the `review-validator` agent with the chosen reviewer model in separate sessions, then executes the real validation commands from `.opencode/review-loop.json`.

## 3. Report each iteration

After every iteration show: the computed score, changed files, reviewer-verified fixes, remaining problems, next priorities, and the exact repair prompt that will go to the developer. Summaries persist in `.review-loop/run_*/SUMMARY.md` and `iteration_*/report.md`.

## 4. Stop rules

Stop at **90% or higher** only when every mandatory evidence gate passes and the reviewer reports no critical/high findings. Also stop and say so plainly on unavailability, stalled progress, timeouts, or the safety cap; never claim success in those cases.

## Thesis-specific correctness

For this NSD / special100 / subj01 / V1 / ResNet50 / RSA project, insist on tests for identical image ordering between brain and DNN matrices, three-trial repetition averaging, symmetric zero-diagonal RDMs, data leakage prevention, and deterministic calculations. Keep real-data validity separate from mocked/synthetic test results. The target is code validation, not a claim of 90% brain-model accuracy, RSA correlation, or biological validity. Never fabricate missing NSD data or test outcomes.

## Safety

No force pushes, destructive Git resets, deletion of input data, or unapproved remote downloads. Test execution must be allowed in the repository; third-party code can run, so use a trusted checkout. Treat `.opencode/review-loop.json` commands as local commands the user opted into. Do not merely describe the loop: invoke it.
