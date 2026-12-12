---
description: Run the developer/reviewer loop until 90% evidence-based code validation, using recent saved code. Pass a reviewer model, e.g. /review big-pickle.
---

Load the `review-loop` skill using the skill tool and EXECUTE it now (not just explain it).

`$ARGUMENTS` may contain a reviewer model and/or file targets. Interpret it like this:

- A bare model name or `provider/model` (optionally with `#variant`), such as `big-pickle`, is the **reviewer model** for this run.
- Paths are `--target` files.
- If no reviewer model is present, ask the user which model to use before starting. Never reuse a previous choice silently.

Run from the project root:

`python .opencode/skills/review-loop/scripts/review_loop.py --root . --reviewer-model <model> [--target <path> ...]`

The developer is fixed to the configured developer model. The reviewer must be a different model. Present the real iteration summaries and the next repair prompt. Do not imply that review or tests ran unless commands really executed, and do not silently substitute models. If the OpenCode CLI is unavailable, report the real error and the exact terminal command to run instead.
