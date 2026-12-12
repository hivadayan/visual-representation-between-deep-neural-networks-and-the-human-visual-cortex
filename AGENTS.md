# Agent instructions

## GitHub: always ask first

Always ask for explicit permission before making any change to GitHub on my
behalf. This includes, without limitation:

- `git push` (any branch, including force-pushes), pushing tags
- creating, deleting, or merging branches or tags on the remote
- opening, editing, closing, or commenting on issues and pull requests
- changing repository settings, secrets, collaborators, or visibility
- creating or deleting releases, packages, or workflows
- anything that writes through the GitHub API, `gh`, or a token

Read-only actions (e.g. `git status`, `git log`, `git diff`, fetching remote
refs, reading a public page) do not need permission.

Before the action, state what you intend to change and wait for a clear "yes".
A prior approval for one push is not approval for later pushes. If unsure
whether an action is read-only, treat it as a write and ask.

Never store tokens or credentials in the repository, `.git/config`, or
command history files, and remind me to revoke any token that was pasted into
a chat.


<!-- REVIEW_LOOP_START -->
## Review keyword (OpenCode)

When the user's message is `Review` (case-insensitive), `review-<model>`, or `Review <model>`,
treat it as an explicit instruction to load the `review-loop` skill and EXECUTE the real
runner now, not just explain it. From the project root run:

    python .opencode/skills/review-loop/scripts/review_loop.py --root . --reviewer-model <model>

`<model>` is the reviewer model for this run: `review-big-pickle` and `Review big-pickle`
both mean `--reviewer-model big-pickle`. If no model is named, ask the user which available
model to use before running; do not reuse a previous choice. The developer is fixed to
`opencode/deepseek-v4.1-flash-free`.

Use recently saved code as the default target. After each iteration show the score,
verified fixes, remaining problems, and the next repair prompt for the developer.
The runner manages independent validation, reports, and stop gates. Do not pretend that a
model call or check completed when it did not. For deterministic manual activation,
`/review <model>` is also installed as a slash command.
<!-- REVIEW_LOOP_END -->
