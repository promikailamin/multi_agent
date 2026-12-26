# Distributed Multi-Agent Coding System

A distributed, CPU-only, multi-model coding agent powered by **GitHub Actions**, **Ollama**, **Cloudflare Quick Tunnels**, and a local **Python CLI** orchestrator.

Six independent model workers run on separate GitHub-hosted Ubuntu runners. Each runner exposes an unauthenticated FastAPI worker service over a temporary Cloudflare Quick Tunnel (`*.trycloudflare.com`). The local CLI inspects your repository, asks the Chief Architect for a structured plan, coordinates parallel implementation with strict file ownership, validates patches, runs allowlisted local checks, and records a full audit trail under `.agent/`.

## Six-Model Team

All workers run **Qwen2.5-Coder Instruct** models with **Q4_K_M** quantization: 7B for the architect and developer, 3B for the remaining four workers.

| Worker ID | Role | Default Model | Responsibility |
| --- | --- | --- | --- |
| `architect` | Chief Architect | `qwen2.5-coder:7b-instruct-q4_K_M` | Planning, dependencies, file ownership, final synthesis |
| `developer` | Senior Developer | `qwen2.5-coder:7b-instruct-q4_K_M` | Primary and complex feature implementation |
| `debugger` | Debugging Engineer | `qwen2.5-coder:3b-instruct-q4_K_M` | Root-cause analysis and targeted fixes from logs |
| `worker` | Independent Developer | `qwen2.5-coder:3b-instruct-q4_K_M` | Isolated modules, utilities, smaller tasks |
| `reviewer` | Code Auditor | `qwen2.5-coder:3b-instruct-q4_K_M` | Diff review for correctness, security, and regressions |
| `tester` | Testing Engineer | `qwen2.5-coder:3b-instruct-q4_K_M` | Test design, edge cases, regression coverage |

## Quick Start

### 1. Clone and install locally

```bash
git clone https://github.com/promikailamin/multi_agent.git
cd multi_agent
python -m pip install -e ".[dev]"
```

To also run or test the FastAPI worker service locally:

```bash
python -m pip install -e ".[server,dev]"
```

### 2. Configure GitHub repository secrets

Set this secret under **Settings → Secrets and variables → Actions**:

- `PAT_TOKEN` — GitHub token used by `models.yml` to create, update, and reset the `models list` release and to register worker URLs.

With the GitHub CLI:

```bash
gh secret set PAT_TOKEN --repo promikailamin/multi_agent
```

### 3. Start the worker pool (GitHub Actions)

Trigger `.github/workflows/models.yml` via **Actions → Distributed Model Workers → Run workflow** with your desired `worker_minutes` (up to `350`). The matrix starts six CPU-only runners, installs Ollama, pulls the configured Q4_K_M Qwen2.5-Coder model on each runner, and registers each ready worker tunnel as `model_1`..`model_6` in the `models list` GitHub Release. The release is reset to `{}` automatically by the cleanup job.

Each worker monitors its `cloudflared` process while waiting for a Quick Tunnel URL, retries public `/health` checks until the worker and model are ready, and starts up to three fresh tunnels if a tunnel fails. The worker URL is registered only after the public health check succeeds.

CPU-only 7B generations can take several minutes, so the worker API queues inference as background jobs (`POST /v1/jobs`, then polling via `GET /v1/jobs/{job_id}`). The client polls until completion, avoiding Cloudflare's 100-second proxy timeout while waiting up to 15 minutes per request.

### 4. Configure the client CLI

Auto-discover the six worker URLs from the `models list` release:

```bash
agent discover --repo promikailamin/multi_agent --wait --save
```

Worker endpoints are unauthenticated: no token or secret is required by the
client. URLs can also be kept in a project-local `.env` file (loaded automatically
without overriding existing environment variables).

If writing URLs manually instead:

```bash
agent config set architect_url https://worker-1.trycloudflare.com
agent config set developer_url https://worker-2.trycloudflare.com
agent config set debugger_url https://worker-3.trycloudflare.com
agent config set worker_url https://worker-4.trycloudflare.com
agent config set reviewer_url https://worker-5.trycloudflare.com
agent config set tester_url https://worker-6.trycloudflare.com
```

### 5. Inspect and run

For the interactive multi-agent shell (see [Interactive CLI](#interactive-cli)):

```bash
cd path/to/your/project
agent chat --repo promikailamin/multi_agent
```

For the one-shot plan, patch and approve pipeline:

```bash
agent workers
agent inspect
agent tree
agent run "Add a caching layer to this project"
agent diff
agent approve
agent rollback
agent logs
```

## Interactive CLI

`agent` (or `agent chat`) is a shell in which the six models work on your request together: the lead plans, the others vote on the plan, independent tasks run in parallel, the team shares notes and asks larger models for help, then tests run and the diff is reviewed.

```bash
agent chat --repo owner/repo     # read worker URLs from that repo's "models list" release (remembered)
agent                            # later runs
agent chat -c                    # continue the last session
agent exec "add a --json flag"   # one request, then exit (exit code 1 on failure)
agent exec --plan "..."          # read-only: propose, change nothing
agent models                     # status and tier of every model
agent sessions                   # saved sessions
```

For a private repository, export `PAT_TOKEN` or `GITHUB_TOKEN` so the release can be read. After updating `server/`, push and re-run the workers workflow. Workers running older code still work, with a smaller context window and no streaming progress.

Any Ollama server can join the team, with or without the GitHub workers:

```text
/models add local http://127.0.0.1:11434 qwen2.5-coder:7b
```

### Inside the shell

| Area | Commands |
| --- | --- |
| Ask | plain text, `@path/to/file`, `@developer <request>`, `!command` |
| Sessions | `/new` `/sessions` `/resume` `/rename` `/delete` `/history` `/compact` `/export` |
| Models | `/models` `/models add` `/models remove` `/discover` `/stats` |
| Team | `/ask <model> <question>` `/council <question>` `/team auto\|on\|off` `/tasks` `/bus` |
| Project | `/files` `/tree` `/read` `/diff` `/undo` `/redo` `/verify` `/init` |
| Control | `/plan` `/build` `/permissions ask\|auto\|yolo` `/help` `/exit` |

`Ctrl-C` stops the current request. `/init` writes an `AGENTS.md`, which is then given to agents as project rules.

### Permissions and safety

| Mode | File edits | Deletes and risky commands | Other commands |
| --- | --- | --- | --- |
| `ask` | confirm | confirm | confirm |
| `auto` (default) | run | confirm | run |
| `yolo` (`--yolo`) | run | run | run |

- "Risky" is a list of patterns (`rm -rf`, `git push`, `sudo`, paths outside the project and so on). It is not a sandbox: commands chosen by a model run as your user. Use `ask` mode or a container for code you do not trust.
- `require_approval_for_delete`, `require_approval_for_shell` and `enforce_allowlist` in `config/safety.yml` are honoured (`yolo` skips the approvals, not the allowlist).
- File tools refuse protected paths and paths outside the project. `PAT_TOKEN`, `GH_TOKEN` and `GITHUB_TOKEN` are removed from the environment of commands. Other variables, including any loaded from your project's `.env`, are still visible to commands.
- `/undo` reverts changes made by the file tools. It does not revert what a shell command did.
- Sessions are stored in `.agent/chats/`, which is git-ignored.

### Slow models

CPU runners can be slow, so the team waits for them: dependent tasks, votes and help requests all pause until the reply arrives. A model is not cut off while it is still writing, and you get a "Still waiting for ..." line every two minutes. It is only given up on, and the work passed to another model (at most one more if it also stays silent), when:

- it produces nothing new for `stall_timeout` seconds (30 minutes by default), or
- its worker cannot be reached for `lost_contact_timeout` seconds (2 minutes).

Set `stall_timeout: 0` to wait without limit on the client; workers still end a reply that is silent for `OLLAMA_STREAM_TIMEOUT` seconds (1800, set in `models.yml`). `Ctrl-C` stops waiting at any time.

### Settings

Defaults are in the `engine:` section of `config/safety.yml`; override any of them under `engine:` in `~/.config/distributed-agent/config.yml`.

| Key | Meaning |
| --- | --- |
| `team_mode` | `auto` plans only for larger requests; `on` / `off` |
| `max_agents`, `max_steps` | parallel agents; turns per agent |
| `context_length`, `max_output` | tokens per request (keep in step with `OLLAMA_CONTEXT_LENGTH` on the workers) |
| `plan_vote`, `review_vote`, `verify` | turn off to save time on slow CPU runners |
| `verify_command` | test command; detected automatically when empty |
| `max_fix_rounds`, `max_help_requests` | limits on repair loops and help requests |
| `stall_timeout`, `lost_contact_timeout`, `slow_notice` | how long to wait for a slow or unreachable model |

> **GitHub Actions terms:** GitHub's [terms for hosted runners](https://docs.github.com/en/site-policy/github-terms/github-terms-for-additional-products-and-features) prohibit activity unrelated to producing, testing, deploying or publishing the repository's own software. Using runners as a model server for other projects can put the account at risk. `/models add` lets you use your own Ollama servers instead.

## Apply Modes

- **Review mode (default, `apply_mode: review`)** — `agent run` validates ownership and stages patches under `.agent/sessions/<session>/patches/`. Verification commands are saved but **not executed** until you apply changes with `agent approve`. Apply is atomic; verification commands run only after patches are written, and any failure restores the saved snapshot. `agent approve` exits non-zero on errors or rollback.
- **Auto mode (`agent config set orchestrator.apply_mode auto`)** — after review, changes are applied and verification commands run automatically. Auto-apply is skipped when a task failed or the reviewer flags `needs_human_approval`. Failed verification rolls back the changeset and reports `failed`.

Staged deletion requires explicit approval unless `require_approval_for_delete` is disabled; overwriting an existing file follows `require_approval_for_overwrite`. `agent reject` removes only pending staged files and preserves already-applied ones for `agent rollback`.

## CLI Commands

- `agent` / `agent chat` — Interactive multi-agent shell.
- `agent exec "<prompt>"` — One request with the agent team, then exit.
- `agent models` / `agent sessions` — Model status; saved chat sessions.
- `agent start` — Initialize `.agent/` session tracking in the current project.
- `agent status` — Show current session state, tasks, and pending approvals.
- `agent workers` — Check health and model identity of all six workers.
- `agent run "<prompt>"` — Execute the full multi-agent plan, implement, review, and test workflow.
- `agent inspect` — Detect project type, git status, and file index summary.
- `agent tree` — Print the filtered project directory tree.
- `agent diff` — Show staged patches awaiting approval.
- `agent approve` — Apply pending staged patches and run their verification commands.
- `agent reject` — Discard pending patches.
- `agent rollback` — Revert the last applied changeset and restore its staged files to pending.
- `agent logs` — List recent session audit logs.
- `agent discover` — Auto-discover worker URLs from the `models list` release (optional `--wait`, `--save`).
- `agent config show|set` — Show or update configuration (`~/.config/distributed-agent/config.yml`).

## Security Notes

- Ollama binds to loopback (`127.0.0.1:11434`) only — never expose it directly.
- Worker API endpoints are public through the temporary Cloudflare Quick Tunnel and require no bearer token.
- Workers never modify your project directly; all file writes and patches are validated locally against path traversal, symlink escapes, protected paths, and task file ownership/forbidden-file policies.
- In `agent run`, shell commands execute without confirmation prompts or allowlist restrictions by default (`require_approval_for_shell: false`, `enforce_allowlist: false` in `config/safety.yml`). You can enable either setting at any time. The interactive CLI's rules are under [Permissions and safety](#permissions-and-safety).
- Audit logs redact secret-like values; `agent config set` refuses secret-looking keys.

## Testing and CI

The `Tests` workflow (`.github/workflows/tests.yml`) runs on pushes, pull requests, and manual dispatch:

- Ruff lint and `compileall` checks.
- Unit tests on Python `3.11`–`3.14` with branch/line coverage enforcement (minimum 90%).

All tests are offline: worker HTTP calls, Ollama, GitHub API, and filesystem operations are mocked, and **no models are downloaded or run during tests**. The `models.yml` worker workflow is manual-only and remains separate.

Run the same checks locally:

```bash
python -m pip install -e ".[server,dev]"
ruff check .
python -m compileall -q client server tests
python -m pytest --cov=client --cov=server --cov-report=term-missing --cov-fail-under=90
```
