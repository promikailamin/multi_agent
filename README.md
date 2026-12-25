# Distributed Multi-Agent Coding System

A distributed, CPU-only, multi-model coding agent powered by **GitHub Actions**, **Ollama**, **Cloudflare Quick Tunnels**, and a local **Python CLI** orchestrator.

Six independent model workers run on separate GitHub-hosted Ubuntu runners. Each runner exposes an authenticated FastAPI worker service over a temporary Cloudflare Quick Tunnel (`*.trycloudflare.com`). The local CLI inspects your repository, asks the Chief Architect for a structured plan, coordinates parallel implementation with strict file ownership, validates patches, runs allowlisted local checks, and records a full audit trail under `.agent/`.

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

Set these secrets under **Settings → Secrets and variables → Actions**:

- `PAT_TOKEN` — GitHub token used by `models.yml` to create, update, and reset the `models list` release and to register worker URLs.
- `WORKER_TOKEN` — shared random bearer token used by the worker API. The local client must use the same value (as `AGENT_SHARED_TOKEN` or per-role tokens).

With the GitHub CLI:

```bash
gh secret set PAT_TOKEN --repo promikailamin/multi_agent
openssl rand -hex 32 | gh secret set WORKER_TOKEN --repo promikailamin/multi_agent
```

### 3. Start the worker pool (GitHub Actions)

Trigger `.github/workflows/models.yml` via **Actions → Distributed Model Workers → Run workflow** with your desired `worker_minutes` (up to `350`). The matrix starts six CPU-only runners, installs Ollama, pulls the configured Q4_K_M Qwen2.5-Coder model on each runner, and registers each ready worker tunnel as `model_1`..`model_6` in the `models list` GitHub Release. The release is reset to `{}` automatically by the cleanup job.

Each worker monitors its `cloudflared` process while waiting for a Quick Tunnel URL, retries public `/health` checks until the worker and model are ready, and starts up to three fresh tunnels if a tunnel fails. The worker URL is registered only after the public health check succeeds.

CPU-only 7B generations can take several minutes, so the worker API queues inference as background jobs (`POST /v1/jobs`, then authenticated polling via `GET /v1/jobs/{job_id}`). The client polls until completion, avoiding Cloudflare's 100-second proxy timeout while waiting up to 15 minutes per request.

### 4. Configure the client CLI

Auto-discover the six worker URLs from the `models list` release:

```bash
agent discover --repo promikailamin/multi_agent --wait --save
```

Then provide the shared token (or six role-specific tokens) via environment variables or a project-local `.env` file (loaded automatically without overriding existing environment variables):

```bash
export AGENT_SHARED_TOKEN="<same value as WORKER_TOKEN>"
# Or set ARCHITECT_TOKEN, DEVELOPER_TOKEN, DEBUGGER_TOKEN, WORKER_TOKEN,
# REVIEWER_TOKEN, and TESTER_TOKEN individually.
```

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

## Apply Modes

- **Review mode (default, `apply_mode: review`)** — `agent run` validates ownership and stages patches under `.agent/sessions/<session>/patches/`. Verification commands are saved but **not executed** until you apply changes with `agent approve`. Apply is atomic; verification commands run only after patches are written, and any failure restores the saved snapshot. `agent approve` exits non-zero on errors or rollback.
- **Auto mode (`agent config set orchestrator.apply_mode auto`)** — after review, changes are applied and verification commands run automatically. Auto-apply is skipped when a task failed or the reviewer flags `needs_human_approval`. Failed verification rolls back the changeset and reports `failed`.

Staged deletion requires explicit approval unless `require_approval_for_delete` is disabled; overwriting an existing file follows `require_approval_for_overwrite`. `agent reject` removes only pending staged files and preserves already-applied ones for `agent rollback`.

## CLI Commands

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
- `agent config show|set` — Show or update non-secret configuration (`~/.config/distributed-agent/config.yml`).

## Security Notes

- Ollama binds to loopback (`127.0.0.1:11434`) only — never expose it directly.
- Every worker API request requires `Authorization: Bearer <token>` and validates worker/task identity.
- Workers never modify your project directly; all file writes and patches are validated locally against path traversal, symlink escapes, protected paths, and task file ownership/forbidden-file policies.
- Shell commands execute without confirmation prompts or allowlist restrictions by default (`require_approval_for_shell: false`, `enforce_allowlist: false` in `config/safety.yml`). You can enable either setting at any time.
- Secrets are never written by `agent config set`; audit logs redact tokens and secret-like values.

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
