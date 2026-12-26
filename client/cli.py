"""Click-based CLI entrypoint for the distributed multi-agent coding system."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

from client.config import DEFAULT_CONFIG_PATH, load_config, save_config_value
from client.orchestrator import Orchestrator
from client.worker_client import WorkerClient


def _make_orchestrator(project_root: str = ".") -> Orchestrator:
    cfg = load_config(project_root=Path(project_root))
    return Orchestrator(cfg)


@click.group(invoke_without_command=True)
@click.pass_context
def main(ctx: click.Context) -> None:
    """Distributed multi-agent coding CLI (GitHub Actions + Ollama + Quick Tunnels).

    Run without a command to open the interactive shell.
    """
    if ctx.invoked_subcommand is None:
        ctx.invoke(chat)


def _make_shell(**kwargs):
    from client.repl import Shell

    try:
        return Shell(**kwargs)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


@main.command()
@click.option("--root", default=".", show_default=True, help="Local project root directory.")
@click.option("--repo", default="", help="owner/repo whose 'models list' release has the worker URLs (remembered).")
@click.option("--session", "session_id", default="", help="Resume a session by id or list number.")
@click.option("-c", "--continue", "continue_last", is_flag=True, help="Resume the most recent session.")
@click.option("--yolo", is_flag=True, help="Never ask before changing files or running commands.")
def chat(root: str, repo: str, session_id: str, continue_last: bool, yolo: bool) -> None:
    """Interactive multi-agent shell."""
    from client.repl import run_repl

    run_repl(_make_shell(root=root, repo=repo, resume=session_id, continue_last=continue_last, yolo=yolo))


@main.command("exec")
@click.argument("prompt")
@click.option("--root", default=".", show_default=True, help="Local project root directory.")
@click.option("--repo", default="", help="owner/repo whose 'models list' release has the worker URLs (remembered).")
@click.option("--session", "session_id", default="", help="Continue a session by id or list number.")
@click.option("-c", "--continue", "continue_last", is_flag=True, help="Continue the most recent session.")
@click.option("--plan", "plan_only", is_flag=True, help="Read-only: propose a plan without changing anything.")
@click.option("--yolo", is_flag=True, help="Never ask before changing files or running commands.")
def exec_command(
    prompt: str, root: str, repo: str, session_id: str, continue_last: bool, plan_only: bool, yolo: bool
) -> None:
    """Run one request with the agent team, apply the changes, and exit."""
    shell = _make_shell(root=root, repo=repo, resume=session_id, continue_last=continue_last, yolo=yolo)
    shell.connect()
    shell.mode = "plan" if plan_only else "build"
    result = shell.submit(prompt)
    shell.close()
    if not result.ok:
        sys.exit(1)


@main.command()
@click.option("--root", default=".", show_default=True, help="Local project root directory.")
def models(root: str) -> None:
    """Show every model the shell can use, with status and tier."""
    shell = _make_shell(root=root)
    shell.connect()
    shell.models_table()


@main.command()
@click.option("--root", default=".", show_default=True, help="Local project root directory.")
def sessions(root: str) -> None:
    """List saved chat sessions."""
    _make_shell(root=root).cmd_sessions("")


@main.command()
@click.option("--root", default=".", show_default=True, help="Local project root directory.")
def start(root: str) -> None:
    """Initialize .agent/ session tracking for a local project."""
    orch = _make_orchestrator(root)
    orch.sessions_dir.mkdir(parents=True, exist_ok=True)
    click.echo(f"Initialized agent workspace at {orch.agent_dir}")


@main.command()
@click.option("--root", default=".", show_default=True, help="Local project root directory.")
def status(root: str) -> None:
    """Show the latest session status."""
    orch = _make_orchestrator(root)
    session_dir = orch.get_latest_session_dir()
    if session_dir is None:
        click.echo("No agent sessions found. Run `agent run \"...\"` to start one.")
        return
    click.echo(f"Latest session: {session_dir.name}")
    tasks_file = session_dir / "tasks.json"
    if tasks_file.exists():
        tasks = json.loads(tasks_file.read_text(encoding="utf-8"))
        for task in tasks:
            click.echo(f"  - {task['task_id']} [{task['state']}] ({task['assigned_worker']}): {task['title']}")
    else:
        click.echo("  No tasks recorded yet.")


@main.command()
def workers() -> None:
    """Check health and reported model for all six configured workers."""
    cfg = load_config()
    wc = WorkerClient()
    results = wc.check_all_health(cfg.workers)
    for item in results:
        model_info = item.reported_model or item.expected_model
        url_display = item.url or "(not configured)"
        click.echo(f"{item.worker_id:10s}  {item.status:12s}  {model_info:20s}  {url_display}  [{item.detail}]")



@main.command()
@click.option("--repo", envvar="GITHUB_REPOSITORY", required=True, help="GitHub repository (owner/repo).")
@click.option("--tag", default="models-list", show_default=True, help="Release tag for the 'models list' release.")
@click.option("--token-env", default="PAT_TOKEN", show_default=True, help="Environment variable holding GitHub token (optional for public repos).")
@click.option("--wait", is_flag=True, help="Poll until all 6 models (model_1..model_6) are listed.")
@click.option("--timeout", default=900, show_default=True, type=int, help="Max wait time in seconds when --wait is set.")
@click.option("--interval", default=10, show_default=True, type=int, help="Poll interval in seconds when --wait is set.")
@click.option("--save", is_flag=True, help="Save discovered worker URLs into client config.yml.")
@click.option("--skip-health-check", is_flag=True, help="Only check release JSON without probing worker /health endpoints.")
def discover(
    repo: str,
    tag: str,
    token_env: str,
    wait: bool,
    timeout: int,
    interval: int,
    save: bool,
    skip_health_check: bool,
) -> None:
    """Scan the GitHub 'models list' release and check if all 6 models are ready."""
    import os

    from client.release_discovery import scan_release_models, wait_for_all_models

    token = os.environ.get(token_env, "").strip() or None
    if wait:
        result = wait_for_all_models(
            repo=repo,
            tag=tag,
            token=token,
            timeout_seconds=float(timeout),
            poll_interval=float(interval),
        )
    else:
        result = scan_release_models(repo=repo, tag=tag, token=token)

    click.echo(f"Release {result.repo}@{result.tag}: {result.ready_count}/{result.total_expected} models listed")
    for slot, url in sorted(result.models.items()):
        click.echo(f"  {slot}: {url}")
    if result.missing_slots:
        click.echo(f"Missing: {', '.join(result.missing_slots)}")

    if save:
        for worker_id, url in result.worker_url_map().items():
            save_config_value(f"{worker_id}_url", url)
        click.echo(f"Saved {len(result.worker_url_map())} worker URL(s) to config.")

    unhealthy = []
    if result.all_ready and not skip_health_check:
        from client.config import WorkerEndpointConfig
        wc = WorkerClient()
        for worker_id, url in result.worker_url_map().items():
            h = wc.check_health(WorkerEndpointConfig(worker_id=worker_id, url=url, model=""))
            if h.status != "ready":
                unhealthy.append(f"{worker_id}:{h.status}")
        result.unhealthy_slots = unhealthy

    if result.all_ready and not unhealthy:
        click.echo("Status: READY (all 6 models are registered and healthy).")
    elif result.all_ready and unhealthy:
        click.echo(f"Status: DEGRADED (unhealthy: {', '.join(unhealthy)})")
        sys.exit(1)
    else:
        click.echo("Status: NOT READY")
        sys.exit(1)


@main.command()
@click.argument("prompt")
@click.option("--root", default=".", show_default=True, help="Local project root directory.")
def run(prompt: str, root: str) -> None:
    """Run the distributed multi-agent workflow for PROMPT."""
    orch = _make_orchestrator(root)
    result = orch.run(prompt)
    click.echo(json.dumps(result, indent=2))
    if result.get("status") != "completed":
        sys.exit(1)


@main.command()
@click.option("--root", default=".", show_default=True, help="Local project root directory.")
def inspect(root: str) -> None:
    """Inspect project type, git status, and indexed file count."""
    orch = _make_orchestrator(root)
    snapshot = orch.inspector.inspect()
    click.echo(f"Root:         {snapshot.root}")
    click.echo(f"Project type: {snapshot.project_type}")
    click.echo(f"Manifests:    {', '.join(snapshot.manifests) or 'none'}")
    click.echo(f"Git commit:   {snapshot.git_commit or 'none'}")
    click.echo(f"Files:        {len(snapshot.files)}")


@main.command()
@click.option("--root", default=".", show_default=True, help="Local project root directory.")
@click.option("--max-lines", default=200, show_default=True, help="Maximum tree lines to display.")
def tree(root: str, max_lines: int) -> None:
    """Display the ignore-filtered project directory tree."""
    orch = _make_orchestrator(root)
    files = orch.inspector.list_files()
    click.echo(orch.inspector.build_tree(files, max_lines=max_lines))


@main.command()
@click.option("--root", default=".", show_default=True, help="Local project root directory.")
def diff(root: str) -> None:
    """Show staged patches awaiting approval."""
    orch = _make_orchestrator(root)
    session_dir = orch.get_latest_session_dir()
    if session_dir is None:
        click.echo("No sessions found.")
        return
    patches_dir = session_dir / "patches"
    patch_files = sorted(patches_dir.glob("*.json")) if patches_dir.exists() else []
    pending_files = []
    for pfile in patch_files:
        try:
            data = json.loads(pfile.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pending_files.append(pfile)
            continue
        if data.get("applied") is not True:
            pending_files.append(pfile)
    if not pending_files:
        click.echo("No pending staged patches.")
        return
    for pfile in pending_files:
        click.echo(f"=== {pfile.name} ===")
        click.echo(pfile.read_text(encoding="utf-8"))


@main.command()
@click.option("--root", default=".", show_default=True, help="Local project root directory.")
@click.option("--allow-delete", is_flag=True, help="Explicitly approve file deletions.")
def approve(root: str, allow_delete: bool) -> None:
    """Apply staged changes from the latest session."""
    orch = _make_orchestrator(root)
    session_dir = orch.get_latest_session_dir()
    if session_dir is None:
        click.echo("No sessions found.")
        return
    outcome = orch.apply_staged_changes(session_dir, approve_deletes=allow_delete)
    click.echo(json.dumps(outcome, indent=2))
    if outcome.get("errors") or outcome.get("rolled_back"):
        sys.exit(1)


@main.command()
@click.option("--root", default=".", show_default=True, help="Local project root directory.")
def reject(root: str) -> None:
    """Discard staged patches from the latest session."""
    orch = _make_orchestrator(root)
    session_dir = orch.get_latest_session_dir()
    if session_dir is None:
        click.echo("No sessions found.")
        return
    patches_dir = session_dir / "patches"
    removed = 0
    kept_applied = 0
    if patches_dir.exists():
        for pfile in sorted(patches_dir.glob("*.json")):
            try:
                applied = json.loads(pfile.read_text(encoding="utf-8")).get("applied") is True
            except (OSError, json.JSONDecodeError):
                applied = False
            if applied:
                kept_applied += 1
                continue
            pfile.unlink()
            removed += 1
    suffix = (
        f" Kept {kept_applied} already-applied patch file(s); use `agent rollback` to undo them."
        if kept_applied
        else ""
    )
    click.echo(f"Rejected and removed {removed} staged patch file(s).{suffix}")


@main.command()
@click.option("--root", default=".", show_default=True, help="Local project root directory.")
def rollback(root: str) -> None:
    """Revert the last applied agent changeset."""
    orch = _make_orchestrator(root)
    session_dir = orch.get_latest_session_dir()
    if session_dir is None:
        click.echo("No sessions found.")
        return
    if orch.rollback_session(session_dir):
        click.echo(f"Rolled back session {session_dir.name}.")
    else:
        click.echo("No rollback snapshot found for the latest session.")


@main.command()
@click.option("--root", default=".", show_default=True, help="Local project root directory.")
def logs(root: str) -> None:
    """List recorded session audit logs."""
    orch = _make_orchestrator(root)
    if not orch.sessions_dir.exists():
        click.echo("No session logs found.")
        return
    for sdir in sorted(orch.sessions_dir.iterdir(), reverse=True):
        if sdir.is_dir():
            report = sdir / "final_report.md"
            marker = " (report ready)" if report.exists() else ""
            click.echo(f"- {sdir.name}{marker}")


@main.group()
def config() -> None:
    """View or update non-secret client configuration."""


@config.command("show")
def config_show() -> None:
    """Display active client configuration."""
    cfg = load_config()
    click.echo(f"Config path: {DEFAULT_CONFIG_PATH}")
    click.echo(f"Project root: {cfg.project_root}")
    click.echo(f"Max parallel tasks: {cfg.max_parallel_tasks}")
    click.echo(f"Apply mode: {cfg.apply_mode}")
    for wid, wcfg in cfg.workers.items():
        click.echo(f"  {wid:10s}: url={wcfg.url or '(unset)'} model={wcfg.model}")


@config.command("set")
@click.argument("key")
@click.argument("value")
def config_set(key: str, value: str) -> None:
    """Save a configuration key (e.g. architect_url https://...)."""
    try:
        path = save_config_value(key, value)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Updated {key} in {path}")


if __name__ == "__main__":
    main()
