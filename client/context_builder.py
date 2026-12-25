"""Token-budget-aware context builder for worker task requests."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from client.file_operations import FileOperations, PathSafetyError, normalize_rel_path
from client.schemas import ProjectSnapshot


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 characters per token)."""
    return max(1, len(text) // 4)


class ContextBuilder:
    def __init__(
        self,
        file_ops: FileOperations,
        max_context_tokens: int = 24_000,
    ) -> None:
        self.file_ops = file_ops
        self.max_context_tokens = max_context_tokens

    def build_context(
        self,
        snapshot: ProjectSnapshot,
        requested_files: Optional[List[str]] = None,
        extra_summary: str = "",
    ) -> Dict[str, Any]:
        """Assemble a compact context package respecting the token budget."""
        budget = self.max_context_tokens
        summary_parts = [
            f"Project type: {snapshot.project_type}",
            f"Total indexed files: {len(snapshot.files)}",
        ]
        if snapshot.git_commit:
            summary_parts.append(f"Git commit: {snapshot.git_commit}")
        if snapshot.manifests:
            summary_parts.append(f"Manifests: {', '.join(snapshot.manifests)}")
        if snapshot.git_status:
            summary_parts.append(f"Git status:\n{snapshot.git_status[:500]}")
        if snapshot.readme_summary:
            summary_parts.append(f"README excerpt:\n{snapshot.readme_summary[:800]}")
        if extra_summary:
            summary_parts.append(extra_summary)

        project_summary = "\n".join(summary_parts)
        summary_tokens = estimate_tokens(project_summary)

        tree_budget_chars = max(400, (budget // 4) * 4)
        tree_text = snapshot.tree
        if len(tree_text) > tree_budget_chars:
            tree_text = tree_text[:tree_budget_chars] + "\n  ... (truncated for budget)"

        used = summary_tokens + estimate_tokens(tree_text)

        indexed_set = set(snapshot.files)
        raw_candidates = requested_files if requested_files is not None else snapshot.files[:10]
        candidates = [normalize_rel_path(p) for p in raw_candidates]

        relevant_files: List[Dict[str, str]] = []
        for rel_path in candidates:
            if rel_path not in indexed_set:
                continue
            try:
                content = self.file_ops.read_file(rel_path)
            except (OSError, PathSafetyError):
                continue
            cost = estimate_tokens(content) + estimate_tokens(rel_path)
            if used + cost > budget:
                remaining_chars = max(0, (budget - used) * 4)
                if remaining_chars > 200:
                    relevant_files.append(
                        {"path": rel_path, "content": content[:remaining_chars] + "\n... [truncated]"}
                    )
                break
            relevant_files.append({"path": rel_path, "content": content})
            used += cost

        return {
            "project_summary": project_summary,
            "project_type": snapshot.project_type,
            "git_commit": snapshot.git_commit,
            "directory_tree": tree_text,
            "relevant_files": relevant_files,
        }
