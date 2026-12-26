"""Group decisions: several models judge or propose in parallel, then votes are tallied."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from client.engine import prompts
from client.engine.llm import LLMError
from client.engine.pool import ModelPool
from client.engine.protocol import extract_json


@dataclass
class Vote:
    voter: str
    approve: bool
    weight: int
    issues: List[str] = field(default_factory=list)


@dataclass
class Verdict:
    approved: bool
    votes: List[Vote] = field(default_factory=list)

    @property
    def issues(self) -> List[str]:
        found: List[str] = []
        for vote in self.votes:
            if not vote.approve:
                found.extend(i for i in vote.issues if i not in found)
        return found

    def tally(self) -> str:
        return ", ".join(f"{v.voter}{' x2' if v.weight > 1 else ''}: {'approve' if v.approve else 'revise'}" for v in self.votes)


def _ask_all(
    pool: ModelPool,
    requests: Dict[str, List[Dict[str, str]]],
    cancel: Optional[threading.Event],
    json_mode: bool,
    max_tokens: int,
) -> Dict[str, str]:
    """One request per model, concurrently. A model that fails simply abstains."""

    def _one(item: Tuple[str, List[Dict[str, str]]]) -> Tuple[str, str]:
        model_id, messages = item
        try:
            reply = pool.generate(model_id, messages, json_mode=json_mode, max_tokens=max_tokens, cancel=cancel)
        except LLMError:
            return model_id, ""
        return model_id, reply.text

    if not requests:
        return {}
    with ThreadPoolExecutor(max_workers=len(requests)) as executor:
        return {k: v for k, v in executor.map(_one, requests.items()) if v.strip()}


def parse_vote(text: str) -> Optional[Tuple[bool, List[str]]]:
    data = extract_json(text) or {}
    word = str(data.get("verdict") or data.get("vote") or data.get("decision") or "").strip().lower()
    if word.startswith(("approve", "accept", "yes", "pass")):
        approve = True
    elif word.startswith(("revise", "reject", "no", "fail", "change")):
        approve = False
    else:
        return None
    raw = data.get("issues") or data.get("reason") or []
    issues = [str(i).strip() for i in (raw if isinstance(raw, list) else [raw]) if str(i).strip()]
    return approve, issues


def review(
    pool: ModelPool,
    voters: Sequence[str],
    subject: str,
    cancel: Optional[threading.Event] = None,
) -> Verdict:
    """Weighted approve/revise vote. ``voters[0]`` breaks ties."""
    messages = [{"role": "system", "content": prompts.REVIEWER}, {"role": "user", "content": subject}]
    replies = _ask_all(pool, {v: messages for v in voters}, cancel, json_mode=True, max_tokens=600)
    votes: List[Vote] = []
    for voter in voters:
        parsed = parse_vote(replies.get(voter, ""))
        # "revise" without saying what is wrong is not actionable.
        if parsed and (parsed[0] or parsed[1]):
            votes.append(Vote(voter, parsed[0], pool.weight(voter), parsed[1]))
    if not votes:
        return Verdict(True, [])
    yes = sum(v.weight for v in votes if v.approve)
    no = sum(v.weight for v in votes if not v.approve)
    approved = yes > no if yes != no else votes[0].approve
    return Verdict(approved, votes)


@dataclass
class Decision:
    winner: str  # model id
    answer: str
    proposals: Dict[str, str]
    scores: Dict[str, int]


def debate(
    pool: ModelPool,
    members: Sequence[str],
    question: str,
    context: str = "",
    cancel: Optional[threading.Event] = None,
    on_proposal: Optional[Callable[[str, str], None]] = None,
) -> Decision:
    """Round 1: everyone proposes. Round 2: everyone votes for someone else's proposal."""
    user = f"{context}\n\nQUESTION: {question}".strip()
    opening = [{"role": "system", "content": prompts.OPINION}, {"role": "user", "content": user}]
    proposals = _ask_all(pool, {m: opening for m in members}, cancel, json_mode=False, max_tokens=400)
    if not proposals:
        raise LLMError("No team member answered.")
    if on_proposal is not None:
        for member, text in proposals.items():
            on_proposal(member, text)
    letters = {chr(ord("A") + i): member for i, member in enumerate(proposals)}
    scores = {member: 0 for member in proposals}
    if len(proposals) > 1:
        ballots = {}
        for voter in proposals:
            listing = "\n\n".join(
                f"[{letter}]{' (your own, do not choose)' if m == voter else ''}\n{proposals[m][:1200]}"
                for letter, m in letters.items()
            )
            ballots[voter] = [
                {"role": "system", "content": prompts.BALLOT},
                {"role": "user", "content": f"{user}\n\nPROPOSALS:\n{listing}"},
            ]
        for voter, text in _ask_all(pool, ballots, cancel, json_mode=True, max_tokens=200).items():
            choice = str((extract_json(text) or {}).get("best", "")).strip().strip("[]").upper()[:1]
            chosen = letters.get(choice)
            if chosen and chosen != voter:
                scores[chosen] += pool.weight(voter)
    # Ties go to the stronger model, then to the order members were given.
    winner = max(proposals, key=lambda m: (scores[m], pool.weight(m), -list(members).index(m)))
    return Decision(winner, proposals[winner], proposals, scores)
