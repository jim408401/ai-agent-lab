"""Context engineering: status bar + compression (book ch.2.3, 2.6, 2.7).

Two ideas from the book drive this module:

1. Agent Status Bar (2.6): counts, limits, TODOs and the current time are
   maintained by CODE and appended at the END of the request, instead of
   making the model re-count them from a long trajectory every turn.
   The runtime also enforces the limits; the status bar only informs.

2. Compression (2.7): keep the stable prefix (system prompt + tool schemas)
   untouched so the KV / prompt cache still hits, compress OLD history in
   batches, never split an assistant tool_call from its tool result, and
   keep decisions / constraints / failures / citations in the summary.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Literal

from .tools import ToolRegistry

Message = dict


def estimate_tokens(messages: list[Message]) -> int:
    """Rough token estimate: ~3 chars/token (CJK text is denser than English).

    Good enough for budgeting; use the provider's tokenizer for billing.
    """
    return len(json.dumps(messages, ensure_ascii=False)) // 3


# --------------------------------------------------------------------------
# Status bar
# --------------------------------------------------------------------------
TodoStatus = Literal["pending", "in_progress", "completed", "cancelled"]


@dataclass
class StatusBar:
    """Runtime-maintained state, rendered as an `<agent_status>` block."""

    limits: dict[str, int] = field(default_factory=dict)  # tool name -> max calls
    tool_counts: dict[str, int] = field(default_factory=dict)
    todos: list[dict] = field(default_factory=list)
    clock: Callable[[], datetime] = datetime.now
    show_time: bool = True

    def record(self, tool_name: str) -> int:
        self.tool_counts[tool_name] = self.tool_counts.get(tool_name, 0) + 1
        return self.tool_counts[tool_name]

    def check_limit(self, tool_name: str) -> str | None:
        """Return an error message if calling `tool_name` would exceed its limit."""
        limit = self.limits.get(tool_name)
        if limit is not None and self.tool_counts.get(tool_name, 0) >= limit:
            return f"Limit reached: '{tool_name}' already called {limit}/{limit} times in this task."
        return None

    def render(self) -> str:
        lines = ["<agent_status>"]
        if self.show_time:
            lines.append(f"Current time: {self.clock().strftime('%Y-%m-%d %H:%M:%S')}")
        if self.tool_counts:
            calls = ", ".join(
                f"{n}: {c}" + (f"/{self.limits[n]} max" if n in self.limits else "")
                for n, c in self.tool_counts.items()
            )
            lines.append(f"Tool calls so far: {calls}")
        for name, limit in self.limits.items():
            if self.tool_counts.get(name, 0) >= limit:
                lines.append(f"Constraint: '{name}' limit reached ({limit}/{limit}); do not call it again.")
        if self.todos:
            lines.append("TODO:")
            for t in self.todos:
                lines.append(f"  [{t['id']}] {t['content']} ({t['status']})")
        lines.append("</agent_status>")
        return "\n".join(lines)

    def as_message(self) -> Message:
        # Sent as a `user` message at the end of the request (book fig.2-15).
        return {"role": "user", "content": self.render()}

    def todo_tools(self) -> ToolRegistry:
        """Tools that let the model maintain its own plan (book exp.2-9)."""
        reg = ToolRegistry()
        bar = self

        @reg.tool
        def write_todos(items: list[str]) -> str:
            """Replace the whole TODO list with a new plan. Use at the start of a multi-step task.

            Args:
                items: Ordered list of step descriptions.
            """
            bar.todos = [{"id": i + 1, "content": c, "status": "pending"} for i, c in enumerate(items)]
            return f"Saved {len(items)} TODO items."

        @reg.tool
        def update_todo(id: int, status: TodoStatus) -> str:
            """Update the status of one TODO item.

            Args:
                id: TODO item id as shown in <agent_status>.
                status: New status.
            """
            for t in bar.todos:
                if t["id"] == id:
                    t["status"] = status
                    return f"TODO {id} -> {status}"
            raise ValueError(f"No TODO with id {id}")

        return reg


# --------------------------------------------------------------------------
# Compression
# --------------------------------------------------------------------------
SUMMARY_PROMPT = """You are compressing the earlier part of an AI agent's working history so it can continue the task.
Write a concise handoff note in the same language as the conversation. Keep:
- the user's goal and every explicit constraint or preference
- decisions already made and why
- confirmed facts WITH their sources (URLs, file paths, document ids)
- failures / dead ends, so they are not repeated
- open questions and the next planned step
Drop raw tool output that is no longer needed. Do not invent facts."""

Summarizer = Callable[[list[Message]], str]


def llm_summarizer(client, model: str) -> Summarizer:
    def summarize(messages: list[Message]) -> str:
        transcript = json.dumps(messages, ensure_ascii=False)[:60000]
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": SUMMARY_PROMPT}, {"role": "user", "content": transcript}],
        )
        return resp.choices[0].message.content or ""

    return summarize


@dataclass
class Compressor:
    """Two-level compression, cheapest first.

    Level 1 (no LLM call): shorten OLD tool results that are long.
    Level 2 (LLM call):    if still over budget, summarize everything before the
                           last `keep_recent_turns` user turns into one message.
    """

    budget_tokens: int = 24_000
    keep_recent_turns: int = 2
    old_tool_output_chars: int = 600
    summarizer: Summarizer | None = None
    stats: dict = field(default_factory=lambda: {"truncations": 0, "summaries": 0})

    def maybe_compress(self, messages: list[Message]) -> list[Message]:
        if estimate_tokens(messages) <= self.budget_tokens:
            return messages
        cut = self._safe_cut(messages)
        messages = self._truncate_old_tool_outputs(messages, cut)
        if estimate_tokens(messages) <= self.budget_tokens or self.summarizer is None:
            return messages
        return self._summarize(messages, cut)

    def _safe_cut(self, messages: list[Message]) -> int:
        """Index where the 'recent' part starts. Always lands on a real user
        message, so an assistant tool_call and its tool results stay together."""
        user_idx = [
            i for i, m in enumerate(messages)
            if m.get("role") == "user" and not str(m.get("content", "")).startswith("<summary>")
        ]
        if len(user_idx) <= self.keep_recent_turns:
            return user_idx[0] if user_idx else len(messages)
        return user_idx[-self.keep_recent_turns]

    def _truncate_old_tool_outputs(self, messages: list[Message], cut: int) -> list[Message]:
        out = []
        for i, m in enumerate(messages):
            content = m.get("content")
            if i < cut and m.get("role") == "tool" and isinstance(content, str) and len(content) > self.old_tool_output_chars:
                m = {**m, "content": content[: self.old_tool_output_chars] + f"\n...[compressed: {len(content)} chars originally]"}
                self.stats["truncations"] += 1
            out.append(m)
        return out

    def _summarize(self, messages: list[Message], cut: int) -> list[Message]:
        head = [m for m in messages[:cut] if m.get("role") == "system"]
        middle = [m for m in messages[:cut] if m.get("role") != "system"]
        if not middle:
            return messages
        summary = self.summarizer(middle)
        self.stats["summaries"] += 1
        note = {"role": "user", "content": f"<summary>\nEarlier work, compressed:\n{summary}\n</summary>"}
        return head + [note] + messages[cut:]
