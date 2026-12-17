"""Long-term user memory (book ch.3.1).

Design choices, following the chapter:
- Mixed storage (3.1.3): simple keyed notes for plain facts, plus optional
  structured fields (person / relationship / source) for facts where WHO and
  WHY matter ("Advanced JSON Cards").
- Update by stable KEY, never "rewrite all memory" — the book's exp.3-2 shows
  an LLM rewriting the whole memory each session silently drops old items
  (Netflix and Disney+ disappearing). Upserting one key cannot do that.
- Every change is appended to a log first (3.1.4 "log then checkpoint"), so
  you can audit how a memory changed.
- Retrieval with BM25; the top memories are injected into the system prompt,
  and the model can also call `recall_memory` itself.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from .rag import BM25
from .tools import ToolRegistry


@dataclass
class MemoryItem:
    key: str
    content: str
    tags: list[str] = field(default_factory=list)
    person: str = "user"  # who the fact is about
    relationship: str = "self"  # relation of `person` to the user
    source: str = ""  # where we learned it (backstory)
    updated_at: str = ""


class MemoryStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path = self.path.with_suffix(".log.jsonl")
        self.items: dict[str, MemoryItem] = {}
        if self.path.exists():
            for d in json.loads(self.path.read_text(encoding="utf-8")):
                self.items[d["key"]] = MemoryItem(**d)

    # ---- writes ---------------------------------------------------------
    def upsert(self, key: str, content: str, **fields) -> MemoryItem:
        key = key.strip().lower().replace(" ", "_")
        old = self.items.get(key)
        item = MemoryItem(key=key, content=content, **fields)
        item.updated_at = datetime.now().isoformat(timespec="seconds")
        self.items[key] = item
        self._log("update" if old else "add", item, previous=asdict(old) if old else None)
        self._save()
        return item

    def delete(self, key: str) -> bool:
        item = self.items.pop(key, None)
        if item:
            self._log("delete", item)
            self._save()
        return item is not None

    # ---- reads ----------------------------------------------------------
    def search(self, query: str, k: int = 5) -> list[MemoryItem]:
        items = list(self.items.values())
        if not items:
            return []
        texts = [f"{i.key} {i.content} {' '.join(i.tags)} {i.person} {i.relationship}" for i in items]
        scores = BM25(texts).scores(query)
        ranked = sorted(range(len(items)), key=lambda i: -scores[i])
        return [items[i] for i in ranked[:k] if scores[i] > 0]

    def render(self, query: str | None = None, k: int = 8) -> str:
        items = self.search(query, k) if query else list(self.items.values())[-k:]
        if not items:
            return ""
        lines = ["<user_memory>"]
        for i in items:
            who = "" if i.person == "user" else f" (about {i.person}, user's {i.relationship})"
            lines.append(f"- [{i.key}]{who} {i.content}")
        lines.append("</user_memory>")
        return "\n".join(lines)

    # ---- tools ----------------------------------------------------------
    def as_tools(self) -> ToolRegistry:
        reg = ToolRegistry()
        store = self

        @reg.tool
        def save_memory(key: str, content: str, tags: list[str] | None = None, person: str = "user", relationship: str = "self") -> str:
            """Save or UPDATE one long-term fact about the user (preferences, profile, people they mention).
            Use a stable snake_case key; saving an existing key replaces only that fact.
            Do not save secrets such as passwords or full card numbers.

            Args:
                key: Stable id, e.g. "diet", "home_city", "subscription_netflix", "father_doctor".
                content: The fact in one or two sentences.
                tags: Optional topic tags, e.g. ["food"].
                person: Who the fact is about; "user" for the user themself.
                relationship: Relation of that person to the user, e.g. "father".
            """
            store.upsert(key, content, tags=tags or [], person=person, relationship=relationship, source="conversation")
            return f"saved memory '{key}'"

        @reg.tool
        def recall_memory(query: str) -> list[dict]:
            """Search long-term memory about the user. Use before answering anything personal.

            Args:
                query: What you want to know, e.g. "訂閱 服務 月費".
            """
            return [{"key": i.key, "content": i.content, "person": i.person} for i in store.search(query, k=8)]

        @reg.tool
        def forget_memory(key: str) -> str:
            """Delete a memory the user asked to forget or that is clearly outdated.

            Args:
                key: The memory key.
            """
            return "deleted" if store.delete(key) else f"no memory with key {key!r}"

        return reg

    # ---- persistence ----------------------------------------------------
    def _save(self) -> None:
        data = [asdict(i) for i in self.items.values()]
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def _log(self, op: str, item: MemoryItem, previous: dict | None = None) -> None:
        entry = {"op": op, "at": datetime.now().isoformat(timespec="seconds"), "item": asdict(item), "previous": previous}
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
