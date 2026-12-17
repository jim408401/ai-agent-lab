"""A scripted fake LLM client so the agent can be tested without an API key.

    client = FakeLLM([
        tool_call("get_weather", {"city": "Taipei"}),
        "台北現在 28°C。",
    ])

Each scripted item is one model response: a string (final text) or the
result of `tool_call(...)` / `tool_calls(...)`. Requests are recorded in
`client.requests` so tests can assert what the model was shown.
"""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from typing import Any


def tool_calls(*calls: tuple[str, dict], content: str | None = None) -> dict:
    return {"content": content, "tool_calls": list(calls)}


def tool_call(name: str, args: dict, content: str | None = None) -> dict:
    return tool_calls((name, args), content=content)


class FakeLLM:
    def __init__(self, script: list[Any]):
        self.script = list(script)
        self.requests: list[dict] = []
        self._n = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        if not self.script:
            raise AssertionError("FakeLLM script exhausted")
        item = self.script.pop(0)
        if isinstance(item, str):
            msg = SimpleNamespace(content=item, tool_calls=None)
        else:
            tcs = []
            for name, args in item["tool_calls"]:
                self._n += 1
                fn = SimpleNamespace(name=name, arguments=args if isinstance(args, str) else json.dumps(args, ensure_ascii=False))
                tcs.append(SimpleNamespace(id=f"call_{self._n}", type="function", function=fn))
            msg = SimpleNamespace(content=item.get("content"), tool_calls=tcs)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])
