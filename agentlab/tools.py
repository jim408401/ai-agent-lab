"""Tool registry: turn plain Python functions into LLM tools.

Book references
- ch.1.1.2  tool calling = model proposes (name, args); the harness executes.
- ch.4.2.2  a tool description should say WHEN to use it, the input format
            (with an example) and what comes back.
- ch.2.6    detailed, actionable error messages help the model self-correct.

Usage:

    registry = ToolRegistry()

    @registry.tool
    def get_weather(city: str, unit: Literal["celsius", "fahrenheit"] = "celsius") -> dict:
        '''Get current weather for a city. Use when the user asks about weather.

        Args:
            city: City name in English, e.g. "Taipei".
            unit: Temperature unit.
        '''
"""

from __future__ import annotations

import inspect
import json
import re
import traceback
import types
import typing
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, get_args, get_origin

_PY_TO_JSON = {str: "string", int: "integer", float: "number", bool: "boolean", dict: "object"}


def _type_to_schema(tp: Any) -> dict:
    origin = get_origin(tp)
    if origin is Literal:
        values = list(get_args(tp))
        return {"type": _PY_TO_JSON.get(type(values[0]), "string"), "enum": values}
    if origin in (typing.Union, types.UnionType):
        non_none = [a for a in get_args(tp) if a is not type(None)]
        if len(non_none) == 1:
            return _type_to_schema(non_none[0])
        return {"anyOf": [_type_to_schema(a) for a in non_none]}
    if origin in (list, tuple, set):
        args = get_args(tp)
        return {"type": "array", "items": _type_to_schema(args[0]) if args else {}}
    if origin is dict:
        return {"type": "object"}
    if tp in _PY_TO_JSON:
        return {"type": _PY_TO_JSON[tp]}
    if tp is list:
        return {"type": "array"}
    return {"type": "string"}


def _parse_docstring(doc: str) -> tuple[str, dict[str, str]]:
    """Split a Google-style docstring into (description, {param: description})."""
    if not doc:
        return "", {}
    doc = inspect.cleandoc(doc)
    parts = re.split(r"^\s*Args:\s*$", doc, maxsplit=1, flags=re.MULTILINE)
    description = parts[0].strip()
    params: dict[str, str] = {}
    if len(parts) == 2:
        current = None
        for line in parts[1].splitlines():
            m = re.match(r"^\s{0,8}(\w+)\s*(\(.*?\))?:\s*(.*)$", line)
            if m:
                current = m.group(1)
                params[current] = m.group(3).strip()
            elif current and line.strip():
                params[current] += " " + line.strip()
    return description, params


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[..., Any]

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }


def tool_from_function(fn: Callable, name: str | None = None, description: str | None = None) -> Tool:
    doc_desc, param_docs = _parse_docstring(fn.__doc__ or "")
    hints = typing.get_type_hints(fn)
    properties: dict[str, dict] = {}
    required: list[str] = []
    for pname, param in inspect.signature(fn).parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        prop = _type_to_schema(hints.get(pname, str))
        if pname in param_docs:
            prop["description"] = param_docs[pname]
        if param.default is inspect.Parameter.empty:
            required.append(pname)
        else:
            prop["default"] = param.default
        properties[pname] = prop
    schema = {"type": "object", "properties": properties, "required": required}
    return Tool(name=name or fn.__name__, description=description or doc_desc, parameters=schema, fn=fn)


@dataclass
class ToolRegistry:
    max_output_chars: int = 8000
    _tools: dict[str, Tool] = field(default_factory=dict)

    # ---- registration -------------------------------------------------
    def tool(self, fn: Callable | None = None, *, name: str | None = None, description: str | None = None):
        """Decorator. Works as `@registry.tool` or `@registry.tool(name=...)`."""

        def wrap(f: Callable) -> Callable:
            self.register(tool_from_function(f, name=name, description=description))
            return f

        return wrap(fn) if fn is not None else wrap

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool name: {tool.name}")
        self._tools[tool.name] = tool

    def extend(self, other: "ToolRegistry") -> "ToolRegistry":
        for t in other._tools.values():
            self.register(t)
        return self

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self._tools.values()]

    # ---- execution ----------------------------------------------------
    def execute(self, name: str, arguments: str | dict | None) -> str:
        """Run a tool and ALWAYS return a string for the `tool` message.

        Errors are returned to the model (not raised) so it can retry with
        better arguments, which is how a ReAct loop recovers.
        """
        if name not in self._tools:
            return _error("UnknownTool", f"No tool named {name!r}.", f"Available tools: {', '.join(self._tools)}")
        if isinstance(arguments, str):
            try:
                args = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as e:
                return _error("InvalidJSON", str(e), "Arguments must be a valid JSON object.")
        else:
            args = arguments or {}
        if not isinstance(args, dict):
            return _error("InvalidArguments", "Arguments must be a JSON object.", None)

        tool = self._tools[name]
        try:
            result = tool.fn(**args)
        except TypeError as e:
            return _error("InvalidArguments", str(e), f"Expected schema: {json.dumps(tool.parameters, ensure_ascii=False)}")
        except Exception as e:  # noqa: BLE001 - surface every failure to the model
            tb = traceback.format_exc(limit=2)
            return _error(type(e).__name__, str(e), None, trace=tb[-600:])
        return self._truncate(_to_text(result))

    def _truncate(self, text: str) -> str:
        if len(text) <= self.max_output_chars:
            return text
        head = text[: self.max_output_chars]
        return head + f"\n...[truncated: showing {self.max_output_chars} of {len(text)} chars]"


def _to_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    try:
        return json.dumps(result, ensure_ascii=False, default=str)
    except TypeError:
        return str(result)


def _error(kind: str, message: str, hint: str | None, trace: str | None = None) -> str:
    payload = {"error": {"type": kind, "message": message}}
    if hint:
        payload["error"]["hint"] = hint
    if trace:
        payload["error"]["trace"] = trace
    return json.dumps(payload, ensure_ascii=False)
