"""The agent loop, written from scratch (book ch.1.1.5 ReAct, ch.2.2.4).

    call model -> if it asked for tools: run them, append results -> call again
               -> if it answered with text: done

No framework. ~100 lines. Everything LangChain / LangGraph / the OpenAI
Agents SDK do sits on top of this loop, so being able to write and debug it
is the core skill interviewers probe.

The harness (this class) owns: assembling context, validating and executing
tool calls, enforcing limits, and stopping. The model only decides.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .context import Compressor, StatusBar
from .tools import ToolRegistry, _error

Message = dict
EventHandler = Callable[[str, dict], None]


@dataclass
class AgentResult:
    output: str | None
    messages: list[Message]
    turns: int
    stop_reason: str  # "final_answer" | "max_turns"
    tool_calls: list[dict] = field(default_factory=list)


class Agent:
    def __init__(
        self,
        client: Any,
        model: str,
        tools: ToolRegistry | None = None,
        system_prompt: str = "You are a helpful assistant. Use tools when they help; answer directly otherwise.",
        max_turns: int = 10,
        status_bar: StatusBar | None = None,
        compressor: Compressor | None = None,
        on_event: EventHandler | None = None,
        **completion_kwargs: Any,
    ):
        self.client = client
        self.model = model
        self.tools = tools or ToolRegistry()
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        self.status_bar = status_bar
        self.compressor = compressor
        self.on_event = on_event or (lambda kind, data: None)
        self.completion_kwargs = completion_kwargs

    # ------------------------------------------------------------------
    def run(self, user_input: str, history: list[Message] | None = None) -> AgentResult:
        """Run one user request. Pass `history` (a previous result's
        `.messages`) to continue a multi-turn conversation."""
        messages: list[Message] = list(history) if history else [{"role": "system", "content": self.system_prompt}]
        messages.append({"role": "user", "content": user_input})
        calls_log: list[dict] = []

        for turn in range(1, self.max_turns + 1):
            if self.compressor:
                messages = self.compressor.maybe_compress(messages)

            # Stable prefix first (cache friendly), volatile status LAST (book 2.3 / 2.6).
            request = messages + ([self.status_bar.as_message()] if self.status_bar else [])
            kwargs = dict(self.completion_kwargs)
            if len(self.tools):
                kwargs["tools"] = self.tools.schemas()
            self.on_event("llm_request", {"turn": turn, "n_messages": len(request)})
            response = self.client.chat.completions.create(model=self.model, messages=request, **kwargs)
            msg = response.choices[0].message

            assistant: Message = {"role": "assistant", "content": msg.content}
            if msg.tool_calls:
                assistant["tool_calls"] = [
                    {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in msg.tool_calls
                ]
            messages.append(assistant)

            if not msg.tool_calls:
                self.on_event("final", {"turn": turn, "content": msg.content})
                return AgentResult(msg.content, messages, turn, "final_answer", calls_log)

            if msg.content:
                self.on_event("thought", {"turn": turn, "content": msg.content})

            # Every tool_call MUST get a matching tool message, or the next API call fails.
            for tc in msg.tool_calls:
                name, args = tc.function.name, tc.function.arguments
                self.on_event("tool_call", {"turn": turn, "name": name, "arguments": args})
                result = self._execute(name, args)
                calls_log.append({"turn": turn, "name": name, "arguments": args, "result": result})
                self.on_event("tool_result", {"turn": turn, "name": name, "result": result})
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

        self.on_event("max_turns", {"turns": self.max_turns})
        return AgentResult(None, messages, self.max_turns, "max_turns", calls_log)

    # ------------------------------------------------------------------
    def _execute(self, name: str, arguments: str) -> str:
        if self.status_bar:
            # The runtime enforces limits; the status bar only tells the model about them.
            blocked = self.status_bar.check_limit(name)
            if blocked:
                return _error("LimitExceeded", blocked, "Tell the user the limit was reached and suggest alternatives.")
            count = self.status_bar.record(name)
            return f"[Tool call #{count} for '{name}']\n" + self.tools.execute(name, arguments)
        return self.tools.execute(name, arguments)


def print_events(kind: str, data: dict) -> None:
    """A simple tracer for the labs: shows the ReAct loop as it runs."""
    if kind == "llm_request":
        print(f"\n── turn {data['turn']} · sending {data['n_messages']} messages")
    elif kind == "thought":
        print(f"💭 {data['content']}")
    elif kind == "tool_call":
        print(f"🔧 {data['name']}({data['arguments']})")
    elif kind == "tool_result":
        text = data["result"]
        print(f"📥 {text[:300]}{'…' if len(text) > 300 else ''}")
    elif kind == "final":
        print(f"\n✅ {data['content']}")
    elif kind == "max_turns":
        print(f"\n⚠️  stopped after {data['turns']} turns without a final answer")
