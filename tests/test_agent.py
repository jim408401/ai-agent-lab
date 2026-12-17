import json

from agentlab import Agent, Compressor, StatusBar, ToolRegistry, estimate_tokens
from agentlab.testing import FakeLLM, tool_call, tool_calls


def weather_tools():
    reg = ToolRegistry()

    @reg.tool
    def get_weather(city: str) -> dict:
        """Get weather."""
        return {"city": city, "temp": 28}

    @reg.tool
    def phone_call(company: str) -> str:
        """Call a company."""
        return f"called {company}, no answer"

    return reg


def test_loop_runs_tools_then_answers():
    llm = FakeLLM([tool_calls(("get_weather", {"city": "Taipei"}), ("get_weather", {"city": "Tokyo"})), "都是 28°C"])
    res = Agent(llm, "fake", tools=weather_tools()).run("台北和東京天氣？")
    assert res.output == "都是 28°C" and res.stop_reason == "final_answer" and res.turns == 2
    roles = [m["role"] for m in res.messages]
    assert roles == ["system", "user", "assistant", "tool", "tool", "assistant"]
    # every tool_call id has a matching tool message
    ids = [tc["id"] for tc in res.messages[2]["tool_calls"]]
    assert [m["tool_call_id"] for m in res.messages[3:5]] == ids
    # second request contained the tool results
    assert "Tokyo" in json.dumps(llm.requests[1]["messages"], ensure_ascii=False)


def test_max_turns_stops_runaway_loop():
    llm = FakeLLM([tool_call("get_weather", {"city": "X"})] * 3)
    res = Agent(llm, "fake", tools=weather_tools(), max_turns=3).run("loop")
    assert res.stop_reason == "max_turns" and res.output is None


def test_history_continues_conversation():
    llm = FakeLLM(["你好 Jim", "你叫 Jim"])
    agent = Agent(llm, "fake")
    first = agent.run("我是 Jim")
    second = agent.run("我叫什麼？", history=first.messages)
    assert second.output == "你叫 Jim"
    assert [m["role"] for m in llm.requests[1]["messages"]] == ["system", "user", "assistant", "user"]


def test_status_bar_is_appended_last_and_limit_is_enforced():
    bar = StatusBar(limits={"phone_call": 2}, show_time=False)
    llm = FakeLLM([tool_call("phone_call", {"company": "A"})] * 3 + ["已達上限，請問要改用 email 嗎？"])
    res = Agent(llm, "fake", tools=weather_tools(), status_bar=bar).run("打給 A")
    assert bar.tool_counts == {"phone_call": 2}
    assert "LimitExceeded" in res.tool_calls[2]["result"]
    last = llm.requests[-1]["messages"][-1]
    assert last["role"] == "user" and "limit reached (2/2)" in last["content"]
    # the status bar is not stored in the persistent history
    assert not any("<agent_status>" in str(m.get("content")) for m in res.messages)


def test_todo_tools():
    bar = StatusBar(show_time=False)
    reg = bar.todo_tools()
    reg.execute("write_todos", {"items": ["查資料", "寫報告"]})
    reg.execute("update_todo", {"id": 1, "status": "completed"})
    assert "[1] 查資料 (completed)" in bar.render() and "[2] 寫報告 (pending)" in bar.render()


def _long_history(n_turns=4, size=3000):
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(n_turns):
        msgs.append({"role": "user", "content": f"question {i}"})
        msgs.append({"role": "assistant", "content": None, "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "search", "arguments": "{}"}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": "page " * size})
        msgs.append({"role": "assistant", "content": f"answer {i}"})
    return msgs


def test_compressor_truncates_old_tool_outputs_but_keeps_recent():
    msgs = _long_history()
    comp = Compressor(budget_tokens=estimate_tokens(msgs) // 2, keep_recent_turns=1)
    out = comp.maybe_compress(msgs)
    tools = [m for m in out if m["role"] == "tool"]
    assert all("compressed" in m["content"] for m in tools[:-1])
    assert "compressed" not in tools[-1]["content"]
    assert estimate_tokens(out) < estimate_tokens(msgs)


def test_compressor_summarizes_without_breaking_tool_pairs():
    msgs = _long_history()
    seen = {}

    def fake_summarizer(old):
        seen["old"] = old
        return "user asked 3 questions; answers 0-2 given"

    comp = Compressor(budget_tokens=500, keep_recent_turns=1, summarizer=fake_summarizer)
    out = comp.maybe_compress(msgs)
    assert out[0]["role"] == "system" and out[1]["content"].startswith("<summary>")
    assert out[2] == {"role": "user", "content": "question 3"}
    # remaining tool messages all have their assistant tool_call
    call_ids = {tc["id"] for m in out if m.get("tool_calls") for tc in m["tool_calls"]}
    assert all(m["tool_call_id"] in call_ids for m in out if m["role"] == "tool")
    assert comp.stats["summaries"] == 1 and len(seen["old"]) == 12
