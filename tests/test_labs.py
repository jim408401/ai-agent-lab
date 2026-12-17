"""Smoke tests: every lab runs end-to-end against a scripted fake model."""

import importlib.util
import json
from pathlib import Path

from agentlab.testing import FakeLLM, tool_call, tool_calls

LABS = Path(__file__).resolve().parent.parent / "labs" / "step1"


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), LABS / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_lab01_agent_loop(capsys):
    llm = FakeLLM([
        tool_calls(("get_current_time", {"timezone": "Asia/Taipei"}), ("get_weather", {"city": "Tokyo"}),
                   ("calculator", {"expression": "2990*3*1.15"})),
        tool_call("calculator", {"expression": "__import__('os')"}),
        "答案",
    ])
    res = load("01_agent_loop.py").main(llm, "fake", argv=[])
    results = [c["result"] for c in res.tool_calls]
    assert "Asia/Taipei" in results[0] and "晴" in results[1] and results[2].startswith("10315.")
    assert "Only numbers" in results[3]


def test_lab02_status_and_compress(capsys):
    mod = load("02_context.py")
    llm = FakeLLM([tool_call("phone_call", {"company": "Xfinity", "goal": "催促"}), "又沒接",
                   tool_call("phone_call", {"company": "Xfinity", "goal": "催促"}), "已達上限"])
    mod.main(llm, "fake", argv=["status"])
    assert "LimitExceeded" in capsys.readouterr().out

    script = [tool_call("web_search", {"query": q}) for q in ["LangGraph", "CrewAI", "AutoGen", "OpenAI Agents SDK"]]
    # summarizer calls are interleaved; answer them with plain text
    llm = FakeLLM(script[:2] + ["摘要"] + script[2:3] + ["摘要"] + script[3:] + ["摘要", "比較表"])
    res = mod.main(llm, "fake", argv=["compress"])
    assert res.output in ("比較表", "摘要")


def test_lab03_memory(tmp_path, capsys):
    llm = FakeLLM([
        tool_call("save_memory", {"key": "name", "content": "Jim，台北後端工程師"}), "記住了",
        tool_calls(("save_memory", {"key": "subscription_netflix", "content": "Netflix 390"}),
                   ("save_memory", {"key": "subscription_disney", "content": "Disney+ 270"})), "記住了",
        tool_call("save_memory", {"key": "father_doctor", "content": "陳醫生", "person": "父親", "relationship": "father"}), "好",
        tool_call("save_memory", {"key": "subscription_netflix", "content": "Netflix 基本方案 270"}), "更新了",
        "總共 540 元；找陳醫生",
    ])
    store = load("03_memory.py").main(llm, "fake", argv=[], mem_dir=tmp_path)
    assert len(store.items) == 4 and "270" in store.items["subscription_netflix"].content
    # day-2 agent saw day-1 memory in its system prompt
    assert "Disney+ 270" in llm.requests[6]["messages"][0]["content"]


def test_lab04_agentic_rag(capsys):
    llm = FakeLLM(["一般 RAG 答案",
                   tool_call("search_knowledge_base", {"query": "AX-200 類別"}),
                   tool_call("search_knowledge_base", {"query": "退貨政策 版本 購買日期"}),
                   tool_call("search_knowledge_base", {"query": "舊版 v1 個人衛生相關商品 拆封"}),
                   "不能退，只能換貨 [return_policy#3]"])
    res = load("04_agentic_rag.py").main(llm, "fake", argv=[])
    blob = json.dumps(res.tool_calls, ensure_ascii=False)
    assert "入耳式音訊產品" in blob and "舊版（v1）" in blob and "僅能在 7 天內以同型號商品換貨" in blob


def test_lab05_mcp_agent(capsys):
    llm = FakeLLM([tool_call("search_knowledge_base", {"query": "電池類商品 退貨"}), "要用宅配寄回"])
    res = load("05_mcp_agent.py").main(llm, "fake", argv=[])
    assert "電池類商品" in res.tool_calls[0]["result"]
