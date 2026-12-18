"""Lab 01 · 從零寫 Agent Loop 與 Tool Calling（教材 1.1、2.2）

執行：
    python labs/step1/01_agent_loop.py                 # 跑預設問題
    python labs/step1/01_agent_loop.py "你的問題"
    python labs/step1/01_agent_loop.py --chat          # 多輪對話

觀察重點：
1. 模型在一輪裡可能同時要求多個工具（parallel tool calls）。
2. 工具出錯時（例如計算式寫錯），錯誤訊息會回到模型，它會自己修正再呼叫。
3. 每一輪送出的 messages 數量一直增加，這就是「上下文」在長大。
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# Let the lab run even before `pip install -e .`: put the repo root on sys.path.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import ast
import operator
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

from agentlab import Agent, ToolRegistry, print_events
from agentlab.llm import default_model, make_client

tools = ToolRegistry()


@tools.tool
def get_current_time(timezone: str) -> dict:
    """Get the current date and time in a timezone. Use whenever the answer depends on "now".

    Args:
        timezone: IANA timezone name, e.g. "Asia/Taipei", "America/New_York".
    """
    now = datetime.now(ZoneInfo(timezone))
    return {"timezone": timezone, "datetime": now.isoformat(timespec="seconds"), "weekday": now.strftime("%A")}


@tools.tool
def get_weather(city: str) -> dict:
    """Get current weather for a city (demo data, not real). Use for weather questions.

    Args:
        city: City name in English, e.g. "Taipei".
    """
    demo = {"taipei": (24, "多雲"), "tokyo": (9, "晴"), "new york": (-2, "小雪")}
    if city.lower() not in demo:
        raise ValueError(f"No demo data for {city!r}. Supported: Taipei, Tokyo, New York")
    temp, sky = demo[city.lower()]
    return {"city": city, "temp_c": temp, "sky": sky}


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.Mod: operator.mod}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("Only numbers and + - * / % ** ( ) are allowed")


@tools.tool
def calculator(expression: str) -> float:
    """Evaluate an arithmetic expression exactly. Use for ANY math instead of computing in your head.

    Args:
        expression: Python-style arithmetic, e.g. "(2990 * 3) - 5000".
    """
    return _eval(ast.parse(expression, mode="eval").body)


SYSTEM = "你是一個樂於助人的助理，用繁體中文回答。需要即時資訊或計算時一定要使用工具，不要猜。"
DEFAULT_Q = "現在台北幾點？東京天氣如何？另外 2990 乘以 3 再加 15% 稅是多少？"


def main(client=None, model=None, argv=None):
    argv = sys.argv[1:] if argv is None else argv
    agent = Agent(client or make_client(), model or default_model(), tools=tools, system_prompt=SYSTEM, on_event=print_events)
    if argv[:1] == ["--chat"]:
        history = None
        while (q := input("\n你> ").strip()) not in ("", "exit", "quit"):
            history = agent.run(q, history=history).messages
        return None
    return agent.run(argv[0] if argv else DEFAULT_Q)


if __name__ == "__main__":
    main()
