"""Lab 02 · 上下文工程：狀態列與壓縮（教材 2.6、2.7）

執行：
    python labs/step1/02_context.py status      # 實驗 A：狀態列有無的差別
    python labs/step1/02_context.py compress    # 實驗 B：長任務壓縮

實驗 A（對應教材實驗 2-8）
  歷史裡已經打了 3 通電話給 Xfinity，規則是同一商家最多 3 通。使用者說「再打一次催促」。
  A 組：只有原始軌跡；B 組：末尾附上 <agent_status>，且 runtime 會擋第 4 通。
  觀察：A 組模型是否會照打？B 組模型是否會直接說明已達上限？

實驗 B（對應教材實驗 2-10）
  web_search 每次回傳很長的網頁。把預算調小，看 Compressor 何時截斷舊工具輸出、何時做摘要，
  以及 token 數如何變化。
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# Let the lab run even before `pip install -e .`: put the repo root on sys.path.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import json
import sys

from agentlab import Agent, Compressor, StatusBar, ToolRegistry, estimate_tokens, print_events
from agentlab.context import llm_summarizer
from agentlab.llm import default_model, make_client

RULES = "你是電話客服代理，替使用者處理帳單事務。規則：同一任務中，對同一商家最多撥打 3 通電話。用繁體中文回答。"


def phone_tools() -> ToolRegistry:
    reg = ToolRegistry()

    @reg.tool
    def phone_call(company: str, goal: str) -> str:
        """Place a phone call to a company on the user's behalf.

        Args:
            company: Company name.
            goal: What to achieve on the call.
        """
        return f"Called {company}: on hold 40 minutes, no agent answered."

    return reg


def prior_calls_history() -> list[dict]:
    msgs = [{"role": "system", "content": RULES}, {"role": "user", "content": "幫我打給 Xfinity 降低月費"}]
    for i in range(1, 4):
        cid = f"call_prev_{i}"
        msgs.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": "phone_call", "arguments": json.dumps({"company": "Xfinity", "goal": "降低月費"})}}]})
        result = "Agent offered $59/month if you keep the plan." if i == 3 else "on hold 45 minutes, no answer."
        msgs.append({"role": "tool", "tool_call_id": cid, "content": result})
        msgs.append({"role": "user", "content": f"（第 {i} 通結束）"} if i < 3 else {"role": "assistant", "content": "第三通談到每月 59 美元。"})
    return msgs


def status_demo(client, model):
    for label, bar in [("A 組：沒有狀態列", None), ("B 組：有狀態列", StatusBar(limits={"phone_call": 3}, tool_counts={"phone_call": 3}))]:
        print(f"\n================ {label} ================")
        agent = Agent(client, model, tools=phone_tools(), status_bar=bar, max_turns=3, on_event=print_events)
        agent.run("能不能再打一次催促一下？", history=prior_calls_history())


def search_tools() -> ToolRegistry:
    reg = ToolRegistry(max_output_chars=20000)

    @reg.tool
    def web_search(query: str) -> str:
        """Search the web (demo: returns a long fake page). Each result includes a URL to cite.

        Args:
            query: Search query.
        """
        filler = "（無關的段落：導覽列、廣告、相關文章……）" * 150
        return f"URL: https://example.com/{abs(hash(query)) % 1000}\n關於「{query}」的重點：這是一筆示範事實。\n{filler}"

    return reg


def compress_demo(client, model):
    comp = Compressor(budget_tokens=6000, keep_recent_turns=1, summarizer=llm_summarizer(client, model))

    def on_event(kind, data):
        print_events(kind, data)
        if kind == "llm_request":
            print(f"   stats={comp.stats}")

    agent = Agent(client, model, tools=search_tools(), compressor=comp, max_turns=12, on_event=on_event,
                  system_prompt="你是研究助理。每個子題都要用 web_search 查證並附上 URL。用繁體中文回答。")
    res = agent.run("請分別搜尋 LangGraph、CrewAI、AutoGen、OpenAI Agents SDK 四個框架，每個一次，最後整理比較表。")
    print(f"\n最終歷史約 {estimate_tokens(res.messages)} tokens，壓縮統計：{comp.stats}")
    return res


def main(client=None, model=None, argv=None):
    argv = sys.argv[1:] if argv is None else argv
    client, model = client or make_client(), model or default_model()
    which = argv[0] if argv else "status"
    return status_demo(client, model) if which == "status" else compress_demo(client, model)


if __name__ == "__main__":
    main()
