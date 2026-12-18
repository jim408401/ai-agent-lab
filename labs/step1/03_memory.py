"""Lab 03 · 使用者長期記憶（教材 3.1）

執行：
    python labs/step1/03_memory.py          # 跑兩段「不同天」的對話
    python labs/step1/03_memory.py --reset  # 清空記憶重來

觀察重點：
1. 第一段對話裡，模型會用 save_memory 把事實存成「一個 key 一件事」。
2. 第二段是全新的 Agent（沒有對話歷史），只靠記憶回答。
3. 打開 labs/.memory/user.log.jsonl 看每次記憶變更，對照教材 3.1.4「先寫日誌再建狀態」。
4. 實驗：把 Netflix 改成基本方案後，Disney+ 還在嗎？（教材實驗 3-2 的失敗案例）
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# Let the lab run even before `pip install -e .`: put the repo root on sys.path.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import shutil
import sys
from pathlib import Path

from agentlab import Agent, print_events
from agentlab.llm import default_model, make_client
from agentlab.memory import MemoryStore

MEM_DIR = Path(__file__).resolve().parent.parent / ".memory"

SYSTEM = """你是使用者的個人助理，用繁體中文回答。
- 使用者提到值得長期記住的事（偏好、身分、訂閱、家人資訊），用 save_memory 存下來，一件事一個 key。
- 事實有變化時，用同一個 key 更新，不要新增重複的 key。
- 回答個人問題前，先看下方記憶；不夠時用 recall_memory 查。
{memory}"""

SESSION_1 = [
    "嗨，我叫 Jim，住在台北，是後端工程師，最近在學 AI Agent。",
    "我訂了 Netflix 標準方案每月 390 元、Disney+ 每月 270 元，還有 Spotify 每月 149 元。",
    "我爸的家醫科醫生是陳醫生，我自己的牙醫是林醫生。",
]
SESSION_2 = [
    "Netflix 我降成基本方案了，每月 270 元。",
    "我現在每個月影音訂閱總共花多少？我爸要看病該找誰？",
]


def run_session(client, model, store: MemoryStore, turns: list[str], title: str):
    print(f"\n================ {title} ================")
    agent = Agent(client, model, tools=store.as_tools(), system_prompt=SYSTEM.format(memory=store.render(k=20)), on_event=print_events)
    history = None
    for q in turns:
        print(f"\n你> {q}")
        history = agent.run(q, history=history).messages
        # refresh injected memory for the next turn of the same session
        history[0] = {"role": "system", "content": SYSTEM.format(memory=store.render(k=20))}


def main(client=None, model=None, argv=None, mem_dir: Path = MEM_DIR):
    argv = sys.argv[1:] if argv is None else argv
    if "--reset" in argv and mem_dir.exists():
        shutil.rmtree(mem_dir)
    client, model = client or make_client(), model or default_model()
    store = MemoryStore(mem_dir / "user.json")
    run_session(client, model, store, SESSION_1, "第一天")
    store = MemoryStore(mem_dir / "user.json")  # reload from disk = a new process
    run_session(client, model, store, SESSION_2, "第二天（新的 Agent，只有記憶）")
    print("\n目前記憶：\n" + store.render(k=50))
    return store


if __name__ == "__main__":
    main()
