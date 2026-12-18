"""Lab 04 · 一般 RAG vs Agentic RAG（教材 3.2、3.3.4）

執行：
    python labs/step1/04_agentic_rag.py
    python labs/step1/04_agentic_rag.py "你的問題"

預設問題需要「多跳」：
  1) 先查 AX-200 屬於哪個商品類別（products）
  2) 再依購買日期判斷適用哪一版退貨政策（v1 / v2）
  3) 再找該版本對「個人衛生相關商品」拆封後的規定
一般 RAG 只用原問題檢索一次，常常少了其中一塊；Agentic RAG 讓模型自己決定要不要再查、查什麼。
正確答案：11/20 購買適用舊版 v1，入耳式耳機拆封後不能退，只能 7 天內換貨一次。

設定 EMBED_MODEL 後會自動改成 BM25 + 向量的混合檢索（RRF）。
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# Let the lab run even before `pip install -e .`: put the repo root on sys.path.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import json
import sys
from pathlib import Path

from agentlab import Agent, print_events
from agentlab.llm import default_model, make_client
from agentlab.rag import KnowledgeBase

KB_DIR = Path(__file__).resolve().parent.parent / "data" / "kb"
DEFAULT_Q = "我 2026/11/20 買的 AX-200 已經拆封了，現在還能退貨嗎？"
SYSTEM = "你是晴光 3C 的客服，用繁體中文回答。只根據知識庫內容回答，並在句尾用 [source] 標註出處。資訊不足時要說不知道。"


def naive_rag(client, model, kb: KnowledgeBase, question: str) -> str:
    hits = kb.search(question, k=3)
    context = "\n\n".join(f"[{c.id}] {c.doc} / {c.heading}\n{c.text}" for c in hits)
    print("檢索到：", [c.id for c in hits])
    resp = client.chat.completions.create(model=model, messages=[
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"參考資料：\n{context}\n\n問題：{question}"},
    ])
    return resp.choices[0].message.content


def agentic_rag(client, model, kb: KnowledgeBase, question: str):
    agent = Agent(client, model, tools=kb.as_tools(), max_turns=8, on_event=print_events,
                  system_prompt=SYSTEM + "\n先想清楚回答需要哪些資訊，逐一用 search_knowledge_base 查證；結果不夠就換關鍵字再查。")
    return agent.run(question)


def main(client=None, model=None, argv=None):
    argv = sys.argv[1:] if argv is None else argv
    client, model = client or make_client(), model or default_model()
    kb = KnowledgeBase.from_dir(KB_DIR, embed_client=client)
    q = argv[0] if argv else DEFAULT_Q
    print(f"問題：{q}\n檢索模式：{'hybrid (BM25+dense, RRF)' if kb.dense_enabled else 'BM25'}")
    print("\n================ 一般 RAG（檢索一次）================")
    print(naive_rag(client, model, kb, q))
    print("\n================ Agentic RAG（模型控制檢索）================")
    res = agentic_rag(client, model, kb, q)
    print(f"\n共查詢 {len(res.tool_calls)} 次：", json.dumps([c["arguments"] for c in res.tool_calls], ensure_ascii=False))
    return res


if __name__ == "__main__":
    main()
