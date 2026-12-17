import json
from pathlib import Path

from agentlab.memory import MemoryStore
from agentlab.rag import BM25, KnowledgeBase, chunk_markdown, rrf, tokenize

KB = Path(__file__).resolve().parent.parent / "labs" / "data" / "kb"


def test_tokenize_handles_chinese_and_latin():
    toks = tokenize("AX-200 耳機退貨")
    assert "ax-200" in toks and "耳機" in toks and "退貨" in toks


def test_bm25_ranks_relevant_doc_first():
    bm = BM25(["今天天氣很好", "耳機拆封後不能退貨", "鍵盤保固兩年"])
    scores = bm.scores("耳機 退貨")
    assert scores.index(max(scores)) == 1


def test_rrf_merges_rankings():
    assert rrf([[1, 2, 3], [3, 1, 2]])[0] == 1


def test_chunking_keeps_heading_context():
    chunks = chunk_markdown("doc", "# A\n" + "字" * 1200, max_chars=500, overlap=100)
    assert len(chunks) == 3 and all(c.heading == "A" for c in chunks)
    assert chunks[0].indexed_text.startswith("doc / A")


def test_kb_search_finds_product_category():
    kb = KnowledgeBase.from_dir(KB)
    top = kb.search("AX-200 類別", k=2)
    assert top[0].doc == "products" and "AX-200" in top[0].heading
    tools = kb.as_tools()
    hits = json.loads(tools.execute("search_knowledge_base", {"query": "個人衛生 拆封 退貨 v1"}))
    assert any(h["doc"] == "return_policy" for h in hits)


def test_memory_upsert_by_key_never_drops_other_items(tmp_path):
    store = MemoryStore(tmp_path / "mem.json")
    store.upsert("subscription_netflix", "Netflix 月費 22.99 美元")
    store.upsert("subscription_disney", "Disney+ 月費 19.99 美元")
    store.upsert("subscription_netflix", "Netflix 改成基本方案 9.99 美元")
    reloaded = MemoryStore(tmp_path / "mem.json")
    assert len(reloaded.items) == 2
    assert "9.99" in reloaded.items["subscription_netflix"].content
    log = (tmp_path / "mem.log.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["op"] for line in log] == ["add", "add", "update"]


def test_memory_tools_and_render(tmp_path):
    store = MemoryStore(tmp_path / "mem.json")
    tools = store.as_tools()
    tools.execute("save_memory", {"key": "father_doctor", "content": "張醫生是心臟科", "person": "父親", "relationship": "father"})
    tools.execute("save_memory", {"key": "diet", "content": "使用者吃素"})
    hits = json.loads(tools.execute("recall_memory", {"query": "心臟科 醫生"}))
    assert hits[0]["key"] == "father_doctor"
    assert "(about 父親, user's father)" in store.render()
    tools.execute("forget_memory", {"key": "diet"})
    assert "diet" not in store.items
