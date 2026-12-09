from policy_pilot.ingest import chunk_markdown
from policy_pilot.retrieval import HashingEmbedder, HybridIndex


def test_chunks_keep_section_paths_and_unique_ids():
    text = "# Title\n\n## A\n\npara one.\n\n## B\n\n### B1\n\npara two."
    chunks = chunk_markdown("doc", text)
    assert [c.section for c in chunks] == ["A", "B > B1"]
    assert [c.id for c in chunks] == ["doc:0", "doc:1"]
    assert all(c.title == "Title" for c in chunks)


def test_long_table_is_split_with_header_repeated():
    rows = "\n".join(f"| row {i} | value {i} |" for i in range(60))
    text = f"# T\n\n## Table\n\n| Name | Value |\n|---|---|\n{rows}"
    chunks = chunk_markdown("t", text, max_chars=300)
    assert len(chunks) > 1
    assert all(c.text.startswith("| Name | Value |") for c in chunks)


def test_hybrid_search_finds_the_right_section(deps):
    tools = deps.toolbox
    assert tools.search_docs("NCB discount after 3 claim-free years", k=3)[0]["id"].startswith("motor_rating_rules")
    assert tools.search_docs("police report number theft", k=3)[0]["doc"] == "claims_fnol"
    assert tools.search_docs("where is GST calculated", k=3)[0]["doc"] == "impl_decisions"


def test_index_save_load_roundtrip(deps, tmp_path):
    index = deps.toolbox.index
    index.save(tmp_path)
    loaded = HybridIndex.load(tmp_path, HashingEmbedder())
    q = "home contents burglary deductible"
    assert [h.chunk.id for h in loaded.search(q)] == [h.chunk.id for h in index.search(q)]
