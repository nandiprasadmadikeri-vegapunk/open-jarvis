from helpers.rag_bench import DEFAULT_FIXTURE, load


def test_rag_fixture_has_positive_and_abstention_cases():
    memories, queries = load(DEFAULT_FIXTURE)
    ids = {record["id"] for record in memories}
    assert len(memories) >= 10 and len(queries) >= 20
    assert all(set(query.get("expected", [])) <= ids for query in queries)
    assert any(query.get("expect_empty") for query in queries)
    assert any(query.get("expected") for query in queries)
