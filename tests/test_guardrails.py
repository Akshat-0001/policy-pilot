import sqlite3

import pytest

from policy_pilot.guardrails import REFUSAL, UnsafeSQLError, check_grounding, guard_sql

CTX = {
    "rates:1": "| Claim-free years | NCB discount |\n| 3 | 35% |\n| 4 | 45% |",
    "spec:2": "The own damage deductible is INR 2,000 and is compulsory for every policy.",
}


def test_grounded_answer_passes():
    r = check_grounding("After 3 claim-free years the NCB discount is 35%. [rates:1]", CTX)
    assert r.passed and r.citations == ["rates:1"]


def test_wrong_number_fails_even_with_valid_citation():
    r = check_grounding("After 3 claim-free years the NCB discount is 40%. [rates:1]", CTX)
    assert not r.passed
    assert any("40" in i for i in r.issues)


def test_numbers_match_regardless_of_thousands_separator():
    assert check_grounding("The own damage deductible is INR 2000 and compulsory. [spec:2]", CTX).passed


def test_uncited_and_invented_citations_fail():
    assert not check_grounding("The own damage deductible is INR 2,000 for every policy.", CTX).passed
    r = check_grounding("The own damage deductible is INR 2,000 for every policy. [spec:9]", CTX)
    assert not r.passed and "spec:9" in r.issues[0]


def test_unsupported_claim_fails():
    r = check_grounding("Claims are paid by bank transfer within seven working days. [spec:2]", CTX)
    assert not r.passed and "Weak support" in r.issues[0]


def test_initials_do_not_split_a_cited_claim():
    ctx = {"cfg:0": "item=Policy schedule template; status=blocked; owner=P. Das; note=Waiting for legal"}
    r = check_grounding("- item=Policy schedule template; status=blocked; owner=P. Das; note=Waiting for legal. [cfg:0]", ctx)
    assert r.passed, r.issues


def test_refusal_is_accepted():
    r = check_grounding(REFUSAL, CTX)
    assert r.passed and r.refused


@pytest.mark.parametrize("sql", [
    "DROP TABLE products",
    "SELECT * FROM products; DELETE FROM products",
    "SELECT * FROM products -- comment",
    "UPDATE products SET status = 'live'",
    "PRAGMA table_info(products)",
    "",
])
def test_sql_guard_blocks_unsafe_queries(sql):
    with pytest.raises(UnsafeSQLError):
        guard_sql(sql)


def test_sql_guard_allows_reads(deps):
    rows = deps.toolbox.run_config_query(
        "WITH s AS (SELECT * FROM config_items WHERE status = 'blocked') SELECT id, item FROM s"
    )
    assert rows == [{"id": "CFG-122", "item": "Policy schedule template"}]


def test_db_connection_is_read_only_even_without_the_guard(deps):
    with pytest.raises(sqlite3.OperationalError):
        with deps.toolbox.db._connect() as conn:
            conn.execute("DELETE FROM products")


def test_product_config_lookup(deps):
    cfg = deps.toolbox.get_product_config("mpc01")
    assert cfg["found"] and cfg["products"][0]["status"] == "live"
    assert {c["coverage_code"] for c in cfg["coverages"]} >= {"OD", "TPBI"}
    assert deps.toolbox.get_product_config("ZZZ99") == {"product_code": "ZZZ99", "found": False}
