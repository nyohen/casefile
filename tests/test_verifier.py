"""The verifier is the heart of the project, so it gets the most tests: one per error class."""
import pytest

from casefile import db
from casefile.claims import Claim
from casefile.verifier import verify_claim

ACCT = "A00001"


@pytest.fixture()
def con(tiny_db):
    c = db.ledger_ro(tiny_db)
    yield c
    c.close()


def codes(con, sentence, tx, ind=()):
    return {e["code"] for e in verify_claim(con, ACCT, Claim(sentence, list(tx), list(ind)))}


def test_correct_claim_passes(con):
    s = "Between 2026-02-01 and 2026-02-02, account A00001 received 3 transfers totalling $3,500.75 from 3 distinct senders."
    assert codes(con, s, [1, 2, 3]) == set()


def test_single_amount_and_txn_ref_pass(con):
    assert codes(con, "A00002 sent $1,000.50 to A00001 on 2026-02-01 (#1).", [1]) == set()


def test_wrong_amount(con):
    assert "amount_mismatch" in codes(con, "A00002 sent $1,000.51 to A00001.", [1])


def test_wrong_total(con):
    assert "amount_mismatch" in codes(con, "These received $3,500.00 in total.", [1, 2, 3])


def test_wrong_date(con):
    assert "date_mismatch" in codes(con, "A00002 sent funds on 2026-02-09.", [1])


def test_date_range_must_span_cited_transfers(con):
    # 2026-02-02 is a real date of a cited transfer, but not the FIRST one
    assert "date_range_mismatch" in codes(con, "Between 2026-02-02 and 2026-02-02, A00001 received 3 transfers.", [1, 2, 3])


def test_unknown_transaction(con):
    assert "txn_not_found" in codes(con, "A00002 sent funds.", [1, 999])


def test_inline_ref_must_be_cited(con):
    assert "txn_ref_not_cited" in codes(con, "See also #4 for the outflow.", [1])


def test_uncited_claim(con):
    assert "uncited" in codes(con, "Something happened.", [])


def test_account_not_in_cited_transfers(con):
    assert "account_mismatch" in codes(con, "A00005 sent funds to A00001.", [1])


def test_count_mismatch(con):
    assert "count_mismatch" in codes(con, "A00001 received 4 transfers from 3 distinct senders.", [1, 2, 3])
    assert "count_mismatch" in codes(con, "A00001 received 3 transfers from 2 distinct senders.", [1, 2, 3])


def test_unknown_number_rejected(con):
    assert "unverified_number" in codes(con, "A00002 sent funds within 14 hours.", [1])


def test_indicator_supported_and_unsupported(con):
    # FIN-04 needs >= 4 sub-threshold transfers; the cited set has only one ($9,500.00)
    assert "indicator_unsupported" in codes(con, "Consistent with FIN-04 (x).", [4, 5], ["FIN-04"])
    assert "indicator_unknown" in codes(con, "Consistent with FIN-99.", [1], ["FIN-99"])


def test_indicator_named_but_not_cited(con):
    assert "indicator_not_cited" in codes(con, "This matches FIN-01.", [1, 2, 3])


def test_fan_in_indicator_needs_ten_senders(con):
    assert "indicator_unsupported" in codes(con, "Matches FIN-01.", [1, 2, 3], ["FIN-01"])


def test_singular_counts_are_checked_like_plurals(con):
    assert codes(con, "A00001 received 1 transfer from 1 distinct sender.", [1]) == set()
    assert "count_mismatch" in codes(con, "A00001 received 2 transfer from 1 distinct sender.", [1])


def test_number_words_are_rejected(con):
    # A real LLM writes "twelve senders", not "12 senders"; words must not slip past the number checks
    assert "unverified_number" in codes(con, "A00001 received transfers from twelve distinct senders.", [1, 2, 3])
    assert "unverified_number" in codes(con, "A00001 received three transfers.", [1, 2, 3])
    assert "unverified_number" in codes(con, "A00001 received a dozen transfers.", [1, 2, 3])
    assert "unverified_number" in codes(con, "A00001 received one transfer.", [1, 2, 3])


def test_ordinary_words_are_not_numbers(con):
    # "one of", "someone", "network" and "often" contain number-like text but are not counts
    assert codes(con, "A00002 is one of the senders to A00001; someone in the network often sent funds.", [1]) == set()


def test_other_range_wordings_must_span_cited_transfers(con):
    # Same rule as "between X and Y": the range must run from the first to the last cited transfer
    for s in ("From 2026-02-02 to 2026-02-02, A00001 received 3 transfers.",
              "A00001 received 3 transfers 2026-02-02 through 2026-02-02.",
              "A00001 received 3 transfers 2026-02-02 until 2026-02-02."):
        assert "date_range_mismatch" in codes(con, s, [1, 2, 3]), s
    assert codes(con, "From 2026-02-01 to 2026-02-02, A00001 received 3 transfers.", [1, 2, 3]) == set()


def test_two_dates_joined_by_and_are_not_a_range(con):
    # "on X and Y" names two transfer dates; only "between X and Y" is a range
    assert codes(con, "A00001 received transfers on 2026-02-01 and 2026-02-02.", [1, 2, 3]) == set()


def test_direction_must_match_a_cited_transfer(con):
    # Transfer #1 is A00002 -> A00001. Saying it went the other way is a wrong fact.
    assert "direction_mismatch" in codes(con, "A00001 sent $1,000.50 to A00002.", [1])
    assert "direction_mismatch" in codes(con, "A00002 received $1,000.50 from A00001.", [1])
    # The right direction, in either wording, passes
    assert codes(con, "A00002 sent $1,000.50 to A00001.", [1]) == set()
    assert codes(con, "A00001 received $1,000.50 from A00002.", [1]) == set()
    assert codes(con, "A00001 transferred $3,000.00 to A00005 on 2026-02-03.", [4]) == set()


def test_whole_dollar_amounts(con):
    # "$3,000" is fine when the transfer is exactly $3,000.00 (#4)...
    assert codes(con, "A00001 sent $3,000 to A00005.", [4]) == set()
    # ...but "$1,000" for a $1,000.50 transfer is rounding, which is a wrong fact (#1)
    assert "amount_mismatch" in codes(con, "A00002 sent $1,000 to A00001.", [1])
    # a malformed amount is still rejected, never quietly accepted
    assert codes(con, "A00002 sent $1,00 to A00001.", [1]) != set()
