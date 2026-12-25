"""Declarative rules: each template on hand-written logs, combination, checking."""

from __future__ import annotations

import math
import pickle
import warnings

import numpy as np
import pytest
from hypothesis import given

import intarsia as ia
from intarsia.conform import rules as r
from intarsia.testing import strategies as ist


def holds(rule: r.Rule, text: str) -> list[bool]:
    """Evaluate on an order-only log; cases come back in the order written."""
    result: list[bool] = rule.holds(ia.EventLog.from_text(text)).tolist()
    return result


# ---------------------------------------------------------------------- ordering templates


def test_always_before() -> None:
    # every "pay" needs a "check" somewhere before it
    rule = r.always_before("pay", "check")
    assert holds(rule, "check pay, pay check, pay, check, check pay pay, pay check pay, x") == [
        True,
        False,
        False,
        True,  # no pay at all: nothing to violate
        True,
        False,  # the first pay has no check before it
        True,
    ]
    assert holds(r.always_before("a", "a"), "a, aa, b") == [False, False, True]


def test_always_after() -> None:
    # every "order" needs a "ship" somewhere after it
    rule = r.always_after("order", "ship")
    assert holds(
        rule, "order ship, ship order, order, ship, order ship order, order order ship"
    ) == [
        True,
        False,
        False,
        True,
        False,  # the last order is never shipped
        True,
    ]


def test_eventually_follows_and_never_follows() -> None:
    follows = r.eventually_follows("a", "c")
    assert holds(follows, "abc, ac, cba, a, c, b, cac, acbca") == [
        True,
        True,
        False,
        False,
        False,
        False,
        True,
        True,
    ]
    never = r.never_follows("a", "c")
    assert holds(never, "abc, ac, cba, a, c, b, cac, acbca") == [
        False,
        False,
        True,
        True,
        True,
        True,
        False,
        False,
    ]
    # an activity following itself needs two occurrences
    assert holds(r.eventually_follows("a", "a"), "a, aa, aba, b") == [False, True, True, False]


def test_directly_follows() -> None:
    rule = r.directly_follows("a", "b")
    assert holds(rule, "ab, acb, ba, cab, a, b, aab") == [
        True,
        False,
        False,
        True,
        False,
        False,
        True,
    ]
    # the pair must be inside one case: a at the end of one and b at the start of the next
    log = ia.EventLog.from_traces(["ca", "bc"])
    assert rule.holds(log).tolist() == [False, False]
    assert holds(r.directly_follows("a", "a"), "aa, aba, a") == [True, False, False]


# ---------------------------------------------------------------------- occurrence templates


def test_never_together() -> None:
    rule = r.never_together("pay", "reject")
    assert holds(rule, "pay, reject, pay reject, reject x pay, x") == [
        True,
        True,
        False,
        False,
        True,
    ]


def test_counting_templates() -> None:
    text = "b, ab, aab, aaab"
    assert holds(r.exactly("a", 2), text) == [False, False, True, False]
    assert holds(r.exactly("a", 0), text) == [True, False, False, False]
    assert holds(r.at_most("a", 1), text) == [True, True, False, False]
    assert holds(r.at_least("a", 2), text) == [False, False, True, True]
    assert holds(r.at_least("a", 0), text) == [True, True, True, True]
    assert holds(r.exactly("zzz", 0), text) == [True] * 4  # unknown: zero occurrences
    with pytest.warns(ia.MissingActivityWarning, match=r"exactly\(zzz, 1\): activity 'zzz'"):
        assert holds(r.exactly("zzz", 1), text) == [False] * 4
    with ia.ignore_missing_activities():
        assert holds(r.at_least("zzz", 1), text) == [False] * 4


def test_starts_with_and_ends_with() -> None:
    text = "abc, bca, cab, a"
    assert holds(r.starts_with("a"), text) == [True, False, False, True]
    assert holds(r.starts_with("a", "c"), text) == [True, False, True, True]
    assert holds(r.ends_with("a"), text) == [False, True, False, True]
    assert holds(r.ends_with("b", "c"), text) == [True, False, True, False]
    with pytest.warns(ia.MissingActivityWarning):
        assert holds(r.starts_with("zzz"), text) == [False] * 4


# ---------------------------------------------------------------------- time and people


def timed(rows: list[tuple[int, str, str, str]]) -> ia.EventLog:
    return ia.EventLog.from_records(
        [{"case_id": c, "activity": a, "timestamp": t, "resource": who} for c, a, t, who in rows]
    )


def test_within() -> None:
    log = timed(
        [
            (1, "order", "2024-01-01 09:00", "ann"),
            (1, "ship", "2024-01-01 10:00", "bob"),
            (2, "order", "2024-01-01 09:00", "ann"),
            (2, "ship", "2024-01-03 09:00", "bob"),  # two days: too late
            (3, "order", "2024-01-01 09:00", "ann"),  # never shipped
            (4, "ship", "2024-01-01 09:00", "bob"),  # no order: nothing to check
            (5, "order", "2024-01-01 09:00", "ann"),
            (5, "ship", "2024-01-01 12:00", "bob"),
            (5, "order", "2024-01-02 09:00", "ann"),  # second order shipped 30 h later
            (5, "ship", "2024-01-03 15:00", "bob"),
            (6, "ship", "2024-01-01 08:00", "bob"),  # shipped before ordering does not count
            (6, "order", "2024-01-01 09:00", "ann"),
            (7, "order", "2024-01-01 09:00", "ann"),
            (7, "order", "2024-01-01 20:00", "ann"),  # both orders served by one shipment
            (7, "ship", "2024-01-02 08:00", "bob"),
        ]
    )
    day = r.within("order", "ship", "1d")
    assert day.holds(log).tolist() == [True, False, False, True, False, False, True]
    assert day.violations(log).tolist() == [2, 3, 5, 6]
    assert r.within("order", "ship", "2d").holds(log).tolist() == [
        True,
        True,
        False,
        True,
        True,
        False,
        True,
    ]
    # exactly on the limit is still within it; numbers are seconds
    assert r.within("order", "ship", 3600).holds(log).tolist()[0] is True
    assert r.within("order", "ship", 3599).holds(log).tolist()[0] is False
    assert r.within("order", "ship", "1h") == r.within("order", "ship", 3600.0)
    assert repr(day) == "within(order, ship, 1d)"
    with pytest.raises(ia.OptionError, match="max_time"):
        r.within("a", "b", -5)
    with pytest.raises(ia.ParseError):
        r.within("a", "b", "soon")


def test_four_eyes() -> None:
    log = timed(
        [
            (1, "request", "2024-01-01 09:00", "ann"),
            (1, "approve", "2024-01-01 10:00", "bob"),
            (2, "request", "2024-01-01 09:00", "ann"),
            (2, "approve", "2024-01-01 10:00", "ann"),  # the same person: violation
            (3, "request", "2024-01-01 09:00", "ann"),
            (3, "approve", "2024-01-01 10:00", "bob"),
            (3, "approve", "2024-01-01 11:00", "ann"),  # one of two approvals is hers
            (4, "request", "2024-01-01 09:00", "ann"),  # no approval at all
            (5, "approve", "2024-01-01 09:00", "bob"),
            (5, "request", "2024-01-01 10:00", "bob"),  # order does not matter
            (6, "request", "2024-01-01 09:00", "bob"),
            (6, "approve", "2024-01-01 10:00", "cy"),
        ]
    )
    rule = r.four_eyes("request", "approve")
    assert rule.holds(log).tolist() == [True, False, False, True, False, True]
    # ann requests in case 1 and approves only in other cases: cases are independent
    assert rule.violations(log).tolist() == [2, 3, 5]
    assert r.four_eyes("approve", "request").holds(log).tolist() == rule.holds(log).tolist()
    # with one activity: it must not be done twice by the same resource
    twice = timed(
        [
            (1, "sign", "2024-01-01 09:00", "ann"),
            (1, "sign", "2024-01-01 10:00", "bob"),
            (2, "sign", "2024-01-01 09:00", "ann"),
            (2, "sign", "2024-01-01 10:00", "ann"),
            (3, "sign", "2024-01-01 09:00", "ann"),
        ]
    )
    assert r.four_eyes("sign", "sign").holds(twice).tolist() == [True, False, True]


def test_order_only_logs_and_missing_roles() -> None:
    log = ia.EventLog.from_text("abc, acb")
    assert not log.has_timestamps
    # every template that needs only the order works on an order-only log
    for rule in (
        r.always_before("c", "a"),
        r.always_after("a", "c"),
        r.eventually_follows("a", "b"),
        r.never_follows("c", "a"),
        r.never_together("a", "b") | r.exactly("b", 1),
        r.exactly("a", 1),
        r.at_most("b", 1),
        r.at_least("c", 1),
        r.starts_with("a"),
    ):
        assert rule.holds(log).tolist() == [True, True], rule
    assert r.directly_follows("a", "b").holds(log).tolist() == [True, False]
    assert r.ends_with("c").holds(log).tolist() == [True, False]
    with pytest.raises(ia.MissingRoleError, match=r"within\(a, b, 1h\).*'timestamp' role"):
        r.within("a", "b", "1h").holds(log)
    with pytest.raises(ia.MissingRoleError, match=r"four_eyes\(a, b\).*'resource' role"):
        r.four_eyes("a", "b").holds(log)
    with pytest.raises(ia.MissingRoleError, match="'resource' role"):
        r.check(log, rules=[r.exactly("a", 1), r.four_eyes("a", "b")])
    with pytest.raises(ia.MissingRoleError, match="'timestamp' role"):
        log | r.check(rules=r.within("a", "b", 60))
    # timestamps but no resources
    stamped = ia.EventLog.from_traces(["ab"], start="2024-01-01")
    assert r.within("a", "b", "1d").holds(stamped).tolist() == [True]
    with pytest.raises(ia.MissingRoleError):
        r.four_eyes("a", "b").holds(stamped)


# ---------------------------------------------------------------------- values


def test_rules_are_plain_values() -> None:
    rule = r.always_before("pay", "check")
    assert repr(rule) == "always_before(pay, check)"
    assert rule == r.always_before("pay", "check")
    assert rule != r.always_before("check", "pay")
    assert rule != r.always_after("pay", "check")
    assert hash(rule) == hash(r.always_before("pay", "check"))
    assert len({rule, r.always_before("pay", "check"), r.exactly("pay", 1)}) == 2
    everything = [
        rule,
        r.always_after("a", "b"),
        r.eventually_follows("a", "b"),
        r.never_follows("a", "b"),
        r.directly_follows("a", "b"),
        r.never_together("a", "b"),
        r.exactly("a", 2),
        r.at_most("a", 2),
        r.at_least("a", 2),
        r.starts_with("a", "b"),
        r.ends_with("a"),
        r.within("a", "b", "90min"),
        r.four_eyes("a", "b"),
        r.exactly("a", 1) & ~r.starts_with("b") | r.ends_with("c"),
    ]
    for one in everything:
        assert pickle.loads(pickle.dumps(one)) == one
        assert isinstance(one, r.Rule)
    assert [repr(x) for x in everything[1:]] == [
        "always_after(a, b)",
        "eventually_follows(a, b)",
        "never_follows(a, b)",
        "directly_follows(a, b)",
        "never_together(a, b)",
        "exactly(a, 2)",
        "at_most(a, 2)",
        "at_least(a, 2)",
        "starts_with(a, b)",
        "ends_with(a)",
        "within(a, b, 1h 30m)",
        "four_eyes(a, b)",
        "((exactly(a, 1) & ~starts_with(b)) | ends_with(c))",
    ]
    assert repr(r.exactly("결재", 1)) == "exactly(결재, 1)"
    with pytest.raises(AttributeError):
        rule.a = "x"  # type: ignore[misc]
    with pytest.raises(ia.PieceError, match="activity label"):
        r.always_before("a", 3)  # type: ignore[arg-type]
    with pytest.raises(ia.OptionError, match="non-negative integer"):
        r.exactly("a", -1)
    with pytest.raises(ia.PieceError, match="non-negative integer"):
        r.at_most("a", 1.5)  # type: ignore[arg-type]
    with pytest.raises(ia.PieceError, match="at least one activity"):
        r.starts_with()


def test_combining_rules() -> None:
    text = "ab, ba, a, b, abab"
    both = r.starts_with("a") & r.ends_with("b")
    assert holds(both, text) == [True, False, False, False, True]
    either = r.starts_with("a") | r.ends_with("b")
    assert holds(either, text) == [True, False, True, True, True]
    assert holds(~both, text) == [False, True, True, True, False]
    assert ~~both == both
    three = r.starts_with("a") & r.ends_with("b") & r.exactly("a", 1)
    assert holds(three, text) == [True, False, False, False, False]
    assert repr(three) == "(starts_with(a) & ends_with(b) & exactly(a, 1))"
    assert r.all_of([r.starts_with("a"), r.ends_with("b")]) == both
    assert r.any_of([r.starts_with("a"), r.ends_with("b")]) == either
    assert holds(r.all_of([]), text) == [True] * 5
    assert holds(r.any_of([]), text) == [False] * 5
    # "if a occurs then b occurs": an implication from the pieces
    implies = ~r.at_least("a", 1) | r.at_least("b", 1)
    assert holds(implies, text) == [True, True, False, True, True]
    with pytest.raises(TypeError):
        both & "nope"  # type: ignore[operator]
    with pytest.raises(TypeError):
        both | 3  # type: ignore[operator]


def test_custom_rule_by_subclassing() -> None:
    class LongCase(r.Rule):
        def holds(self, log: ia.EventLog, /) -> np.ndarray:  # type: ignore[type-arg]
            return log.case_lengths > 2

    log = ia.EventLog.from_text("ab, abc")
    combined = LongCase() & r.starts_with("a")
    assert combined.holds(log).tolist() == [False, True]
    assert r.check(log, rules=[LongCase()]).satisfied.tolist() == [False, True]


# ---------------------------------------------------------------------- check


def test_check_result() -> None:
    log = ia.EventLog.from_traces(
        ["abcd", "acbd", "abd", "abcbd", "bcd"], case_ids=["k1", "k2", "k3", "k4", "k5"]
    )
    rules = [r.starts_with("a"), r.exactly("b", 1), r.always_before("d", "c")]
    result = r.check(log, rules=rules)
    assert result.rules == tuple(rules)
    assert result.mask.shape == (5, 3)
    assert not result.mask.flags.writeable
    assert result.mask.tolist() == [
        [True, True, True],
        [True, True, True],
        [True, True, False],
        [True, False, True],
        [False, True, True],
    ]
    assert result.satisfied.tolist() == [True, True, False, False, False]
    assert result.share_satisfied == pytest.approx(0.4)
    table = result.table()
    assert table.columns == ("rule", "cases", "violations", "share_violating")
    assert table["rule"].tolist() == ["starts_with(a)", "exactly(b, 1)", "always_before(d, c)"]
    assert table["violations"].tolist() == [1, 1, 1]
    assert table["share_violating"].tolist() == pytest.approx([0.2, 0.2, 0.2])
    assert table["cases"].tolist() == [5, 5, 5]
    cases = result.case_table()
    assert cases.columns == (
        "case_id",
        "satisfied",
        "violations",
        "starts_with(a)",
        "exactly(b, 1)",
        "always_before(d, c)",
    )
    assert cases["case_id"].tolist() == ["k1", "k2", "k3", "k4", "k5"]
    assert cases["violations"].tolist() == [0, 0, 1, 1, 1]
    assert result.violating(1).tolist() == ["k4"]
    assert result.violating(rules[2]).tolist() == ["k3"]
    assert repr(result) == "RuleCheck(3 rules · 5 cases · 2 satisfy all (40.0%))"
    again = pickle.loads(pickle.dumps(result))
    assert again.table() == table
    assert again.rules == result.rules


def test_check_as_a_piece_with_one_rule_duplicates_and_bad_input() -> None:
    log = ia.EventLog.from_text("ab, ba")
    single = log | r.check(rules=r.starts_with("a"))
    assert single.mask.tolist() == [[True], [False]]
    step = r.check(rules=[r.starts_with("a")])
    assert step.name == "check"
    assert step.params == {"rules": [r.starts_with("a")]}
    twice = r.check(log, rules=[r.starts_with("a"), r.starts_with("a")])
    assert twice.case_table().columns[-2:] == ("starts_with(a)", "starts_with(a) #2")
    with pytest.raises(ia.PieceError, match="expects rules"):
        r.check(log, rules=["starts_with(a)"])  # type: ignore[list-item]
    none = r.check(log, rules=[])
    assert none.satisfied.tolist() == [True, True]
    assert none.table().n_rows == 0


def test_check_on_an_empty_log() -> None:
    empty = ia.EventLog.from_traces([])
    result = r.check(
        empty, rules=[r.starts_with("a"), r.exactly("a", 1), r.directly_follows("a", "b")]
    )
    assert result.mask.shape == (0, 3)
    assert math.isnan(result.share_satisfied)
    assert result.table()["violations"].tolist() == [0, 0, 0]
    assert result.table()["share_violating"].tolist() == [0.0, 0.0, 0.0]
    assert result.case_table().n_rows == 0
    assert repr(result) == "RuleCheck(3 rules · 0 cases)"


def test_rules_on_the_request_handling_log() -> None:
    log = ia.datasets.request_handling()
    result = r.check(
        log,
        rules=[
            r.starts_with("register request"),
            r.ends_with("pay compensation", "reject request"),
            r.always_before("decide", "check ticket"),
            r.never_together("pay compensation", "reject request"),
            r.at_most("reinitiate request", 1),
            r.four_eyes("decide", "reinitiate request"),
            r.within("register request", "decide", "2d"),
        ],
    )
    assert result.table()["violations"].tolist() == [0, 0, 0, 0, 1, 2, 1]
    assert result.violating(4).tolist() == [5]
    assert result.violating(5).tolist() == [3, 5]
    assert result.violating(6).tolist() == [6]  # registered on Friday, decided on Monday


# ---------------------------------------------------------------------- properties


def naive(rule: r.Rule, trace: tuple[str, ...]) -> bool:
    """Reference semantics, written from the definitions."""
    name, args = repr(rule).split("(")[0], rule._args()
    positions = {a: [i for i, x in enumerate(trace) if x == a] for a in set(trace)}
    if name in ("exactly", "at_most", "at_least"):
        n = len(positions.get(args[0], []))
        return {"exactly": n == args[1], "at_most": n <= args[1], "at_least": n >= args[1]}[name]
    a, b = args
    at_a, at_b = positions.get(a, []), positions.get(b, [])
    if name == "always_before":
        return all(any(j < i for j in at_b) for i in at_a)
    if name == "always_after":
        return all(any(j > i for j in at_b) for i in at_a)
    if name == "eventually_follows":
        return any(j > i for i in at_a for j in at_b)
    if name == "never_follows":
        return not any(j > i for i in at_a for j in at_b)
    if name == "directly_follows":
        return any(i + 1 in at_b for i in at_a)
    assert name == "never_together"
    return not (at_a and at_b)


@given(ist.event_logs(max_cases=8))
def test_templates_agree_with_their_definitions(log: ia.EventLog) -> None:
    traces = log.to_traces()
    warnings.simplefilter(
        "ignore", ia.MissingActivityWarning
    )  # the names are fixed, the log is not
    for a in ("a", "b", "z"):
        for b in ("a", "c"):
            for make in (
                r.always_before,
                r.always_after,
                r.eventually_follows,
                r.never_follows,
                r.directly_follows,
                r.never_together,
            ):
                rule = make(a, b)
                assert rule.holds(log).tolist() == [naive(rule, t) for t in traces], rule
        for n in (0, 1, 2):
            for count in (r.exactly, r.at_most, r.at_least):
                rule = count(a, n)
                assert rule.holds(log).tolist() == [naive(rule, t) for t in traces], rule
    assert r.starts_with("a", "b").holds(log).tolist() == [t[0] in "ab" for t in traces]
    assert r.ends_with("c").holds(log).tolist() == [t[-1] == "c" for t in traces]
    assert (~r.eventually_follows("a", "b")).holds(log).tolist() == r.never_follows("a", "b").holds(
        log
    ).tolist()
