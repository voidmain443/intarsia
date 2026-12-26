"""Piece: eager and deferred calls, composition, introspection, pickling."""

from __future__ import annotations

import pickle
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

import intarsia as ia
from intarsia.core import FunctionPiece, PieceFactory


@ia.piece
def top_variants(log: ia.EventLog, /, *, k: int = 10) -> ia.EventLog:
    """Keep the cases of the ``k`` most frequent variants."""
    return log.filter_cases(log.variant_index < k)


@ia.piece
def n_cases(log: ia.EventLog, /) -> int:
    return log.n_cases


@ia.piece(name="dfg")
def discover_dfg(log: ia.EventLog, /, *, durations: bool = True) -> ia.DFG:
    return ia.DFG.from_log(log)


@ia.piece
def scale(x: float, /, *, by: float = 2.0, **extra: object) -> float:
    return x * by


@ia.piece
def total(values: np.ndarray | list[int], /) -> int:
    return int(np.sum(values))


def plain_double(x: int) -> int:
    return 2 * x


@pytest.fixture
def log() -> ia.EventLog:
    return ia.EventLog.from_text("abcd*3, acbd*2, aed")


def test_eager_and_deferred(log: ia.EventLog) -> None:
    assert top_variants(log, k=1).n_cases == 3
    assert top_variants(log).n_cases == 6
    step = top_variants(k=2)
    assert isinstance(step, ia.Piece)
    assert step(log).n_cases == 5
    assert (log | step).n_cases == 5
    assert log | top_variants(k=1) | n_cases() == 3
    assert (log | top_variants(k=1) | discover_dfg()).n_edges == 3


def test_piece_metadata(log: ia.EventLog) -> None:
    step = top_variants(k=3)
    assert (step.name, dict(step.params), repr(step)) == (
        "top_variants",
        {"k": 3},
        "top_variants(k=3)",
    )
    assert isinstance(step, FunctionPiece)
    assert dict(step.defaults) == {"k": 10}
    assert step.steps == (step,)
    assert step.get_params() == {"top_variants.k": 3}
    assert top_variants().get_params() == {}
    assert top_variants().get_params(defaults=True) == {"top_variants.k": 10}
    assert repr(top_variants()) == "top_variants()"
    assert discover_dfg().name == "dfg"
    with pytest.raises(TypeError):
        step.params["k"] = 5  # type: ignore[index]
    assert isinstance(top_variants, PieceFactory)
    assert top_variants.__name__ == "top_variants"
    assert top_variants.__doc__ is not None
    assert top_variants.__doc__.startswith("Keep the cases")
    assert top_variants.__wrapped__(log, k=1).n_cases == 3  # type: ignore[attr-defined]
    assert repr(top_variants).startswith("<piece top_variants(log:")


def test_with_params_and_with_name(log: ia.EventLog) -> None:
    step = top_variants(k=3)
    other = step.with_params(k=5)
    assert (step.params["k"], other.params["k"]) == (3, 5)
    assert step.with_params({"top_variants.k": 1}).params["k"] == 1
    assert step.with_params({"k": 1})(log).n_cases == 3
    renamed = step.with_name("keep")
    assert (renamed.name, repr(renamed), renamed.get_params()) == (
        "keep",
        "keep(k=3)",
        {"keep.k": 3},
    )
    assert renamed.with_params({"keep.k": 7}).params["k"] == 7
    assert step.name == "top_variants"
    for bad in ("", "a.b", "a|b"):
        with pytest.raises(ia.PieceError, match="step name"):
            step.with_name(bad)


def test_unknown_parameters_fail_early_with_a_hint() -> None:
    with pytest.raises(
        ia.PieceError, match=r"no parameter 'kk'. Did you mean 'k'\? Available parameters: k"
    ):
        top_variants(kk=3)  # type: ignore[call-arg]
    with pytest.raises(ia.PieceError, match="no parameter 'zzz'"):
        top_variants(k=1).with_params(zzz=1)
    with pytest.raises(ia.PieceError, match="no parameter 'other.k'"):
        top_variants(k=1).with_params({"other.k": 1})
    with pytest.raises(ia.PieceError, match="Available parameters: none"):
        n_cases(x=1)  # type: ignore[call-arg]
    assert scale(anything=1, by=3.0).params == {"anything": 1, "by": 3.0}  # **kwargs accepted


def test_calling_convention_is_enforced_at_decoration() -> None:
    for bad in (
        lambda log, k=1: log,
        lambda log, /, k=1: log,
        lambda *, k=1: k,
        lambda: None,
        lambda a, b, /: a,
    ):
        with pytest.raises(ia.PieceError, match="positional-only"):
            ia.piece(bad)
    assert ia.piece(lambda x, /: x)(3) == 3
    with pytest.raises(ia.PieceError, match="one positional argument"):
        top_variants(1, 2, 3)  # type: ignore[call-overload]


def test_wrong_subject_type_gives_a_helpful_error(log: ia.EventLog) -> None:
    with pytest.raises(
        ia.PieceError, match=r"top_variants\(\) works on EventLog, but it was applied to Table"
    ):
        log.variants() | top_variants(k=1)
    with pytest.raises(ia.PieceError, match="applied to int"):
        top_variants(3, k=1)  # type: ignore[call-overload]
    with pytest.raises(ia.PieceError, match="order of the steps"):
        log | n_cases() | top_variants()
    with pytest.raises(ia.PieceError, match="compose them"):
        top_variants(top_variants())  # type: ignore[call-overload]
    assert scale(2) == 4.0  # an int is fine where a float is expected
    assert total([1, 2]) == total(np.array([1, 2])) == 3  # unions
    with pytest.raises(ia.PieceError, match="ndarray or list"):
        total("12")  # type: ignore[call-overload]


def test_numpy_does_not_hijack_the_pipe_operator() -> None:
    assert np.array([1, 2, 3]) | total() == 6
    assert {"a": 1} | ia.as_piece(len) == 1
    assert {1, 2} | ia.as_piece(len) == 2
    table = ia.Table({"x": [1, 2]})
    assert table | ia.as_piece(len) == 2


def test_pipeline_composition(log: ia.EventLog) -> None:
    flow = top_variants(k=3) | discover_dfg()
    assert isinstance(flow, ia.Pipeline)
    assert isinstance(flow, ia.Piece)
    assert repr(flow) == "top_variants(k=3) | dfg()"
    assert flow.names == ("top_variants", "dfg")
    assert len(flow) == 2
    assert [s.name for s in flow] == ["top_variants", "dfg"]
    assert [s.name for s in flow.steps] == ["top_variants", "dfg"]
    assert flow[0].name == flow["top_variants"].name == "top_variants"
    assert isinstance(flow(log), ia.DFG)
    assert isinstance(log | flow, ia.DFG)
    assert flow.get_params() == {"top_variants.k": 3}
    assert dict(flow.params) == {"top_variants.k": 3}
    assert flow.get_params(defaults=True) == {"top_variants.k": 3, "dfg.durations": True}
    with pytest.raises(ia.PieceError, match="no step named"):
        flow["nope"]
    assert flow.name == "pipeline"
    with pytest.raises(ia.PieceError):
        flow.with_name("x")


def test_pipeline_with_params(log: ia.EventLog) -> None:
    flow = top_variants(k=3) | n_cases()
    assert flow(log) == 6
    changed = flow.with_params({"top_variants.k": 1})
    assert (changed(log), flow(log)) == (3, 6)
    assert flow.with_params(k=2)(log) == 5  # a bare name that identifies one step
    assert repr(changed) == "top_variants(k=1) | n_cases()"
    with pytest.raises(ia.PieceError, match="matches no step"):
        flow.with_params({"nope.k": 1})
    with pytest.raises(ia.PieceError, match="matches no step"):
        flow.with_params(zzz=1)
    twice = top_variants(k=3) | top_variants(k=2)
    with pytest.raises(ia.PieceError, match="is ambiguous"):
        twice.with_params(k=1)
    with pytest.raises(ia.PieceError, match="no parameter 'nope'"):
        flow.with_params({"top_variants.nope": 1})


def test_step_names_are_unique_in_a_pipeline(log: ia.EventLog) -> None:
    flow = top_variants(k=3) | top_variants(k=2) | top_variants(k=1)
    assert flow.names == ("top_variants", "top_variants_2", "top_variants_3")
    assert repr(flow) == "top_variants(k=3) | top_variants_2(k=2) | top_variants_3(k=1)"
    assert flow.get_params() == {"top_variants.k": 3, "top_variants_2.k": 2, "top_variants_3.k": 1}
    assert flow(log).n_cases == 3
    assert flow.with_params({"top_variants_3.k": 3})(log).n_cases == 5
    nested = flow | (top_variants(k=9) | top_variants(k=8))
    assert nested.names[-2:] == ("top_variants_4", "top_variants_5")
    assert len(nested) == 5  # flattened
    named = top_variants(k=1).with_name("first") | top_variants(k=2)
    assert named.names == ("first", "top_variants")


def test_pipeline_function_and_associativity(log: ia.EventLog) -> None:
    a, b, c = top_variants(k=2), top_variants(k=1), n_cases()
    left, right, flat = (a | b) | c, a | (b | c), ia.pipeline(a, b, c)
    assert repr(left) == repr(right) == repr(flat)
    assert left(log) == right(log) == flat(log) == c(b(a(log))) == 3
    assert ia.pipeline()(5) == 5
    assert repr(ia.pipeline()) == "pipeline()"
    with pytest.raises(ia.PieceError, match="forget the parentheses"):
        ia.pipeline(a, 3)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        a | 3  # type: ignore[operator]


def test_as_piece_wraps_any_callable(log: ia.EventLog) -> None:
    count = ia.as_piece(lambda lg: lg.n_events)
    assert (count.name, repr(count), log | count) == ("lambda", "lambda()", 23)
    named = ia.as_piece(lambda lg, *, k: lg.n_events * k, name="times", k=2)
    assert (repr(named), log | named, named.get_params()) == ("times(k=2)", 46, {"times.k": 2})
    assert ia.as_piece(len)("abc") == 3
    assert ia.as_piece(sorted, reverse=True)([1, 3, 2]) == [3, 2, 1]
    assert ia.as_piece(plain_double).name == "plain_double"
    flow = top_variants(k=1) | (lambda lg: lg.n_cases) | plain_double  # callables auto-wrap
    assert (flow(log), flow.names) == (6, ("top_variants", "lambda", "plain_double"))
    assert ia.as_piece(top_variants, k=1, name="tv").get_params() == {"tv.k": 1}
    assert ia.as_piece(top_variants(k=1), name="again").name == "again"
    assert ia.as_piece(top_variants(k=1), k=2).params["k"] == 2
    with pytest.raises(ia.PieceError, match="no parameter 'nope'"):
        ia.as_piece(plain_double, nope=1)
    with pytest.raises(ia.PieceError):
        ia.as_piece(3)  # type: ignore[arg-type]
    with pytest.raises(ia.PieceError, match="first positional argument"):
        ia.as_piece(lambda *, k: k)


def test_equality_and_hash() -> None:
    assert top_variants(k=3) == top_variants(k=3)
    assert top_variants(k=3) != top_variants(k=4)
    assert top_variants(k=3) != top_variants(k=3).with_name("x")
    assert (top_variants(k=3) | n_cases()) == (top_variants(k=3) | n_cases())
    assert len({top_variants(k=3), top_variants(k=3)}) == 1
    array_piece = scale(extra=np.arange(3))
    assert array_piece == array_piece  # parameters without a usable == fall back to identity
    assert "…" in repr(scale(extra=np.arange(1000)))


def test_pickle_roundtrip(log: ia.EventLog) -> None:
    step = top_variants(k=2).with_name("keep")
    clone = pickle.loads(pickle.dumps(step))
    assert (clone.name, dict(clone.params), clone(log).n_cases) == ("keep", {"k": 2}, 5)
    assert clone == step
    flow = pickle.loads(pickle.dumps(top_variants(k=1) | n_cases() | ia.as_piece(plain_double)))
    assert (repr(flow), flow(log)) == ("top_variants(k=1) | n_cases() | plain_double()", 6)
    assert pickle.loads(pickle.dumps(top_variants)) is top_variants
    with pytest.raises((pickle.PicklingError, AttributeError)):
        pickle.dumps(ia.as_piece(lambda x: x))


@pytest.mark.slow
def test_caller_side_typing_under_mypy_strict(tmp_path: Path) -> None:
    pytest.importorskip("mypy")
    source = textwrap.dedent(
        """
        import intarsia as ia
        from typing import assert_type

        @ia.piece
        def top(log: ia.EventLog, /, *, k: int = 10) -> ia.EventLog:
            return log

        @ia.piece
        def table(log: ia.EventLog, /) -> ia.Table:
            return log.variants()

        log = ia.EventLog.from_text("abc")
        assert_type(top(log, k=3), ia.EventLog)
        assert_type(top(k=3), ia.Piece[ia.EventLog, ia.EventLog])
        assert_type(log | top(k=3), ia.EventLog)
        assert_type(top(k=3) | table(), ia.Pipeline[ia.EventLog, ia.Table])
        assert_type(log | top(k=3) | table(), ia.Table)
        assert_type(top(k=3).with_params(k=5), ia.Piece[ia.EventLog, ia.EventLog])
        top(k="x")  # E: wrong option type
        top(log, kk=3)  # E: unknown option
        table() | top()  # E: output of table is not an EventLog... (see below)
        """
    )
    path = tmp_path / "probe.py"
    path.write_text(source, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "mypy", "--strict", str(path)],
        capture_output=True,
        text=True,
        encoding="locale",
        check=False,
    )
    errors = [line for line in result.stdout.splitlines() if ": error:" in line]
    # Not split at the first colon: a path on Windows starts with "C:".
    flagged = {int(line.partition(": error:")[0].rpartition(":")[2]) for line in errors}
    lines = source.splitlines()
    expected = {i + 1 for i, line in enumerate(lines) if "# E:" in line}
    assert flagged == expected, result.stdout


# ---------------------------------------------------------------------- sensitive options


@ia.piece(sensitive=("salt",))
def pseudonymize(log: ia.EventLog, /, *, salt: str | None = None, length: int = 8) -> str:
    """Stand-in for a piece with a secret option."""
    return f"{log.n_cases}/{salt}/{length}"


@ia.piece(name="sign", sensitive=["key", "token"])
def _sign(text: str, /, *, key: bytes = b"default-key", token: str = "", note: str = "") -> str:
    return f"{text}|{key!r}|{token}|{note}"


def test_sensitive_options_are_masked_in_repr() -> None:
    step = pseudonymize(salt="s3cret", length=4)
    assert repr(step) == str(step) == "pseudonymize(salt=***, length=4)"
    assert "s3cret" not in repr(step)
    assert repr(pseudonymize(length=4)) == "pseudonymize(length=4)"
    assert repr(pseudonymize(salt=None)) == "pseudonymize(salt=None)"  # "not set" is no secret
    flow = pseudonymize(salt="s3cret") | _sign(key=b"k", note="hello") | pseudonymize.__wrapped__
    assert repr(flow).startswith("pseudonymize(salt=***) | sign(key=***, note='hello') | ")
    assert "s3cret" not in repr(flow)
    assert "b'k'" not in f"{flow}"
    assert repr(step.with_name("anon")) == "anon(salt=***, length=4)"
    assert repr(step.with_params(salt="other")) == "pseudonymize(salt=***, length=4)"
    assert pseudonymize.sensitive == step.sensitive == frozenset({"salt"})
    assert _sign.sensitive == frozenset({"key", "token"})
    assert ia.as_piece(len).steps[0].sensitive == frozenset()  # type: ignore[attr-defined]
    assert ia.core.REDACTED == "***"


def test_get_params_redacts_only_on_request() -> None:
    step = pseudonymize(salt="s3cret")
    assert step.get_params() == {"pseudonymize.salt": "s3cret"}
    assert step.get_params(redact=True) == {"pseudonymize.salt": "***"}
    assert step.get_params(defaults=True, redact=True) == {
        "pseudonymize.salt": "***",
        "pseudonymize.length": 8,
    }
    assert pseudonymize().get_params(defaults=True, redact=True) == {
        "pseudonymize.salt": None,
        "pseudonymize.length": 8,
    }
    assert dict(step.params) == {"salt": "s3cret"}
    signer = _sign(note="n")
    assert signer.get_params(defaults=True, redact=True) == {
        "sign.key": "***",  # a default can be a secret too
        "sign.token": "***",
        "sign.note": "n",
    }
    assert signer.get_params(defaults=True)["sign.key"] == b"default-key"
    flow = step | signer
    assert flow.get_params() == {"pseudonymize.salt": "s3cret", "sign.note": "n"}
    assert flow.get_params(redact=True) == {"pseudonymize.salt": "***", "sign.note": "n"}
    assert flow.get_params(defaults=True, redact=True)["sign.token"] == "***"
    assert dict(flow.params) == flow.get_params()
    twice = pseudonymize(salt="a") | pseudonymize(salt="b")
    assert twice.get_params(redact=True) == {
        "pseudonymize.salt": "***",
        "pseudonymize_2.salt": "***",
    }
    assert repr(twice) == "pseudonymize(salt=***) | pseudonymize_2(salt=***)"


def test_sensitive_options_do_not_change_behavior() -> None:
    log = ia.EventLog.from_text("ab*3")
    step = pseudonymize(salt="s3cret", length=4)
    assert step(log) == (log | step) == pseudonymize(log, salt="s3cret", length=4) == "3/s3cret/4"
    assert step.with_params(salt="pepper")(log) == "3/pepper/4"
    assert step.with_params({"pseudonymize.salt": "x"}).params["salt"] == "x"
    assert step == pseudonymize(salt="s3cret", length=4)
    assert step != pseudonymize(salt="other", length=4)
    clone = pickle.loads(pickle.dumps(step))
    assert clone == step
    assert clone.params["salt"] == "s3cret"  # pickles keep the real value
    assert repr(clone) == repr(step)
    flow = pickle.loads(pickle.dumps(step | _sign(key=b"k")))
    assert flow(log) == "3/s3cret/4|b'k'||"
    assert flow.get_params(redact=True) == {
        "pseudonymize.salt": "***",
        "pseudonymize.length": 4,
        "sign.key": "***",
    }
    assert (flow.with_params({"sign.key": b"z"}) | len)(log) == len("3/s3cret/4|b'z'||")


def test_sensitive_on_plain_callables_and_validation() -> None:
    wrapped = ia.core.FunctionPiece(
        _plain_secret, {"password": "hunter2", "n": 1}, sensitive="password"
    )
    assert repr(wrapped) == "_plain_secret(password=***, n=1)"
    assert wrapped(3) == "3:hunter2:1"
    clone = pickle.loads(pickle.dumps(wrapped))
    assert repr(clone) == repr(wrapped)
    assert clone.get_params(redact=True) == {"_plain_secret.password": "***", "_plain_secret.n": 1}
    assert clone(3) == "3:hunter2:1"
    with pytest.raises(
        ia.PieceError, match=r"sensitive=\['slat'\] names no option of f\(\); its options are: salt"
    ):

        @ia.piece(sensitive=("slat",))
        def f(x: int, /, *, salt: str = "") -> int:
            return x

    with pytest.raises(ia.PieceError, match="option names"):
        ia.piece(sensitive=(1,))(lambda x, /: x)  # type: ignore[arg-type]

    @ia.piece(sensitive="anything")  # a bare str is one name; **kwargs accepts any option
    def g(x: int, /, **options: object) -> int:
        return x

    assert repr(g(anything="secret", other=1)) == "g(anything=***, other=1)"


def _plain_secret(x: int, *, password: str = "", n: int = 0) -> str:
    return f"{x}:{password}:{n}"


# ---------------------------------------------------------------------- options given positionally


@ia.piece
def shape(
    log: ia.EventLog,
    /,
    *,
    name: str = "x",
    k: int = 1,
    share: float | None = None,
    deep: bool = False,
) -> int:
    return k


def test_a_positional_option_in_a_deferred_call_names_the_keyword() -> None:
    with pytest.raises(ia.PieceError) as caught:
        top_variants(5)  # type: ignore[call-overload]
    assert str(caught.value) == (
        "top_variants() takes keyword-only options: write top_variants(k=5). The only "
        "positional argument is the subject (EventLog), and 5 is an int."
    )
    assert "order of the steps" not in str(caught.value)
    for value, fix in [
        (5, "shape(k=5)"),  # the option of exactly that type
        ("s", "shape(name='s')"),
        (0.5, "shape(share=0.5)"),
        (True, "shape(deep=True)"),
    ]:
        with pytest.raises(ia.PieceError, match="takes keyword-only options: write ") as caught:
            shape(value)  # type: ignore[call-overload]
        assert f"write {fix}." in str(caught.value), str(caught.value)


def test_a_value_that_fits_no_single_option_is_a_wrong_subject_with_a_hint() -> None:
    with pytest.raises(ia.PieceError) as caught:
        shape([1])  # type: ignore[call-overload]
    assert str(caught.value).startswith("shape() works on EventLog, but it was applied to list.")
    assert str(caught.value).endswith(
        "Options are keyword-only: pass them by name (name, k, share, deep)."
    )
    with pytest.raises(
        ia.PieceError, match=r"write shape\(<subject>, <option>=\[1\]\) with one of"
    ):
        shape(ia.EventLog.from_text("a"), [1])  # type: ignore[call-overload]


def test_a_positional_option_after_the_subject_names_the_keyword(log: ia.EventLog) -> None:
    with pytest.raises(ia.PieceError, match=r"write top_variants\(<subject>, k=5\)\."):
        top_variants(log, 5)  # type: ignore[call-overload]
    with pytest.raises(
        ia.PieceError, match=r"3 positional arguments were given; pass the options by name: k"
    ):
        top_variants(log, 5, 6)  # type: ignore[call-overload]
    with pytest.raises(ia.PieceError, match=r"write top_variants\(k=5\)"):
        top_variants(5, 6)  # type: ignore[call-overload]


def test_a_wrong_subject_is_still_reported_as_a_wrong_subject(log: ia.EventLog) -> None:
    with pytest.raises(ia.PieceError, match="works on EventLog, but it was applied to Table"):
        top_variants(log.variants())  # type: ignore[call-overload]
    with pytest.raises(ia.PieceError, match="applied to DFG"):
        top_variants(ia.DFG.from_log(log))  # type: ignore[call-overload]
    with pytest.raises(ia.PieceError, match="applied to int"):
        top_variants(3, k=1)  # the option is given by name, so 3 was meant as the subject  # type: ignore[call-overload]
    with pytest.raises(ia.PieceError, match="applied to int"):
        n_cases(5)  # no options to confuse it with  # type: ignore[call-overload]
    with pytest.raises(ia.PieceError, match="applied to int"):
        top_variants(k=2)(5)  # applying a deferred piece: nothing positional is an option


# ---------------------------------------------------------------------- subject | callable


def test_subjects_pipe_into_any_callable(log: ia.EventLog) -> None:
    assert (log | len) == log.n_cases
    assert (log | (lambda lg: lg.n_events)) == log.n_events
    assert (log | ia.DFG.from_log) == ia.DFG.from_log(log)
    assert (log | top_variants) == top_variants(log)  # a piece factory without parentheses
    assert (log | top_variants(k=1) | len) == top_variants(log, k=1).n_cases
    assert (log | top_variants(k=1) | ia.DFG.from_log | (lambda dfg: dfg.n_cases)) == top_variants(
        log, k=1
    ).n_cases
    table = log.variants()
    assert (table | len) == table.n_rows
    assert (table | (lambda t: t.columns)) == table.columns
    dfg = ia.DFG.from_log(log)
    assert (dfg | (lambda d: d.n_edges)) == dfg.n_edges
    tree = ia.seq("a", ia.xor("b", "c"))
    assert (tree | str) == str(tree)
    assert (ia.PetriNet(places=["p"]) | repr).startswith("PetriNet(")
    assert (ia.HeuristicsNet() | type) is ia.HeuristicsNet
    for subject in (log, table, dfg, tree):
        assert isinstance(subject, ia.core.Pipeable)
        with pytest.raises(TypeError, match=r"unsupported operand type\(s\) for \|"):
            subject | 3  # type: ignore[operator]
        with pytest.raises(TypeError):
            subject | "text"  # type: ignore[operator]


def test_piping_matches_what_a_pipeline_does(log: ia.EventLog) -> None:
    flow = top_variants(k=2) | len
    assert (log | flow) == (log | top_variants(k=2) | len) == flow(log)
    with pytest.raises(ia.PieceError, match="works on EventLog, but it was applied to Table"):
        log.variants() | top_variants(k=1)
    assert (np.arange(3) | ia.as_piece(len)) == 3  # other subjects still go through the piece
    with pytest.raises(TypeError):
        np.arange(3) | log  # NumPy does not broadcast over a subject
