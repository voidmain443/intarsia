"""``Piece``: the composable step abstraction.

Every operation in intarsia follows one calling convention:

    *exactly one positional-only parameter, the subject, and keyword-only options.*

Decorating such a function with :func:`piece` gives it two ways to be called. With a
subject it runs immediately; without one it returns a deferred :class:`Piece` that can be
applied later, composed with ``|`` and introspected.

Examples
--------
>>> import intarsia as ia
>>> @ia.piece
... def keep_longer(log: ia.EventLog, /, *, than: int = 2) -> ia.EventLog:
...     return log.filter_cases(log.case_lengths > than)
>>> @ia.piece
... def count_cases(log: ia.EventLog, /) -> int:
...     return log.n_cases
>>> log = ia.EventLog.from_text("abcd*3, acbd*2, aed")
>>> keep_longer(log, than=3).n_cases  # eager
5
>>> step = keep_longer(than=3)  # deferred
>>> step
keep_longer(than=3)
>>> (log | step).n_cases
5
>>> flow = keep_longer(than=3) | count_cases()
>>> flow
keep_longer(than=3) | count_cases()
>>> log | flow
5
>>> flow.get_params()
{'keep_longer.than': 3}
>>> log | flow.with_params({"keep_longer.than": 1})
6
"""

from __future__ import annotations

import difflib
import functools
import inspect
import types
import typing
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any, Concatenate, Generic, ParamSpec, TypeVar, overload

from intarsia.core._pipe import Pipeable
from intarsia.core.errors import PieceError

__all__ = [
    "REDACTED",
    "FunctionPiece",
    "Piece",
    "PieceFactory",
    "Pipeline",
    "as_piece",
    "piece",
    "pipeline",
]

REDACTED = "***"
"""What stands in for the value of a sensitive option in ``repr`` and redacted parameters."""

T = TypeVar("T")
R = TypeVar("R")
S = TypeVar("S")
P = ParamSpec("P")

_UNSET: Any = object()


def _short_repr(value: Any, limit: int = 60) -> str:
    text = repr(value)
    if "\n" in text or len(text) > limit:
        text = " ".join(text.split())
        if len(text) > limit:
            text = text[: limit - 1] + "…"
    return text


def _article(noun: str) -> str:
    return f"{'an' if noun[:1].lower() in 'aeiou' else 'a'} {noun}"


def _callable_name(func: Callable[..., Any]) -> str:
    if isinstance(func, functools.partial):
        return _callable_name(func.func)
    name = getattr(func, "__name__", None)
    if not isinstance(name, str):
        name = type(func).__name__
    return "lambda" if name == "<lambda>" else name


class _Spec:
    """What a piece needs to know about its function's signature."""

    __slots__ = ("_subject_types", "accepts_any", "defaults", "func", "names", "sensitive")

    def __init__(
        self, func: Callable[..., Any], *, strict: bool, sensitive: Iterable[str] = ()
    ) -> None:
        self.func = func
        self.names: tuple[str, ...] = ()
        self.defaults: dict[str, Any] = {}
        self.accepts_any = False
        if isinstance(sensitive, str):
            sensitive = (sensitive,)
        self.sensitive: frozenset[str] = frozenset(sensitive)
        if not all(isinstance(key, str) for key in self.sensitive):
            raise PieceError(
                f"sensitive must be option names (str), got {sorted(map(repr, self.sensitive))}"
            )
        self._subject_types: tuple[type, ...] | None = _UNSET
        try:
            signature = inspect.signature(func)
        except (TypeError, ValueError):
            if strict:
                raise PieceError(f"cannot inspect the signature of {func!r}") from None
            self.accepts_any = True
            return
        params = list(signature.parameters.values())
        kind = inspect.Parameter
        if strict:
            ok = bool(params) and params[0].kind is kind.POSITIONAL_ONLY
            ok = ok and all(p.kind in (kind.KEYWORD_ONLY, kind.VAR_KEYWORD) for p in params[1:])
            if not ok:
                raise PieceError(
                    f"@piece function {_callable_name(func)}{signature} must take exactly one "
                    "positional-only parameter (the subject) followed by keyword-only "
                    "options, e.g. `def f(log: EventLog, /, *, k: int = 10) -> EventLog`"
                )
        elif not params or params[0].kind not in (
            kind.POSITIONAL_ONLY,
            kind.POSITIONAL_OR_KEYWORD,
            kind.VAR_POSITIONAL,
        ):
            raise PieceError(
                f"{_callable_name(func)}{signature} cannot be used as a piece: it must accept "
                "the subject as its first positional argument"
            )
        rest = params[1:] if params[0].kind is not kind.VAR_POSITIONAL else params
        names = []
        for p in rest:
            if p.kind is kind.VAR_KEYWORD:
                self.accepts_any = True
            elif p.kind in (kind.KEYWORD_ONLY, kind.POSITIONAL_OR_KEYWORD):
                names.append(p.name)
                if p.default is not inspect.Parameter.empty:
                    self.defaults[p.name] = p.default
        self.names = tuple(names)
        unknown = sorted(self.sensitive - set(names))
        if unknown and not self.accepts_any:
            options = ", ".join(names) if names else "none"
            raise PieceError(
                f"sensitive={unknown} names no option of {_callable_name(func)}(); its options "
                f"are: {options}"
            )

    def redact(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """``params`` with the values of sensitive options replaced by ``REDACTED``.

        ``None`` stays ``None``: it says that the option is not set, which is no secret.
        """
        return {
            key: REDACTED if key in self.sensitive and value is not None else value
            for key, value in params.items()
        }

    def check_params(self, params: Mapping[str, Any], name: str) -> None:
        if self.accepts_any:
            return
        for key in params:
            if key not in self.names:
                close = difflib.get_close_matches(key, self.names, n=1)
                hint = f" Did you mean {close[0]!r}?" if close else ""
                options = ", ".join(self.names) if self.names else "none"
                raise PieceError(
                    f"{name}() has no parameter {key!r}.{hint} Available parameters: {options}"
                )

    @property
    def subject_types(self) -> tuple[type, ...] | None:
        """Classes the subject must be an instance of, or ``None`` when unknown."""
        if self._subject_types is _UNSET:
            self._subject_types = self._resolve_subject_types()
        return self._subject_types

    def _resolve_subject_types(self) -> tuple[type, ...] | None:
        func = self.func
        try:
            hints = typing.get_type_hints(func)
            first = next(iter(inspect.signature(func).parameters.values()))
        except Exception:
            return None
        hint = hints.get(first.name)
        if hint is None or first.kind is inspect.Parameter.VAR_POSITIONAL:
            return None
        members = (
            typing.get_args(hint)
            if typing.get_origin(hint) in (typing.Union, types.UnionType)
            else (hint,)
        )
        found: list[type] = []
        for member in members:
            origin = typing.get_origin(member) or member
            if not isinstance(origin, type) or getattr(origin, "_is_protocol", False):
                return None
            found.append(origin)
        if float in found:
            found.append(int)
        if complex in found:
            found.extend((int, float))
        return tuple(found)

    def is_subject(self, value: Any) -> bool:
        """Whether ``value`` can be the subject (``True`` when the subject type is unknown)."""
        expected = self.subject_types
        if expected is None:
            return True
        try:
            return isinstance(value, expected)
        except TypeError:
            return True

    def guess_option(self, value: Any) -> str | None:
        """The option a positional ``value`` was most likely meant for, if that is clear.

        With one option it is that one. Otherwise the options whose annotation (or, for
        lack of one, whose default) accepts the value are the candidates, and the guess
        is the single candidate, or the first declared option when it is among them:
        people pass the leading option positionally.
        """
        if not self.names:
            return None
        if len(self.names) == 1:
            return self.names[0]
        try:
            hints = typing.get_type_hints(self.func)
        except Exception:
            hints = {}
        fitting = []
        exact = []
        for option in self.names:
            hint = hints.get(option)
            if hint is not None:
                members = (
                    typing.get_args(hint)
                    if typing.get_origin(hint) in (typing.Union, types.UnionType)
                    else (hint,)
                )
                classes = tuple(
                    origin
                    for member in members
                    if isinstance(origin := typing.get_origin(member) or member, type)
                )
                declared = classes
                if float in classes:
                    classes += (int,)
                if type(None) in classes and value is not None:
                    classes = tuple(c for c in classes if c is not type(None))
                ok = (
                    bool(classes)
                    and isinstance(value, classes)
                    and not (isinstance(value, bool) and bool not in classes)
                )
            else:
                default = self.defaults.get(option)
                ok = default is not None and type(default) is type(value)
            if ok:
                fitting.append(option)
                if hint is None or type(value) in declared:
                    exact.append(option)
        if len(exact) == 1:  # `k: int` beats `share: float` for the value 5
            return exact[0]
        if len(fitting) == 1 or (fitting and fitting[0] == self.names[0]):
            return fitting[0]
        return None

    def looks_like_an_option(self, value: Any) -> bool:
        """Whether a positional ``value`` that is no subject is an option without its name.

        True for plain values (numbers, strings, containers, dates) when the function
        has options. Another intarsia object in the subject's place is a wrong subject.
        """
        if not self.names or self.is_subject(value) or isinstance(value, Piece | Pipeable):
            return False
        return type(value).__module__ in (
            "builtins",
            "datetime",
            "numpy",
            "pathlib",
        ) and not callable(value)

    def positional_option_error(self, value: Any, name: str, subject: str = "") -> PieceError:
        """The error for an option passed positionally: say so and show the corrected call.

        ``subject`` is the text of the subject in the corrected call (``"log, "``), empty
        for a deferred call.
        """
        option = self.guess_option(value)
        shown = _short_repr(value, 30)
        expected = self.subject_types
        wanted = " or ".join(t.__name__ for t in dict.fromkeys(expected or ()))
        only = f"the subject{f' ({wanted})' if wanted else ''}"
        if option is not None:
            fix = f"write {name}({subject}{option}={shown})"
        elif self.names:
            fix = (
                f"write {name}({subject}<option>={shown}) with one of the options "
                f"{', '.join(self.names)}"
            )
        else:
            fix = f"{name}() has no options"
        return PieceError(
            f"{name}() takes keyword-only options: {fix}. The only positional "
            f"argument is {only}, and {shown} is {_article(type(value).__name__)}."
        )

    def check_subject(self, subject: Any, name: str) -> None:
        expected = self.subject_types
        if expected is None:
            return
        try:
            if isinstance(subject, expected):
                return
        except TypeError:
            return
        wanted = " or ".join(t.__name__ for t in dict.fromkeys(expected))
        got = type(subject).__name__
        hint = ""
        if isinstance(subject, Piece):
            hint = " To chain two pieces, compose them: `first() | second()`."
        elif self.looks_like_an_option(subject):
            hint = f" Options are keyword-only: pass them by name ({', '.join(self.names)})."
        raise PieceError(
            f"{name}() works on {wanted}, but it was applied to {got}. Check the order of the "
            f"steps: the output of each step must be what the next one expects.{hint}"
        )


class Piece(Generic[T, R]):
    """A deferred, composable step: a function from ``T`` to ``R`` with named parameters.

    You rarely construct a piece directly. Call a :func:`piece`-decorated function without
    a subject, wrap any callable with :func:`as_piece`, or combine pieces with ``|`` or
    :func:`pipeline`.

    A piece is immutable. :meth:`with_params` and :meth:`with_name` return new pieces.

    Notes
    -----
    ``subject | piece`` applies the piece and ``piece | piece`` composes, so
    ``log | a() | b()`` reads left to right and equals ``b(a(log))``.

    Examples
    --------
    >>> import intarsia as ia
    >>> @ia.piece
    ... def longest(log: ia.EventLog, /, *, k: int = 1) -> ia.EventLog:
    ...     return log.take_cases(np.argsort(-log.case_lengths, kind="stable")[:k])
    >>> step = longest(k=2)
    >>> isinstance(step, ia.Piece), step.name, step.get_params()
    (True, 'longest', {'longest.k': 2})
    >>> log = ia.EventLog.from_text("abc, ab, a")
    >>> (log | step).to_traces() == step(log).to_traces() == [("a", "b", "c"), ("a", "b")]
    True
    >>> step.with_params(k=1)
    longest(k=1)
    """

    __slots__ = ("__weakref__",)
    __array_ufunc__ = None  # keep NumPy from broadcasting `array | piece`

    # -- interface implemented by FunctionPiece and Pipeline ---------------------

    @property
    def name(self) -> str:
        """Name of the step; the prefix of its keys in :meth:`get_params`."""
        raise NotImplementedError

    @property
    def params(self) -> Mapping[str, Any]:
        """Parameters set explicitly on this piece (read-only)."""
        raise NotImplementedError

    @property
    def steps(self) -> tuple[Piece[Any, Any], ...]:
        """The elementary steps: ``(self,)`` for a single piece."""
        return (self,)

    def __call__(self, subject: T, /) -> R:
        """Apply the piece to ``subject``."""
        raise NotImplementedError

    def get_params(self, *, defaults: bool = False, redact: bool = False) -> dict[str, Any]:
        """Return parameters as a flat dict keyed ``"<step name>.<parameter>"``.

        Parameters
        ----------
        defaults
            Also include parameters left at their default value. Use this to discover
            everything that can be tuned.
        redact
            Replace the values of sensitive options (declared with
            ``@piece(sensitive=...)``) by ``"***"``. Use this whenever parameters are
            logged, displayed or stored next to results. ``None`` values stay ``None``.
        """
        raise NotImplementedError

    def with_params(self, params: Mapping[str, Any] | None = None, /, **kwargs: Any) -> Piece[T, R]:
        """Return a copy with some parameters changed.

        Keys are ``"<step name>.<parameter>"`` as returned by :meth:`get_params`. A bare
        parameter name is accepted when it identifies exactly one step.
        """
        raise NotImplementedError

    def with_name(self, name: str, /) -> Piece[T, R]:
        """Return a copy with a different step name."""
        raise NotImplementedError

    # -- composition --------------------------------------------------------------

    def __or__(self, other: Piece[R, S] | Callable[[R], S]) -> Pipeline[T, S]:
        if isinstance(other, Piece):
            return Pipeline((self, other))
        if callable(other):
            return Pipeline((self, as_piece(other)))
        return NotImplemented

    def __ror__(self, subject: T) -> R:
        return self(subject)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Piece) or type(self) is not type(other):
            return NotImplemented
        try:
            return bool(self._key() == other._key())
        except (TypeError, ValueError):  # parameters without a usable ==, e.g. arrays
            return self is other

    def __hash__(self) -> int:
        return hash((type(self), tuple(step.name for step in self.steps)))

    def _key(self) -> Any:
        raise NotImplementedError


class FunctionPiece(Piece[T, R]):
    """A piece backed by one function plus keyword parameters. See :func:`as_piece`.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.core import FunctionPiece
    >>> step = ia.as_piece(len, name="n_cases")
    >>> isinstance(step, FunctionPiece), step.name, ia.EventLog.from_text("ab, c") | step
    (True, 'n_cases', 2)
    """

    __slots__ = ("_func", "_name", "_origin", "_params", "_spec")

    def __init__(
        self,
        func: Callable[Concatenate[T, ...], R],
        params: Mapping[str, Any] | None = None,
        *,
        name: str | None = None,
        sensitive: Iterable[str] = (),
        _spec: _Spec | None = None,
        _origin: PieceFactory[Any, Any, Any] | None = None,
    ) -> None:
        if not callable(func):
            raise PieceError(f"a piece needs a callable, got {type(func).__name__}")
        self._func = func
        self._spec = _spec if _spec is not None else _Spec(func, strict=False, sensitive=sensitive)
        self._name = _check_name(name) if name is not None else _callable_name(func)
        self._params: dict[str, Any] = dict(params or {})
        self._origin = _origin
        self._spec.check_params(self._params, self._name)

    @property
    def name(self) -> str:
        return self._name

    @property
    def func(self) -> Callable[..., R]:
        """The underlying function."""
        return self._func

    @property
    def params(self) -> Mapping[str, Any]:
        return types.MappingProxyType(self._params)

    @property
    def defaults(self) -> Mapping[str, Any]:
        """Default values of the function's parameters (read-only)."""
        return types.MappingProxyType(self._spec.defaults)

    def __call__(self, subject: T, /) -> R:
        self._spec.check_subject(subject, self._name)
        return self._func(subject, **self._params)

    @property
    def sensitive(self) -> frozenset[str]:
        """Names of the options whose values are masked in ``repr`` and redacted parameters."""
        return self._spec.sensitive

    def get_params(self, *, defaults: bool = False, redact: bool = False) -> dict[str, Any]:
        merged = {**self._spec.defaults, **self._params} if defaults else self._params
        if redact:
            merged = self._spec.redact(merged)
        return {f"{self._name}.{key}": value for key, value in merged.items()}

    def with_params(
        self, params: Mapping[str, Any] | None = None, /, **kwargs: Any
    ) -> FunctionPiece[T, R]:
        prefix = self._name + "."
        updates = {
            (key[len(prefix) :] if key.startswith(prefix) else key): value
            for key, value in {**(params or {}), **kwargs}.items()
        }
        return FunctionPiece(
            self._func,
            {**self._params, **updates},
            name=self._name,
            _spec=self._spec,
            _origin=self._origin,
        )

    def with_name(self, name: str, /) -> FunctionPiece[T, R]:
        return FunctionPiece(
            self._func, self._params, name=name, _spec=self._spec, _origin=self._origin
        )

    def __repr__(self) -> str:
        secret = self._spec.sensitive
        args = ", ".join(
            f"{k}={REDACTED if k in secret and v is not None else _short_repr(v)}"
            for k, v in self._params.items()
        )
        return f"{self._name}({args})"

    def _key(self) -> Any:
        return (self._func, self._name, self._params)

    def __reduce__(self) -> tuple[Any, ...]:
        if self._origin is not None:
            return (_rebuild_piece, (self._origin, dict(self._params), self._name))
        secret = tuple(sorted(self._spec.sensitive))
        return (_rebuild_piece, (self._func, dict(self._params), self._name, secret))


def _rebuild_piece(
    target: Any, params: dict[str, Any], name: str, sensitive: tuple[str, ...] = ()
) -> FunctionPiece[Any, Any]:
    if isinstance(target, PieceFactory):
        return target._make(params, name)
    return FunctionPiece(target, params, name=name, sensitive=sensitive)


def _check_name(name: str) -> str:
    if not name or "." in name or "|" in name:
        raise PieceError(f"a step name must be a non-empty str without '.' or '|', got {name!r}")
    return name


class Pipeline(Piece[T, R]):
    """A sequence of pieces applied left to right; itself a :class:`Piece`.

    Build one with ``a | b`` or :func:`pipeline`. Nested pipelines are flattened. Step
    names are unique inside a pipeline: a repeated name gets the suffix ``_2``, ``_3``...

    Examples
    --------
    >>> import intarsia as ia
    >>> double = ia.as_piece(lambda x, *, by=2: x * by, name="scale")
    >>> flow = ia.pipeline(double, double.with_params(by=10))
    >>> flow
    scale() | scale_2(by=10)
    >>> flow(1), 3 | flow
    (20, 60)
    >>> flow.names, flow["scale_2"].params["by"], len(flow)
    (('scale', 'scale_2'), 10, 2)
    >>> flow.get_params(defaults=True)
    {'scale.by': 2, 'scale_2.by': 10}
    >>> flow.with_params({"scale.by": 5})(1)
    50
    """

    __slots__ = ("_steps",)

    def __init__(self, steps: Iterable[Piece[Any, Any] | Callable[[Any], Any]], /) -> None:
        flat: list[Piece[Any, Any]] = []
        used: set[str] = set()
        for step in steps:
            if not isinstance(step, Piece):
                if not callable(step):
                    raise PieceError(
                        f"a pipeline is made of pieces or callables, got {type(step).__name__}. "
                        "Did you forget the parentheses, e.g. `step()`?"
                    )
                step = as_piece(step)
            for sub in step.steps:
                name = sub.name
                if name in used:
                    base, _, tail = name.rpartition("_")
                    stem = base if base and tail.isdigit() else name
                    k = 2
                    while f"{stem}_{k}" in used:
                        k += 1
                    sub = sub.with_name(f"{stem}_{k}")
                used.add(sub.name)
                flat.append(sub)
        self._steps = tuple(flat)

    @property
    def name(self) -> str:
        return "pipeline"

    @property
    def steps(self) -> tuple[Piece[Any, Any], ...]:
        """The elementary steps, in application order."""
        return self._steps

    @property
    def names(self) -> tuple[str, ...]:
        """The (unique) step names, in application order."""
        return tuple(step.name for step in self._steps)

    @property
    def params(self) -> Mapping[str, Any]:
        return types.MappingProxyType(self.get_params())

    def __len__(self) -> int:
        return len(self._steps)

    def __iter__(self) -> Iterator[Piece[Any, Any]]:
        return iter(self._steps)

    def __getitem__(self, key: int | str) -> Piece[Any, Any]:
        """Return a step by position or by name."""
        if isinstance(key, str):
            for step in self._steps:
                if step.name == key:
                    return step
            raise PieceError(f"no step named {key!r}; steps are {list(self.names)}")
        return self._steps[key]

    def __call__(self, subject: T, /) -> R:
        value: Any = subject
        for step in self._steps:
            value = step(value)
        return value  # type: ignore[no-any-return]

    def get_params(self, *, defaults: bool = False, redact: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for step in self._steps:
            out.update(step.get_params(defaults=defaults, redact=redact))
        return out

    def with_params(
        self, params: Mapping[str, Any] | None = None, /, **kwargs: Any
    ) -> Pipeline[T, R]:
        per_step: dict[str, dict[str, Any]] = {}
        names = self.names
        for key, value in {**(params or {}), **kwargs}.items():
            step_name, dot, param = key.partition(".")
            if not dot or step_name not in names:
                owners = [
                    s.name for s in self._steps if f"{s.name}.{key}" in s.get_params(defaults=True)
                ]
                if len(owners) != 1:
                    known = sorted(self.get_params(defaults=True))
                    problem = "is ambiguous" if owners else "matches no step"
                    raise PieceError(
                        f"parameter key {key!r} {problem} in this pipeline. Use "
                        f"'<step name>.<parameter>'; known keys: {known}"
                    )
                step_name, param = owners[0], key
            per_step.setdefault(step_name, {})[param] = value
        return Pipeline(
            step.with_params(per_step[step.name]) if step.name in per_step else step
            for step in self._steps
        )

    def with_name(self, name: str, /) -> Pipeline[T, R]:
        raise PieceError(
            "a pipeline has no name of its own; rename its steps, e.g. `step.with_name('x')`"
        )

    def __repr__(self) -> str:
        return " | ".join(map(repr, self._steps)) if self._steps else "pipeline()"

    def _key(self) -> Any:
        return self._steps

    def __reduce__(self) -> tuple[Any, ...]:
        return (Pipeline, (self._steps,))


class PieceFactory(Generic[T, P, R]):
    """What :func:`piece` returns: call it with a subject to run, without one to defer.

    Attributes
    ----------
    __wrapped__
        The original function.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.core import PieceFactory
    >>> @ia.piece
    ... def n_events(log: ia.EventLog, /, *, activity: str | None = None) -> int:
    ...     return log.n_events if activity is None else int((log.labels == activity).sum())
    >>> isinstance(n_events, PieceFactory)
    True
    >>> log = ia.EventLog.from_text("abc, ab")
    >>> n_events(log), n_events(log, activity="a"), log | n_events(activity="c")
    (5, 2, 1)
    """

    def __init__(
        self,
        func: Callable[Concatenate[T, P], R],
        /,
        *,
        name: str | None = None,
        sensitive: Iterable[str] = (),
    ) -> None:
        self._spec = _Spec(func, strict=True, sensitive=sensitive)
        self._func = func
        self._name = _check_name(name) if name is not None else _callable_name(func)
        functools.update_wrapper(self, func)

    @property
    def name(self) -> str:
        """Default step name of the pieces this factory creates."""
        return self._name

    @property
    def sensitive(self) -> frozenset[str]:
        """Names of the options whose values are masked in ``repr`` and redacted parameters."""
        return self._spec.sensitive

    @overload
    def __call__(self, subject: T, /, *args: P.args, **kwargs: P.kwargs) -> R: ...
    @overload
    def __call__(self, /, *args: P.args, **kwargs: P.kwargs) -> Piece[T, R]: ...
    def __call__(self, /, *args: Any, **kwargs: Any) -> Any:
        if not args:
            return self._make(kwargs, self._name)
        if len(args) > 1:
            if len(args) == 2 and self._spec.is_subject(args[0]) and self._spec.names:
                raise self._spec.positional_option_error(args[1], self._name, "<subject>, ")
            if len(args) == 2 and self._spec.looks_like_an_option(args[0]):
                raise self._spec.positional_option_error(args[0], self._name)
            raise PieceError(
                f"{self._name}() takes one positional argument (the subject) and keyword-only "
                f"options, but {len(args)} positional arguments were given"
                + (
                    f"; pass the options by name: {', '.join(self._spec.names)}"
                    if self._spec.names
                    else ""
                )
            )
        if self._spec.looks_like_an_option(args[0]) and self._spec.guess_option(args[0]) not in (
            None,
            *kwargs,
        ):
            # Not a subject: an option written without its name, as in `top_variants(5)`.
            raise self._spec.positional_option_error(args[0], self._name)
        self._spec.check_subject(args[0], self._name)
        func: Callable[..., R] = self._func
        return func(args[0], **kwargs)

    def _make(self, params: Mapping[str, Any], name: str) -> FunctionPiece[T, R]:
        return FunctionPiece(self._func, params, name=name, _spec=self._spec, _origin=self)

    def __repr__(self) -> str:
        return f"<piece {self._name}{inspect.signature(self._func)}>"

    def __reduce__(self) -> str:
        # Pickle by reference: the module attribute *is* this factory.
        return str(self.__qualname__)  # type: ignore[attr-defined]


@overload
def piece(func: Callable[Concatenate[T, P], R], /) -> PieceFactory[T, P, R]: ...
@overload
def piece(
    *, name: str | None = None, sensitive: Iterable[str] = ()
) -> Callable[[Callable[Concatenate[T, P], R]], PieceFactory[T, P, R]]: ...
def piece(func: Any = None, /, *, name: str | None = None, sensitive: Iterable[str] = ()) -> Any:
    """Turn a function into a piece: eager with a subject, deferred without.

    The function must follow the intarsia calling convention: one positional-only subject,
    then keyword-only options.

    Parameters
    ----------
    func
        The function to decorate.
    name
        Step name used in ``repr`` and parameter keys; defaults to the function name.
    sensitive
        Names of options that hold secrets (a salt, a key, a token). Their values are
        shown as ``***`` in the ``repr`` / ``str`` of pieces and pipelines and by
        ``get_params(redact=True)``. Nothing else changes: ``params``, plain
        ``get_params()``, ``with_params``, equality, pickling and execution use the
        real values, so a pickled piece still contains the secret.

    Returns
    -------
    PieceFactory
        A callable. ``f(subject, **options)`` runs the function and returns its result;
        ``f(**options)`` returns a :class:`Piece`.

    Raises
    ------
    PieceError
        If the function does not follow the calling convention.

    Examples
    --------
    >>> import intarsia as ia
    >>> @ia.piece
    ... def first_cases(log: ia.EventLog, /, *, n: int = 2) -> ia.EventLog:
    ...     return log.head(n)
    >>> log = ia.EventLog.from_text("abc*4")
    >>> first_cases(log, n=1).n_cases, (log | first_cases()).n_cases
    (1, 2)
    >>> first_cases(n=1).with_params(n=3).params["n"]
    3
    >>> first_cases(nn=1)
    Traceback (most recent call last):
        ...
    intarsia.core.errors.PieceError: first_cases() has no parameter 'nn'. Did you mean 'n'? \
Available parameters: n

    An option that must not leak into logs or reports:

    >>> @ia.piece(sensitive=("salt",))
    ... def tag(log: ia.EventLog, /, *, salt: str | None = None, digits: int = 8) -> str:
    ...     return f"{log.n_cases}:{salt}"[:digits]
    >>> step = tag(salt="s3cret", digits=4)
    >>> step
    tag(salt=***, digits=4)
    >>> step.get_params(redact=True), step.get_params()["tag.salt"]
    ({'tag.salt': '***', 'tag.digits': 4}, 's3cret')
    >>> log | step
    '4:s3'
    """
    if func is None:
        return lambda f: PieceFactory(f, name=name, sensitive=sensitive)
    return PieceFactory(func, name=name, sensitive=sensitive)


def as_piece(
    func: Callable[Concatenate[T, ...], R], /, *, name: str | None = None, **params: Any
) -> Piece[T, R]:
    """Wrap any callable (a lambda, a method, a third-party function) as a piece.

    Parameters
    ----------
    func
        Callable taking the subject as its first positional argument.
    name
        Step name; defaults to the callable's name (``"lambda"`` for lambdas).
    **params
        Keyword arguments bound to the call, visible in ``piece.params``.

    Examples
    --------
    >>> import intarsia as ia
    >>> n_events = ia.as_piece(lambda log: log.n_events, name="n_events")
    >>> ia.EventLog.from_text("abc*2") | n_events
    6
    >>> ia.as_piece(sorted, reverse=True)([2, 3, 1])
    [3, 2, 1]
    """
    if isinstance(func, Piece):
        out: Piece[T, R] = func
        if params:
            out = out.with_params(params)
        return out.with_name(name) if name is not None else out
    if isinstance(func, PieceFactory):
        made: FunctionPiece[T, R] = func._make(params, name or func.name)
        return made
    return FunctionPiece(func, params, name=name)


def pipeline(*pieces: Piece[Any, Any] | Callable[[Any], Any]) -> Pipeline[Any, Any]:
    """Compose pieces (or plain callables) left to right into a :class:`Pipeline`.

    ``pipeline(a, b, c)`` equals ``a | b | c``.

    Examples
    --------
    >>> import intarsia as ia
    >>> flow = ia.pipeline(ia.as_piece(len), ia.as_piece(lambda n: n + 1, name="inc"))
    >>> flow, flow("abc")
    (len() | inc(), 4)
    """
    return Pipeline(pieces)
