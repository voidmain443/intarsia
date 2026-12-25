"""Content-based keys and the step cache of the experiment runner."""

from __future__ import annotations

import datetime
import enum
import functools
import hashlib
import os
import pickle
import sys
import tempfile
import types
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from intarsia._version import __version__
from intarsia.core import EventLog, FunctionPiece, OptionError, Piece, PieceFactory, Table

__all__ = ["Cache", "digest", "is_secret", "secrets_of", "shown", "token"]

_SECRETS = frozenset({"salt", "secret", "password", "token", "key"})


def digest(*parts: str) -> str:
    """32 hex digits that identify a sequence of strings."""
    out = hashlib.blake2b(digest_size=16)
    for part in parts:
        data = part.encode("utf-8", "surrogatepass")
        out.update(len(data).to_bytes(8, "big") + data)
    return out.hexdigest()


# ---------------------------------------------------------------------- secrets


def is_secret(name: str) -> bool:
    """Whether an option (``"step.option"`` or ``"option"``) holds a secret by its name."""
    return not _SECRETS.isdisjoint(name.rpartition(".")[2].casefold().split("_"))


def secrets_of(flow: Piece[Any, Any]) -> frozenset[str]:
    """``"step.option"`` for the options that a step declares sensitive or that sound so."""
    found = set()
    for step in flow.steps:
        declared: frozenset[str] = getattr(step, "sensitive", frozenset())
        for option in {*step.params, *step.get_params(defaults=True), *declared}:
            if option in declared or is_secret(option):
                found.add(f"{step.name}.{option}")
    return frozenset(found)


def shown(name: str, value: Any, *, secret: bool | None = None) -> Any:
    """What a result table may show for a parameter: plain values, else a short text."""
    if (is_secret(name) if secret is None else secret) and value is not None:
        return "hash:" + digest("secret", token(value) or repr(value))[:8]
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, str | int | float):
        return value
    text = " ".join(_plain(value).split())
    return text if len(text) <= 60 else text[:59] + "…"


def _plain(value: Any) -> str:
    if isinstance(value, Piece):
        return describe(value)
    if isinstance(value, types.FunctionType | PieceFactory):
        return str(getattr(value, "__name__", value))
    return repr(value)


def describe(flow: Piece[Any, Any]) -> str:
    """``repr`` of a pipeline with secret options hashed."""
    parts = []
    secrets = secrets_of(flow)
    for step in flow.steps:
        options = ", ".join(
            f"{k}={shown(k, v, secret=True)}"
            if f"{step.name}.{k}" in secrets
            else f"{k}={shown(k, v)!r}"
            for k, v in step.params.items()
        )
        parts.append(f"{step.name}({options})")
    return " | ".join(parts)


# ---------------------------------------------------------------------- content tokens


class _Unstable(Exception):
    """The value has no content that could serve as a key."""


def token(value: Any) -> str | None:
    """Text that is equal for equal content, in every process; ``None`` if there is none."""
    try:
        return _token(value)
    except (_Unstable, RecursionError):
        return None


def _token(value: Any) -> str:
    kind = type(value).__qualname__
    if value is None or isinstance(value, bool | int | float | complex | str | bytes):
        return f"{kind}:{value!r}"
    if isinstance(value, EventLog):
        return f"log:{value.fingerprint()}"
    if isinstance(value, enum.Enum):
        return f"enum:{type(value).__module__}.{kind}.{value.name}"
    if isinstance(value, np.generic):
        return f"{value.dtype.str}:{value.item()!r}"
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "O":
            return f"array:{value.shape}:{_token(value.ravel().tolist())}"
        body = hashlib.blake2b(np.ascontiguousarray(value).tobytes(), digest_size=16)
        return f"array:{value.dtype.str}:{value.shape}:{body.hexdigest()}"
    if isinstance(
        value,
        datetime.date
        | datetime.time
        | datetime.timedelta
        | Decimal
        | Fraction
        | range
        | slice
        | Path,
    ):
        return f"{kind}:{value!r}"
    if isinstance(value, Mapping):
        pairs = sorted((_token(k), _token(v)) for k, v in value.items())
        return f"map:{pairs}"
    if isinstance(value, tuple | list):
        return f"{kind}:{[_token(v) for v in value]}"
    if isinstance(value, set | frozenset):
        return f"set:{sorted(_token(v) for v in value)}"
    if isinstance(value, Table):
        return f"table:{[(name, _token(value[name])) for name in value.columns]}"
    if isinstance(value, Piece):
        return f"flow:{[_step_token(step) for step in value.steps]}"
    if isinstance(value, PieceFactory):
        return f"piece:{_function_token(value.__wrapped__)}"  # type: ignore[attr-defined]
    if isinstance(value, functools.partial):
        return f"partial:{_token([value.func, value.args, value.keywords])}"
    if isinstance(value, type):
        return f"class:{value.__module__}.{value.__qualname__}"
    if isinstance(value, types.FunctionType):
        return _function_token(value)
    if isinstance(value, types.BuiltinFunctionType | np.ufunc) and not _bound(value):
        return f"builtin:{getattr(value, '__module__', '')}.{value.__name__}"
    if isinstance(value, types.MethodType):
        return f"method:{_function_token(value.__func__)}:{_token(value.__self__)}"
    if is_dataclass(value):
        content = [(f.name, _token(getattr(value, f.name))) for f in fields(value)]
        return f"data:{type(value).__module__}.{kind}:{content}"
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict) and type(value).__module__.partition(".")[0] == "intarsia":
        return f"{kind}:{_token(to_dict())}"
    raise _Unstable(kind)


def _bound(function: Any) -> bool:
    owner = getattr(function, "__self__", None)
    return owner is not None and not isinstance(owner, types.ModuleType)


def _function_token(function: Any) -> str:
    """Name, code, defaults and closure, so an edited function gets a new key."""
    if not isinstance(function, types.FunctionType):
        return _token(function)
    cells = [cell.cell_contents for cell in function.__closure__ or ()]
    inner = [_token(v) for v in (function.__defaults__, function.__kwdefaults__, cells)]
    name = f"{function.__module__}.{function.__qualname__}"
    return f"function:{name}:{digest(_code_token(function.__code__), *inner)}"


def _code_token(code: types.CodeType) -> str:
    constants = [
        _code_token(c) if isinstance(c, types.CodeType) else _token(None if c is ... else c)
        for c in code.co_consts
    ]
    return digest(code.co_code.hex(), repr(code.co_names), repr(code.co_varnames), *constants)


def _step_token(step: Piece[Any, Any]) -> str:
    if not isinstance(step, FunctionPiece):
        raise _Unstable(type(step).__name__)
    return digest(step.name, _token(step.func), _token(dict(step.params)))


# ---------------------------------------------------------------------- cache


class Cache:
    """Results of pipeline steps, keyed by the content that produced them.

    The key of a step result combines ``log.fingerprint()``, the names, functions and
    parameters of all steps up to it, and the versions of intarsia and Python. Changing a
    function's own code changes the key. Changing something it merely *calls* does not:
    use a new directory (or delete the old one) after such an edit.

    Parameters
    ----------
    directory
        Also keep results on disk, for later runs and for all worker processes. Files are
        pickles, and loading a pickle can run code: only use directories you trust. File
        names are hashes; parameter values are not written.
    max_items
        Results kept in memory (least recently used go first).

    Attributes
    ----------
    hits, misses
        Lookups that did and did not find a result (of this process only).

    Examples
    --------
    >>> from intarsia.experiment import Cache
    >>> cache = Cache()
    >>> cache.put("k", 42)
    >>> cache.get("k"), cache.get("other"), cache.hits, cache.misses
    ((True, 42), (False, None), 1, 1)
    """

    def __init__(
        self, directory: str | os.PathLike[str] | None = None, /, *, max_items: int = 128
    ) -> None:
        if max_items < 0:
            raise OptionError(f"max_items must not be negative, got {max_items!r}")
        self.directory = Path(directory) if directory is not None else None
        self.max_items = max_items
        self.hits = 0
        self.misses = 0
        self._items: OrderedDict[str, Any] = OrderedDict()

    def _file(self, key: str) -> Path:
        assert self.directory is not None
        version = f"{__version__}-py{sys.version_info[0]}.{sys.version_info[1]}"
        return self.directory / f"{digest(version, key)}.pickle"

    def get(self, key: str, /) -> tuple[bool, Any]:
        """Return ``(True, value)``, or ``(False, None)`` if there is no such entry."""
        if key in self._items:
            self._items.move_to_end(key)
            self.hits += 1
            return True, self._items[key]
        if self.directory is not None:
            try:
                value = pickle.loads(self._file(key).read_bytes())
            except FileNotFoundError:
                pass
            except Exception:
                self._file(key).unlink(missing_ok=True)  # damaged: compute it again
            else:
                self._remember(key, value)
                self.hits += 1
                return True, value
        self.misses += 1
        return False, None

    def _remember(self, key: str, value: Any) -> None:
        self._items[key] = value
        self._items.move_to_end(key)
        while len(self._items) > self.max_items:
            self._items.popitem(last=False)

    def put(self, key: str, value: Any, /) -> None:
        """Store a value. One that cannot be pickled stays in memory only."""
        self._remember(key, value)
        if self.directory is None:
            return
        try:
            data = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(dir=self.directory, suffix=".tmp")
        try:
            with os.fdopen(handle, "wb") as file:
                file.write(data)
            os.replace(name, self._file(key))  # atomic, so readers never see half a file
        except BaseException:
            Path(name).unlink(missing_ok=True)
            raise

    def clear(self) -> None:
        """Forget what is in memory. Files on disk stay."""
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)

    def __getstate__(self) -> dict[str, Any]:
        # Workers start with an empty memory; they share results through the directory.
        return {"directory": self.directory, "max_items": self.max_items}

    def __setstate__(self, state: dict[str, Any]) -> None:
        Cache.__init__(self, state["directory"], max_items=state["max_items"])

    def __repr__(self) -> str:
        where = f"{str(self.directory)!r}, " if self.directory is not None else ""
        return f"Cache({where}{len(self)} in memory, {self.hits} hits, {self.misses} misses)"
