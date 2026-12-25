"""Writers as pipeline steps: ``log | write_csv("out.csv")`` (internal)."""

from __future__ import annotations

import functools
import inspect
import os
from collections.abc import Callable
from typing import Any, Concatenate, Generic, ParamSpec, TypeVar, overload

from intarsia.core import FunctionPiece, Piece, PieceError
from intarsia.io._files import PathLike

__all__ = ["Writer", "writer"]

T = TypeVar("T")
P = ParamSpec("P")


class _Step(Generic[T]):
    """What a deferred writer runs: write the subject, then hand it on."""

    def __init__(self, owner: Writer[T, Any], func: Callable[..., None]) -> None:
        self._owner = owner
        functools.update_wrapper(self, func)
        signature = inspect.signature(func)
        self.__signature__ = signature.replace(  # a step has one subject and named options
            parameters=[
                p.replace(kind=p.KEYWORD_ONLY) if p.name == "path" else p
                for p in signature.parameters.values()
            ],
            return_annotation=signature.empty,
        )

    def __call__(self, subject: T, /, *, path: PathLike, **options: Any) -> T:
        self._owner(subject, path, **options)
        return subject

    def __reduce__(self) -> tuple[Any, ...]:
        return (getattr, (self._owner, "step"))


class Writer(Generic[T, P]):
    """A function that writes a subject to a path, usable at once or as a step.

    ``write(subject, path, **options)`` writes now and returns ``None``. Without a subject,
    ``write(path, **options)`` returns a :class:`~intarsia.core.Piece` that writes whatever
    reaches it and passes it on unchanged. ``path`` may be named in both forms.
    """

    def __init__(self, func: Callable[Concatenate[T, PathLike, P], None], module: str) -> None:
        self._func: Callable[..., None] = func
        functools.update_wrapper(self, func)
        self.__module__ = module  # where pickle finds this object
        self.step = _Step(self, func)

    @overload
    def __call__(  # type: ignore[overload-overlap]
        self, subject: T, path: PathLike, /, *args: P.args, **options: P.kwargs
    ) -> None: ...
    @overload
    def __call__(  # type: ignore[overload-overlap]
        self, path: PathLike, /, *args: P.args, **options: P.kwargs
    ) -> Piece[T, Any]: ...
    @overload
    def __call__(self, subject: T, /, *, path: PathLike, **options: Any) -> None: ...
    @overload
    def __call__(self, /, *, path: PathLike, **options: Any) -> Piece[T, Any]: ...
    def __call__(self, /, *args: Any, **options: Any) -> Any:
        name = self._func.__name__
        if len(args) == 1 and "path" in options:
            return self._func(args[0], options.pop("path"), **options)
        if len(args) > 1:
            return self._func(*args, **options)
        if args and isinstance(args[0], str | os.PathLike):
            options = {"path": args[0], **options}
        elif args or "path" not in options:
            raise PieceError(
                f"{name}() needs a path. Write now with {name}(subject, path), or as a step of a "
                f"pipeline with subject | {name}(path); all other options are keyword only"
            )
        path = options["path"]
        if not isinstance(path, str | os.PathLike):
            raise PieceError(f"{name}() needs a path, got {type(path).__name__}")
        return FunctionPiece(self.step, options, name=name)

    def __repr__(self) -> str:
        return f"<writer {self._func.__name__}{inspect.signature(self._func)}>"

    def __reduce__(self) -> str:
        return self._func.__name__


@overload
def writer(func: Callable[Concatenate[T, PathLike, P], None], /) -> Writer[T, P]: ...
@overload
def writer(
    func: Callable[Concatenate[T, PathLike, P], None], /, *, module: str
) -> Writer[T, P]: ...
def writer(func: Any, /, *, module: str | None = None) -> Any:
    """Make a ``(subject, path, /, *, options)`` function usable as a pipeline step too.

    ``module`` names the module that holds the result, if it is not the one of ``func``.
    """
    return Writer(func, module or func.__module__)
