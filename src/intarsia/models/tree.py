"""``ProcessTree``: an immutable, block-structured process model."""

from __future__ import annotations

import enum
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, TypeAlias, TypeVar

from intarsia.core.errors import ModelError, ParseError, PieceError, SearchBudgetError
from intarsia.core.options import option_error
from intarsia.models._plot import Plottable

__all__ = ["LanguageBudgetError", "Operator", "ProcessTree", "loop", "par", "seq", "tau", "xor"]


class LanguageBudgetError(SearchBudgetError, ModelError):
    """Enumerating the language of a process tree exceeded the ``limit`` it was given.

    A :class:`~intarsia.core.SearchBudgetError`: raise ``limit``, lower ``max_loops`` or use a
    smaller tree. It is a :class:`~intarsia.core.ModelError` as well, which is what
    :meth:`ProcessTree.language` raised for this before the budget error existed, so
    ``except ModelError`` keeps working.
    """


class Operator(enum.Enum):
    """The operators of a process tree; the value is the symbol used in the text form.

    Examples
    --------
    >>> import intarsia as ia
    >>> [op.value for op in ia.Operator]
    ['->', 'X', '+', '*']
    >>> ia.seq("a", ia.xor("b", "c")).operator is ia.Operator.SEQUENCE
    True
    """

    SEQUENCE = "->"
    XOR = "X"
    PARALLEL = "+"
    LOOP = "*"

    def __repr__(self) -> str:
        return f"Operator.{self.name}"


_SYMBOLS: dict[str, Operator] = {
    "->": Operator.SEQUENCE,
    "→": Operator.SEQUENCE,
    "seq": Operator.SEQUENCE,
    "X": Operator.XOR,
    "x": Operator.XOR,
    "×": Operator.XOR,
    "xor": Operator.XOR,
    "+": Operator.PARALLEL,
    "∧": Operator.PARALLEL,
    "and": Operator.PARALLEL,
    "par": Operator.PARALLEL,
    "*": Operator.LOOP,
    "↺": Operator.LOOP,
    "loop": Operator.LOOP,
}

Trace_: TypeAlias = tuple[str, ...]
TreeLike: TypeAlias = "ProcessTree | str"
_X = TypeVar("_X")


class _TooLarge(Exception):
    pass


class _TooMuchWork(Exception):
    pass


@dataclass(frozen=True, slots=True, eq=False)
class ProcessTree(Plottable):
    """A process tree: a recursive, immutable, hashable description of a process.

    A node is one of

    * an **activity leaf** (``label`` set),
    * a silent leaf **tau** (neither ``label`` nor ``operator``),
    * an **operator node** with children:

      ======================  ======  ==================================================
      operator                symbol  meaning
      ======================  ======  ==================================================
      ``Operator.SEQUENCE``   ``->``  children one after another
      ``Operator.XOR``        ``X``   exactly one child
      ``Operator.PARALLEL``   ``+``   all children, interleaved in any order
      ``Operator.LOOP``       ``*``   first child (the body), then any number of times:
                                      one of the remaining children (a redo part)
                                      followed by the body again
      ======================  ======  ==================================================

    Build trees with :func:`seq`, :func:`xor`, :func:`par`, :func:`loop` and :func:`tau`
    (plain strings become activity leaves) or parse the text form with :meth:`parse`.

    Examples
    --------
    >>> import intarsia as ia
    >>> tree = ia.seq("a", ia.xor("b", "c"), ia.loop("d", ia.tau()))
    >>> print(tree)
    ->('a', X('b', 'c'), *('d', tau))
    >>> tree == ia.ProcessTree.parse("->('a', X('b', 'c'), *('d', tau))")
    True
    >>> tree.size, tree.depth, tree.activities
    (8, 2, ('a', 'b', 'c', 'd'))
    >>> sorted(tree.language(max_loops=1))
    [('a', 'b', 'd'), ('a', 'b', 'd', 'd'), ('a', 'c', 'd'), ('a', 'c', 'd', 'd')]

    Notes
    -----
    No method recurses, so trees may be nested arbitrarily deep (far beyond Python's
    recursion limit). A node caches its hash when it is built, which makes hashing O(1)
    and lets ``==`` reject most unequal trees without looking at their children.
    """

    operator: Operator | None = None
    label: str | None = None
    children: tuple[ProcessTree, ...] = ()
    _hash: int = field(default=0, init=False, repr=False, compare=False)

    _plot_function: ClassVar[str] = "process_tree"

    def __post_init__(self) -> None:
        if not isinstance(self.children, tuple):
            object.__setattr__(self, "children", tuple(self.children))
        self._validate()
        self._seal()

    def _seal(self) -> None:
        """Cache the structural hash; the children carry theirs already."""
        key = (self.operator, self.label, tuple(child._hash for child in self.children))
        object.__setattr__(self, "_hash", hash(key))

    def _validate(self) -> None:
        if self.operator is None:
            if self.children:
                raise ModelError("a leaf cannot have children")
            if self.label is not None and not isinstance(self.label, str):
                raise ModelError(f"an activity label must be str, got {self.label!r}")
            return
        if not isinstance(self.operator, Operator):
            raise ModelError(f"operator must be an Operator, got {self.operator!r}")
        if self.label is not None:
            raise ModelError("an operator node cannot have a label")
        if any(not isinstance(child, ProcessTree) for child in self.children):
            raise ModelError("children must be ProcessTree objects")
        if self.operator is Operator.LOOP and len(self.children) < 2:
            raise ModelError(
                "a loop needs a body and at least one redo part; use loop(body, tau()) for a "
                "plain repetition"
            )
        if not self.children:
            raise ModelError(f"operator {self.operator.value} needs at least one child")

    # ------------------------------------------------------------------ construction

    @classmethod
    def leaf(cls, label: str, /) -> ProcessTree:
        """Return an activity leaf."""
        return cls(label=label)

    @classmethod
    def tau(cls) -> ProcessTree:
        """Return a silent leaf."""
        return cls()

    @classmethod
    def parse(cls, text: str, /) -> ProcessTree:
        """Parse the text form produced by ``str(tree)``.

        Grammar::

            tree     := leaf | operator "(" tree ("," tree)* ")"
            leaf     := "tau" | "τ" | quoted label ('a' or "a", backslash escapes)
            operator := "->" | "X" | "+" | "*"
                        (also accepted: → × ∧ ↺ and the words seq xor par and loop)

        Raises
        ------
        ParseError
            If the text is not a valid tree.

        Examples
        --------
        >>> import intarsia as ia
        >>> ia.ProcessTree.parse("seq('a', and('b', 'c'))")
        ProcessTree(->('a', +('b', 'c')))
        """
        parser = _Parser(text)
        tree = parser.tree()
        assert tree is not None
        parser.skip()
        if parser.pos != len(text):
            parser.fail("unexpected text after the tree")
        return tree

    # ------------------------------------------------------------------ structure

    @property
    def is_leaf(self) -> bool:
        """Whether the node is a leaf (activity or tau)."""
        return self.operator is None

    @property
    def is_tau(self) -> bool:
        """Whether the node is a silent leaf."""
        return self.operator is None and self.label is None

    def walk(self) -> Iterator[ProcessTree]:
        """Iterate over all nodes in pre-order (a node before its children)."""
        stack = [self]
        while stack:
            node = stack.pop()
            yield node
            stack.extend(reversed(node.children))

    def leaves(self) -> Iterator[ProcessTree]:
        """Iterate over the leaves from left to right."""
        return (node for node in self.walk() if node.operator is None)

    @property
    def size(self) -> int:
        """Number of nodes."""
        return sum(1 for _ in self.walk())

    @property
    def depth(self) -> int:
        """Number of edges on the longest path from this node to a leaf (a leaf has 0)."""
        deepest = 0
        stack = [(self, 0)]
        while stack:
            node, level = stack.pop()
            if node.children:
                stack.extend((child, level + 1) for child in node.children)
            elif level > deepest:
                deepest = level
        return deepest

    def _fold(
        self,
        leaf: Callable[[ProcessTree], _X],
        inner: Callable[[ProcessTree, list[_X]], _X],
    ) -> _X:
        """Evaluate the tree bottom-up without recursion.

        ``leaf(node)`` gives the value of a leaf and ``inner(node, values)`` the value of
        an operator node from the values of its children, in order.
        """
        done: list[_X] = []
        for node in reversed(list(self.walk())):  # every node after all its descendants
            if node.operator is None:
                done.append(leaf(node))
            else:
                k = len(node.children)
                values = done[: -k - 1 : -1]  # the last k, leftmost child first
                del done[-k:]
                done.append(inner(node, values))
        return done[0]

    @property
    def activities(self) -> tuple[str, ...]:
        """Distinct activity labels in the tree, sorted."""
        return tuple(sorted({n.label for n in self.walk() if n.label is not None}))

    def map_labels(self, mapping: Mapping[str, str] | Callable[[str], str], /) -> ProcessTree:
        """Return a tree with activity labels renamed by a mapping or a function."""

        def leaf(node: ProcessTree) -> ProcessTree:
            if node.label is None:
                return node
            new = (
                mapping.get(node.label, node.label)
                if isinstance(mapping, Mapping)
                else mapping(node.label)
            )
            return ProcessTree(label=new)

        def inner(node: ProcessTree, children: list[ProcessTree]) -> ProcessTree:
            return ProcessTree(node.operator, None, tuple(children))

        return self._fold(leaf, inner)

    # ------------------------------------------------------------------ semantics

    def language(self, *, max_loops: int = 1, limit: int | None = 100_000) -> frozenset[Trace_]:
        """Enumerate the traces the tree can produce.

        Parameters
        ----------
        max_loops
            How many times each loop may take a redo part (``0`` executes just the body).
            With unbounded loops the language would be infinite.
        limit
            Safety bound on the size of any intermediate set of traces; ``None`` disables
            it. Parallel blocks grow factorially. With a limit, the memory used to
            interleave very long parallel branches is bounded as well.

        Returns
        -------
        frozenset
            The set of traces, each a tuple of activity labels. The empty trace ``()`` is a
            member if the tree can finish without a visible activity.

        Raises
        ------
        SearchBudgetError
            If more than ``limit`` traces would be produced, or the tree is too large to
            enumerate at all. The error is a :class:`LanguageBudgetError`, which is also
            a :class:`~intarsia.core.ModelError`.

        Examples
        --------
        >>> import intarsia as ia
        >>> sorted(ia.par("a", ia.seq("b", "c")).language())
        [('a', 'b', 'c'), ('b', 'a', 'c'), ('b', 'c', 'a')]
        >>> sorted(ia.loop("a", "b").language(max_loops=2))
        [('a',), ('a', 'b', 'a'), ('a', 'b', 'a', 'b', 'a')]
        """
        if max_loops < 0:
            raise option_error("max_loops", max_loops, "at least 0", where="language()")
        try:

            def leaf(node: ProcessTree) -> set[Trace_]:
                return {()} if node.label is None else {(node.label,)}

            def inner(node: ProcessTree, parts: list[set[Trace_]]) -> set[Trace_]:
                return _combine(node, parts, max_loops, limit)

            return frozenset(self._fold(leaf, inner))
        except _TooLarge:
            raise LanguageBudgetError(
                f"the language of this tree has more than {limit:,} traces (max_loops="
                f"{max_loops}); lower max_loops or raise limit"
            ) from None
        except (_TooMuchWork, RecursionError, MemoryError):
            raise LanguageBudgetError(
                f"this tree ({self.size:,} nodes, depth {self.depth:,}) is too large to "
                "enumerate its language: interleaving its parallel branches needs too "
                "much memory. Lower max_loops, or pass limit=None to try regardless"
            ) from None

    # ------------------------------------------------------------------ exports

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict; inverse of :meth:`from_dict`.

        The dict is nested like the tree. Python's ``json`` module recurses, so it cannot
        write a dict nested thousands of levels deep: for such trees store ``str(tree)``
        and read it back with :meth:`parse`.
        """

        def leaf(node: ProcessTree) -> dict[str, Any]:
            return {"tau": True} if node.label is None else {"activity": node.label}

        def inner(node: ProcessTree, children: list[dict[str, Any]]) -> dict[str, Any]:
            assert node.operator is not None
            return {"operator": node.operator.value, "children": children}

        return self._fold(leaf, inner)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], /) -> ProcessTree:
        """Rebuild a tree from :meth:`to_dict` output."""
        order: list[Mapping[str, Any]] = []
        stack = [data]
        while stack:  # pre-order, so that reversed(order) visits children before parents
            item = stack.pop()
            order.append(item)
            if "operator" in item:
                if item["operator"] not in _SYMBOLS:
                    raise ModelError(f"unknown process tree operator {item['operator']!r}")
                stack.extend(reversed(item["children"]))
            elif "activity" not in item and not item.get("tau"):
                raise ModelError(f"not a process tree node: {dict(item)!r}")
        done: list[ProcessTree] = []
        for item in reversed(order):
            if "operator" in item:
                k = len(item["children"])
                children = tuple(done[: -k - 1 : -1]) if k else ()
                if k:
                    del done[-k:]
                done.append(cls(_SYMBOLS[item["operator"]], None, children))
            elif "activity" in item:
                done.append(cls(label=item["activity"]))
            else:
                done.append(cls())
        return done[0]

    def __str__(self) -> str:
        out: list[str] = []
        stack: list[ProcessTree | str] = [self]
        while stack:
            item = stack.pop()
            if isinstance(item, str):
                out.append(item)
            elif item.operator is not None:
                out.append(item.operator.value + "(")
                parts: list[ProcessTree | str] = []
                for child in item.children:
                    if parts:
                        parts.append(", ")
                    parts.append(child)
                parts.append(")")
                stack.extend(reversed(parts))
            elif item.label is None:
                out.append("tau")
            else:
                out.append("'" + item.label.replace("\\", "\\\\").replace("'", "\\'") + "'")
        return "".join(out)

    def __repr__(self) -> str:
        return f"ProcessTree({self})"

    # ------------------------------------------------------------------ identity

    def __eq__(self, other: object) -> bool:
        if other.__class__ is not self.__class__:
            return NotImplemented
        assert isinstance(other, ProcessTree)
        stack = [(self, other)]
        while stack:
            a, b = stack.pop()
            if a is b:
                continue
            if (
                a._hash != b._hash
                or a.operator is not b.operator
                or a.label != b.label
                or len(a.children) != len(b.children)
            ):
                return False
            stack.extend(zip(a.children, b.children, strict=True))
        return True

    def __hash__(self) -> int:
        return self._hash

    def __copy__(self) -> ProcessTree:
        return self  # immutable

    def __deepcopy__(self, memo: dict[int, Any]) -> ProcessTree:
        return self  # immutable all the way down

    def _flat(self) -> list[Any]:
        """Pre-order list of nodes: a label or ``None`` per leaf, ``(symbol, n)`` per operator."""
        return [
            node.label if node.operator is None else (node.operator.value, len(node.children))
            for node in self.walk()
        ]

    def __reduce__(self) -> tuple[Any, ...]:
        # A flat encoding: pickling the nested tuples would recurse once per level.
        return (_from_flat, (self._flat(),))

    def __setstate__(self, state: Sequence[Any]) -> None:
        # Only reached by pickles written before trees were pickled flat.
        for name, value in zip(("operator", "label", "children"), state, strict=False):
            object.__setattr__(self, name, value)
        self._seal()


def _from_flat(flat: Sequence[Any]) -> ProcessTree:
    """Inverse of ``ProcessTree._flat``."""
    done: list[ProcessTree] = []
    for entry in reversed(flat):
        if isinstance(entry, tuple):
            symbol, k = entry
            children = tuple(done[: -k - 1 : -1]) if k else ()
            if k:
                del done[-k:]
            done.append(ProcessTree(_SYMBOLS[symbol], None, children))
        else:
            done.append(ProcessTree(label=entry))
    return done[0]


def _tree(value: TreeLike) -> ProcessTree:
    if isinstance(value, ProcessTree):
        return value
    if isinstance(value, str):
        return ProcessTree(label=value)
    raise ModelError(f"expected a ProcessTree or an activity label (str), got {value!r}")


def seq(*children: TreeLike) -> ProcessTree:
    """Sequence ``->``: the children run one after another. Strings become leaves.

    Examples
    --------
    >>> import intarsia as ia
    >>> tree = ia.seq("a", ia.xor("b", "c"))
    >>> tree, sorted(tree.language())
    (ProcessTree(->('a', X('b', 'c'))), [('a', 'b'), ('a', 'c')])
    """
    return ProcessTree(Operator.SEQUENCE, None, tuple(map(_tree, children)))


def xor(*children: TreeLike) -> ProcessTree:
    """Exclusive choice ``X``: exactly one child runs. Strings become leaves.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.xor("a", "b"), sorted(ia.xor("a", "b").language())
    (ProcessTree(X('a', 'b')), [('a',), ('b',)])
    """
    return ProcessTree(Operator.XOR, None, tuple(map(_tree, children)))


def par(*children: TreeLike) -> ProcessTree:
    """Parallel ``+``: all children run, interleaved arbitrarily. Strings become leaves.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.par("a", "b"), sorted(ia.par("a", "b").language())
    (ProcessTree(+('a', 'b')), [('a', 'b'), ('b', 'a')])
    """
    return ProcessTree(Operator.PARALLEL, None, tuple(map(_tree, children)))


def loop(body: TreeLike, /, *redo: TreeLike) -> ProcessTree:
    """Loop ``*``: ``body``, then repeatedly (one of ``redo``, then ``body``).

    Without redo parts the redo is silent, i.e. ``loop("a")`` is ``*('a', tau)``.

    Examples
    --------
    >>> import intarsia as ia
    >>> ia.loop("a", "b"), sorted(ia.loop("a", "b").language(max_loops=1))
    (ProcessTree(*('a', 'b')), [('a',), ('a', 'b', 'a')])
    """
    parts = redo or (ProcessTree(),)
    return ProcessTree(Operator.LOOP, None, (_tree(body), *map(_tree, parts)))


def tau() -> ProcessTree:
    """The silent leaf: a step that leaves no event.

    Examples
    --------
    An optional step is a choice between the step and ``tau()``:

    >>> import intarsia as ia
    >>> ia.tau(), sorted(ia.seq("a", ia.xor("b", ia.tau())).language())
    (ProcessTree(tau), [('a',), ('a', 'b')])
    """
    return ProcessTree()


# ---------------------------------------------------------------------- language


def _check(traces: set[Trace_], limit: int | None) -> set[Trace_]:
    if limit is not None and len(traces) > limit:
        raise _TooLarge
    return traces


def _concat(left: set[Trace_], right: set[Trace_], limit: int | None) -> set[Trace_]:
    if limit is not None and len(left) * len(right) > 4 * limit:
        raise _TooLarge
    return _check({a + b for a in left for b in right}, limit)


def _shuffle(
    a: Trace_,
    b: Trace_,
    cache: dict[tuple[Trace_, Trace_], set[Trace_]],
    limit: int | None = None,
    budget: list[int] | None = None,
) -> set[Trace_]:
    """All interleavings of two traces that keep the order inside each.

    Iterative (long traces would exhaust the recursion limit) with a cache of suffix
    pairs shared across calls. Raises ``_TooLarge`` as soon as a set passes ``limit``.
    The cache holds the interleavings of every pair of suffixes, which for long traces is
    far more than the result: ``budget[0]``, the number of trace elements the cache may
    still take, guards the memory and raises ``_TooMuchWork`` when it is used up.
    """

    def known(x: Trace_, y: Trace_) -> set[Trace_] | None:
        if not x:
            return {y}
        if not y:
            return {x}
        return cache.get((x, y))

    stack = [(a, b)]
    while stack:
        x, y = stack[-1]
        if known(x, y) is not None:
            stack.pop()
            continue
        first, second = known(x[1:], y), known(x, y[1:])
        if first is None:
            stack.append((x[1:], y))
        if second is None:
            stack.append((x, y[1:]))
        if first is not None and second is not None:
            found = {x[:1] + rest for rest in first}
            found |= {y[:1] + rest for rest in second}
            cache[x, y] = _check(found, limit)
            if budget is not None:
                budget[0] -= len(found) * (len(x) + len(y))
                if budget[0] < 0:
                    raise _TooMuchWork
            stack.pop()
    result = known(a, b)
    assert result is not None
    return result


def _combine(
    tree: ProcessTree, parts: list[set[Trace_]], max_loops: int, limit: int | None
) -> set[Trace_]:
    """The language of an operator node from the languages of its children."""
    if tree.operator is Operator.XOR:
        return _check(set().union(*parts), limit)
    if tree.operator is Operator.SEQUENCE:
        result = parts[0]
        for part in parts[1:]:
            result = _concat(result, part, limit)
        return result
    if tree.operator is Operator.PARALLEL:
        result = parts[0]
        cache: dict[tuple[Trace_, Trace_], set[Trace_]] = {}
        budget = None if limit is None else [64 * max(limit, 10_000)]
        for part in parts[1:]:
            merged: set[Trace_] = set()
            for a in result:
                for b in part:
                    merged |= _shuffle(a, b, cache, limit, budget)
                    _check(merged, limit)
            result = merged
        return result
    body = parts[0]
    again = _concat(set().union(*parts[1:]), body, limit)  # one redo part, then the body
    result = set(body)
    frontier = body
    for _ in range(max_loops):
        frontier = _concat(frontier, again, limit)
        result |= frontier
        _check(result, limit)
    return result


# ---------------------------------------------------------------------- parser


class _Parser:
    def __init__(self, text: str) -> None:
        if not isinstance(text, str):
            raise PieceError(f"ProcessTree.parse expects a str, got {type(text).__name__}")
        self.text = text
        self.pos = 0

    def fail(self, message: str) -> None:
        pointer = (
            self.text[max(0, self.pos - 20) : self.pos]
            + "⟪here⟫"
            + self.text[self.pos : self.pos + 20]
        )
        raise ParseError(
            f"cannot parse process tree: {message} at position {self.pos} ({pointer!r}). "
            "Expected the form ->('a', X('b', 'c'), tau); labels must be quoted."
        )

    def skip(self) -> None:
        while self.pos < len(self.text) and self.text[self.pos].isspace():
            self.pos += 1

    def tree(self) -> ProcessTree | None:
        """Parse one tree. Open operator nodes wait on a stack instead of the call stack."""
        text = self.text
        open_nodes: list[tuple[Operator, list[ProcessTree]]] = []
        while True:
            # -- the start of a tree: a leaf, or an operator and its "("
            self.skip()
            pos = self.pos
            if pos >= len(text):
                self.fail("unexpected end of text")
            if text[pos] in "'\"":
                node = ProcessTree(label=self.quoted())
            else:
                end = pos
                if text[pos].isalpha():
                    while end < len(text) and text[end].isalpha():
                        end += 1
                elif text.startswith("->", pos):
                    end = pos + 2
                else:
                    end = pos + 1
                word = text[pos:end]
                if word in ("tau", "τ"):
                    self.pos = end
                    node = ProcessTree()
                else:
                    operator = _SYMBOLS.get(word) or _SYMBOLS.get(word.lower())
                    if operator is None:
                        self.fail(f"unknown operator or unquoted label {word!r}")
                    self.pos = end
                    self.skip()
                    if self.pos >= len(text) or text[self.pos] != "(":
                        self.fail(f"expected '(' after operator {word!r}")
                    self.pos += 1
                    assert operator is not None
                    open_nodes.append((operator, []))
                    continue  # its first child starts here
            # -- a finished tree: hand it to the operator that waits for it
            while True:
                if not open_nodes:
                    return node
                open_nodes[-1][1].append(node)
                self.skip()
                if self.pos < len(text) and text[self.pos] == ",":
                    self.pos += 1
                    break  # the next sibling starts here
                if self.pos < len(text) and text[self.pos] == ")":
                    self.pos += 1
                    operator, children = open_nodes.pop()
                    try:
                        node = ProcessTree(operator, None, tuple(children))
                    except ModelError as exc:
                        raise ParseError(f"cannot parse process tree: {exc}") from None
                else:
                    self.fail("expected ',' or ')'")

    def quoted(self) -> str:
        quote = self.text[self.pos]
        self.pos += 1
        out: list[str] = []
        while self.pos < len(self.text):
            ch = self.text[self.pos]
            if ch == "\\" and self.pos + 1 < len(self.text):
                out.append(self.text[self.pos + 1])
                self.pos += 2
            elif ch == quote:
                self.pos += 1
                return "".join(out)
            else:
                out.append(ch)
                self.pos += 1
        self.fail("unterminated quoted label")
        raise AssertionError  # pragma: no cover
