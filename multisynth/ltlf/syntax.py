"""
LTLf Formula Syntax

Abstract Syntax Tree (AST) representation for Linear Temporal Logic over
finite traces (LTLf). Supports the standard operators: ¬, ∧, ∨, X, U, F, G.

Grammar:
    φ ::= true | false | a | ¬φ | φ ∧ φ | φ ∨ φ | X φ | φ U φ | F φ | G φ
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Iterator, FrozenSet

if TYPE_CHECKING:
    from typing import Set


class LTLfFormula(ABC):
    """Base class for all LTLf formulas."""

    @abstractmethod
    def __str__(self) -> str:
        """Return string representation in standard notation."""
        ...

    @abstractmethod
    def __repr__(self) -> str:
        """Return Python representation."""
        ...

    @abstractmethod
    def __hash__(self) -> int:
        """Return hash for use in sets/dicts."""
        ...

    @abstractmethod
    def __eq__(self, other: object) -> bool:
        """Check structural equality."""
        ...

    @cached_property
    @abstractmethod
    def atoms(self) -> FrozenSet[str]:
        """Return all atomic propositions appearing in this formula."""
        ...

    @cached_property
    @abstractmethod
    def size(self) -> int:
        """Return the size (number of nodes) of the formula AST."""
        ...

    @abstractmethod
    def subformulas(self) -> Iterator[LTLfFormula]:
        """Yield all subformulas (including self)."""
        ...

    def simplify(self) -> LTLfFormula:
        """Return a simplified equivalent formula."""
        return self

    # Operator overloading for formula construction
    def __and__(self, other: LTLfFormula) -> And:
        return And(self, other)

    def __or__(self, other: LTLfFormula) -> Or:
        return Or(self, other)

    def __invert__(self) -> Not:
        return Not(self)

    def __rshift__(self, other: LTLfFormula) -> Implies:
        return Implies(self, other)


@dataclass(frozen=True, slots=True)
class Top(LTLfFormula):
    """Represents the constant true (⊤)."""

    def __str__(self) -> str:
        return "true"

    def __repr__(self) -> str:
        return "Top()"

    def __hash__(self) -> int:
        return hash(("Top",))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Top)

    @cached_property
    def atoms(self) -> FrozenSet[str]:
        return frozenset()

    @cached_property
    def size(self) -> int:
        return 1

    def subformulas(self) -> Iterator[LTLfFormula]:
        yield self


@dataclass(frozen=True, slots=True)
class Bottom(LTLfFormula):
    """Represents the constant false (⊥)."""

    def __str__(self) -> str:
        return "false"

    def __repr__(self) -> str:
        return "Bottom()"

    def __hash__(self) -> int:
        return hash(("Bottom",))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Bottom)

    @cached_property
    def atoms(self) -> FrozenSet[str]:
        return frozenset()

    @cached_property
    def size(self) -> int:
        return 1

    def subformulas(self) -> Iterator[LTLfFormula]:
        yield self


@dataclass(frozen=True, slots=True)
class Atom(LTLfFormula):
    """Atomic proposition."""

    name: str

    def __post_init__(self) -> None:
        if not self.name or not self.name[0].isalpha():
            raise ValueError(f"Invalid atom name: {self.name}")

    def __str__(self) -> str:
        return self.name

    def __repr__(self) -> str:
        return f"Atom({self.name!r})"

    def __hash__(self) -> int:
        return hash(("Atom", self.name))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Atom) and self.name == other.name

    @cached_property
    def atoms(self) -> FrozenSet[str]:
        return frozenset({self.name})

    @cached_property
    def size(self) -> int:
        return 1

    def subformulas(self) -> Iterator[LTLfFormula]:
        yield self


@dataclass(frozen=True, slots=True)
class Not(LTLfFormula):
    """Negation: ¬φ"""

    inner: LTLfFormula

    def __str__(self) -> str:
        if isinstance(self.inner, Atom):
            return f"!{self.inner}"
        return f"!({self.inner})"

    def __repr__(self) -> str:
        return f"Not({self.inner!r})"

    def __hash__(self) -> int:
        return hash(("Not", self.inner))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Not) and self.inner == other.inner

    @cached_property
    def atoms(self) -> FrozenSet[str]:
        return self.inner.atoms

    @cached_property
    def size(self) -> int:
        return 1 + self.inner.size

    def subformulas(self) -> Iterator[LTLfFormula]:
        yield self
        yield from self.inner.subformulas()

    def simplify(self) -> LTLfFormula:
        inner = self.inner.simplify()
        if isinstance(inner, Top):
            return Bottom()
        if isinstance(inner, Bottom):
            return Top()
        if isinstance(inner, Not):
            return inner.inner
        return Not(inner)


@dataclass(frozen=True, slots=True)
class And(LTLfFormula):
    """Conjunction: φ ∧ ψ"""

    left: LTLfFormula
    right: LTLfFormula

    def __str__(self) -> str:
        return f"({self.left} & {self.right})"

    def __repr__(self) -> str:
        return f"And({self.left!r}, {self.right!r})"

    def __hash__(self) -> int:
        # Commutative hash
        return hash(("And", frozenset([hash(self.left), hash(self.right)])))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, And):
            return False
        return (self.left == other.left and self.right == other.right) or (
            self.left == other.right and self.right == other.left
        )

    @cached_property
    def atoms(self) -> FrozenSet[str]:
        return self.left.atoms | self.right.atoms

    @cached_property
    def size(self) -> int:
        return 1 + self.left.size + self.right.size

    def subformulas(self) -> Iterator[LTLfFormula]:
        yield self
        yield from self.left.subformulas()
        yield from self.right.subformulas()

    def simplify(self) -> LTLfFormula:
        left = self.left.simplify()
        right = self.right.simplify()
        if isinstance(left, Bottom) or isinstance(right, Bottom):
            return Bottom()
        if isinstance(left, Top):
            return right
        if isinstance(right, Top):
            return left
        if left == right:
            return left
        return And(left, right)


@dataclass(frozen=True, slots=True)
class Or(LTLfFormula):
    """Disjunction: φ ∨ ψ"""

    left: LTLfFormula
    right: LTLfFormula

    def __str__(self) -> str:
        return f"({self.left} | {self.right})"

    def __repr__(self) -> str:
        return f"Or({self.left!r}, {self.right!r})"

    def __hash__(self) -> int:
        return hash(("Or", frozenset([hash(self.left), hash(self.right)])))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Or):
            return False
        return (self.left == other.left and self.right == other.right) or (
            self.left == other.right and self.right == other.left
        )

    @cached_property
    def atoms(self) -> FrozenSet[str]:
        return self.left.atoms | self.right.atoms

    @cached_property
    def size(self) -> int:
        return 1 + self.left.size + self.right.size

    def subformulas(self) -> Iterator[LTLfFormula]:
        yield self
        yield from self.left.subformulas()
        yield from self.right.subformulas()

    def simplify(self) -> LTLfFormula:
        left = self.left.simplify()
        right = self.right.simplify()
        if isinstance(left, Top) or isinstance(right, Top):
            return Top()
        if isinstance(left, Bottom):
            return right
        if isinstance(right, Bottom):
            return left
        if left == right:
            return left
        return Or(left, right)


@dataclass(frozen=True, slots=True)
class Implies(LTLfFormula):
    """Implication: φ → ψ (syntactic sugar for ¬φ ∨ ψ)"""

    left: LTLfFormula
    right: LTLfFormula

    def __str__(self) -> str:
        return f"({self.left} -> {self.right})"

    def __repr__(self) -> str:
        return f"Implies({self.left!r}, {self.right!r})"

    def __hash__(self) -> int:
        return hash(("Implies", self.left, self.right))

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Implies)
            and self.left == other.left
            and self.right == other.right
        )

    @cached_property
    def atoms(self) -> FrozenSet[str]:
        return self.left.atoms | self.right.atoms

    @cached_property
    def size(self) -> int:
        return 1 + self.left.size + self.right.size

    def subformulas(self) -> Iterator[LTLfFormula]:
        yield self
        yield from self.left.subformulas()
        yield from self.right.subformulas()

    def simplify(self) -> LTLfFormula:
        # φ → ψ ≡ ¬φ ∨ ψ
        return Or(Not(self.left), self.right).simplify()


@dataclass(frozen=True, slots=True)
class Next(LTLfFormula):
    """Next operator: X φ (weak next for LTLf)"""

    inner: LTLfFormula

    def __str__(self) -> str:
        if isinstance(self.inner, Atom):
            return f"X {self.inner}"
        return f"X ({self.inner})"

    def __repr__(self) -> str:
        return f"Next({self.inner!r})"

    def __hash__(self) -> int:
        return hash(("Next", self.inner))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Next) and self.inner == other.inner

    @cached_property
    def atoms(self) -> FrozenSet[str]:
        return self.inner.atoms

    @cached_property
    def size(self) -> int:
        return 1 + self.inner.size

    def subformulas(self) -> Iterator[LTLfFormula]:
        yield self
        yield from self.inner.subformulas()


@dataclass(frozen=True, slots=True)
class Until(LTLfFormula):
    """Until operator: φ U ψ"""

    left: LTLfFormula
    right: LTLfFormula

    def __str__(self) -> str:
        return f"({self.left} U {self.right})"

    def __repr__(self) -> str:
        return f"Until({self.left!r}, {self.right!r})"

    def __hash__(self) -> int:
        return hash(("Until", self.left, self.right))

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Until)
            and self.left == other.left
            and self.right == other.right
        )

    @cached_property
    def atoms(self) -> FrozenSet[str]:
        return self.left.atoms | self.right.atoms

    @cached_property
    def size(self) -> int:
        return 1 + self.left.size + self.right.size

    def subformulas(self) -> Iterator[LTLfFormula]:
        yield self
        yield from self.left.subformulas()
        yield from self.right.subformulas()


@dataclass(frozen=True, slots=True)
class Eventually(LTLfFormula):
    """Eventually operator: F φ (syntactic sugar for true U φ)"""

    inner: LTLfFormula

    def __str__(self) -> str:
        if isinstance(self.inner, Atom):
            return f"F {self.inner}"
        return f"F ({self.inner})"

    def __repr__(self) -> str:
        return f"Eventually({self.inner!r})"

    def __hash__(self) -> int:
        return hash(("Eventually", self.inner))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Eventually) and self.inner == other.inner

    @cached_property
    def atoms(self) -> FrozenSet[str]:
        return self.inner.atoms

    @cached_property
    def size(self) -> int:
        return 1 + self.inner.size

    def subformulas(self) -> Iterator[LTLfFormula]:
        yield self
        yield from self.inner.subformulas()

    def to_until(self) -> Until:
        """Convert F φ to true U φ."""
        return Until(Top(), self.inner)


@dataclass(frozen=True, slots=True)
class Always(LTLfFormula):
    """Always operator: G φ (for finite traces: ¬F¬φ)"""

    inner: LTLfFormula

    def __str__(self) -> str:
        if isinstance(self.inner, Atom):
            return f"G {self.inner}"
        return f"G ({self.inner})"

    def __repr__(self) -> str:
        return f"Always({self.inner!r})"

    def __hash__(self) -> int:
        return hash(("Always", self.inner))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Always) and self.inner == other.inner

    @cached_property
    def atoms(self) -> FrozenSet[str]:
        return self.inner.atoms

    @cached_property
    def size(self) -> int:
        return 1 + self.inner.size

    def subformulas(self) -> Iterator[LTLfFormula]:
        yield self
        yield from self.inner.subformulas()


# Convenience constructors
def atom(name: str) -> Atom:
    """Create an atomic proposition."""
    return Atom(name)


def conj(*formulas: LTLfFormula) -> LTLfFormula:
    """Create a conjunction of multiple formulas."""
    if not formulas:
        return Top()
    result = formulas[0]
    for f in formulas[1:]:
        result = And(result, f)
    return result


def disj(*formulas: LTLfFormula) -> LTLfFormula:
    """Create a disjunction of multiple formulas."""
    if not formulas:
        return Bottom()
    result = formulas[0]
    for f in formulas[1:]:
        result = Or(result, f)
    return result
