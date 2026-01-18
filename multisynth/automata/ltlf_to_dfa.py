"""
LTLf to DFA Conversion

Converts LTLf formulas to Deterministic Finite Automata using a
tableau-based construction. This implements the standard approach
from De Giacomo and Vardi (2013, 2015).

The key insight is that LTLf satisfaction can be decided by:
1. Converting to an NFA using tableau rules
2. Determinizing via subset construction
3. The resulting DFA accepts exactly the traces satisfying the formula
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Set, Tuple
from collections import deque
import itertools

try:
    from dd.autoref import BDD
except ImportError:
    from dd.bdd import BDD  # type: ignore

from multisynth.ltlf.syntax import (
    LTLfFormula,
    Atom,
    Not,
    And,
    Or,
    Next,
    Until,
    Eventually,
    Always,
    Implies,
    Top,
    Bottom,
)
from multisynth.automata.dfa import DFA, SymbolicDFA


def _normalize(formula: LTLfFormula) -> LTLfFormula:
    """
    Normalize formula by expanding derived operators to base operators.
    Base operators: Atom, Not, And, Or, Next, Until
    """
    if isinstance(formula, (Top, Bottom, Atom)):
        return formula

    if isinstance(formula, Not):
        inner = _normalize(formula.inner)
        # Push negation inward using De Morgan's laws
        if isinstance(inner, Not):
            return _normalize(inner.inner)
        if isinstance(inner, Top):
            return Bottom()
        if isinstance(inner, Bottom):
            return Top()
        if isinstance(inner, And):
            return Or(_normalize(Not(inner.left)), _normalize(Not(inner.right)))
        if isinstance(inner, Or):
            return And(_normalize(Not(inner.left)), _normalize(Not(inner.right)))
        return Not(inner)

    if isinstance(formula, And):
        return And(_normalize(formula.left), _normalize(formula.right))

    if isinstance(formula, Or):
        return Or(_normalize(formula.left), _normalize(formula.right))

    if isinstance(formula, Implies):
        # φ → ψ ≡ ¬φ ∨ ψ
        return _normalize(Or(Not(formula.left), formula.right))

    if isinstance(formula, Next):
        return Next(_normalize(formula.inner))

    if isinstance(formula, Until):
        return Until(_normalize(formula.left), _normalize(formula.right))

    if isinstance(formula, Eventually):
        # F φ ≡ true U φ
        return Until(Top(), _normalize(formula.inner))

    if isinstance(formula, Always):
        # G φ ≡ ¬F¬φ ≡ ¬(true U ¬φ)
        # For LTLf, we use: G φ ≡ ¬(true U ¬φ)
        return _normalize(Not(Eventually(Not(formula.inner))))

    raise ValueError(f"Unknown formula type: {type(formula)}")


def _get_closure(formula: LTLfFormula) -> Set[LTLfFormula]:
    """
    Compute the Fischer-Ladner closure of a formula.
    The closure contains the formula and its subformulas, plus their negations.
    """
    closure: Set[LTLfFormula] = set()

    def add_to_closure(f: LTLfFormula) -> None:
        if f in closure:
            return

        closure.add(f)

        # Add negation (normalized)
        neg = Not(f)
        neg_norm = _normalize(neg)
        if neg_norm not in closure and not isinstance(f, Not):
            closure.add(neg_norm)

        # Recurse on subformulas
        if isinstance(f, Not):
            add_to_closure(f.inner)
        elif isinstance(f, (And, Or)):
            add_to_closure(f.left)
            add_to_closure(f.right)
        elif isinstance(f, Next):
            add_to_closure(f.inner)
        elif isinstance(f, Until):
            add_to_closure(f.left)
            add_to_closure(f.right)

    add_to_closure(formula)
    return closure


@dataclass
class TableauState:
    """
    A state in the tableau/automaton construction.
    Represented as a set of formulas that must hold.
    """

    formulas: FrozenSet[LTLfFormula]

    def __hash__(self) -> int:
        return hash(self.formulas)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, TableauState) and self.formulas == other.formulas


def _is_consistent(state: TableauState) -> bool:
    """Check if a tableau state is consistent (no contradictions)."""
    formulas = state.formulas

    # Check for explicit contradictions
    for f in formulas:
        if isinstance(f, Not) and f.inner in formulas:
            return False
        if isinstance(f, Bottom):
            return False

    # Check And: if φ ∧ ψ is in state, both φ and ψ must be
    for f in formulas:
        if isinstance(f, And):
            if f.left not in formulas or f.right not in formulas:
                return False

    # Check Or: if φ ∨ ψ is in state, at least one must be
    for f in formulas:
        if isinstance(f, Or):
            if f.left not in formulas and f.right not in formulas:
                return False

    return True


def _is_locally_consistent(
    state: TableauState, valuation: FrozenSet[str]
) -> bool:
    """Check if atoms in state are consistent with the given valuation."""
    for f in state.formulas:
        if isinstance(f, Atom):
            if f.name not in valuation:
                return False
        elif isinstance(f, Not) and isinstance(f.inner, Atom):
            if f.inner.name in valuation:
                return False
    return True


def _compute_next_obligations(state: TableauState) -> Set[LTLfFormula]:
    """
    Compute the formulas that must hold in the next state.
    Handles the Until unfolding: φ U ψ ≡ ψ ∨ (φ ∧ X(φ U ψ))
    """
    obligations: Set[LTLfFormula] = set()

    for f in state.formulas:
        if isinstance(f, Next):
            obligations.add(f.inner)
        elif isinstance(f, Until):
            # φ U ψ: if ψ doesn't hold now, then φ must hold and φ U ψ next
            if f.right not in state.formulas:
                # φ must hold (checked elsewhere) and φ U ψ must hold next
                obligations.add(f)

    return obligations


def _accepts_empty(formula: LTLfFormula) -> bool:
    """
    Check if the formula accepts the empty trace.
    For LTLf, X φ is false on empty trace (weak next semantics variant).
    """
    if isinstance(formula, Top):
        return True
    if isinstance(formula, Bottom):
        return False
    if isinstance(formula, Atom):
        return False  # Empty trace has no position to evaluate
    if isinstance(formula, Not):
        return not _accepts_empty(formula.inner)
    if isinstance(formula, And):
        return _accepts_empty(formula.left) and _accepts_empty(formula.right)
    if isinstance(formula, Or):
        return _accepts_empty(formula.left) or _accepts_empty(formula.right)
    if isinstance(formula, Next):
        return True  # Weak next: X φ is true at end of trace
    if isinstance(formula, Until):
        return _accepts_empty(formula.right)  # φ U ψ needs ψ now if empty
    return False


def ltlf_to_dfa(
    formula: LTLfFormula,
    alphabet: Optional[Set[str]] = None,
) -> DFA[int]:
    """
    Convert an LTLf formula to a DFA.

    Uses on-the-fly subset construction with tableau rules.

    Args:
        formula: The LTLf formula to convert.
        alphabet: Optional alphabet (set of atomic propositions).
                 If None, extracted from the formula.

    Returns:
        A DFA that accepts exactly the finite traces satisfying the formula.
    """
    # Normalize formula
    formula = _normalize(formula)

    # Get alphabet
    if alphabet is None:
        alphabet = set(formula.atoms)
    if not alphabet:
        alphabet = {"_dummy"}  # Need at least one symbol

    alphabet_frozen = frozenset(alphabet)

    # State numbering
    state_to_id: Dict[FrozenSet[LTLfFormula], int] = {}
    id_to_state: Dict[int, FrozenSet[LTLfFormula]] = {}
    next_id = 0

    def get_state_id(formulas: FrozenSet[LTLfFormula]) -> int:
        nonlocal next_id
        if formulas not in state_to_id:
            state_to_id[formulas] = next_id
            id_to_state[next_id] = formulas
            next_id += 1
        return state_to_id[formulas]

    # Initial state contains the formula
    initial_formulas = frozenset({formula})
    initial_id = get_state_id(initial_formulas)

    # DFA components
    states: Set[int] = {initial_id}
    transitions: Dict[Tuple[int, FrozenSet[str]], int] = {}
    accepting: Set[int] = set()

    # Check if initial state is accepting
    if _accepts_empty(formula):
        accepting.add(initial_id)

    # BFS exploration
    queue = deque([initial_formulas])
    visited: Set[FrozenSet[LTLfFormula]] = {initial_formulas}

    # All possible input symbols (power set of alphabet)
    all_symbols = [
        frozenset(combo)
        for r in range(len(alphabet) + 1)
        for combo in itertools.combinations(alphabet, r)
    ]

    while queue:
        current_formulas = queue.popleft()
        current_id = get_state_id(current_formulas)

        for symbol in all_symbols:
            # Compute the set of formulas that must hold after reading symbol
            next_formulas: Set[LTLfFormula] = set()

            # Process each formula in current state
            for f in current_formulas:
                if isinstance(f, Top):
                    continue  # Always satisfied
                elif isinstance(f, Bottom):
                    # Contradiction - go to sink
                    next_formulas = {Bottom()}
                    break
                elif isinstance(f, Atom):
                    if f.name not in symbol:
                        next_formulas = {Bottom()}
                        break
                elif isinstance(f, Not):
                    if isinstance(f.inner, Atom):
                        if f.inner.name in symbol:
                            next_formulas = {Bottom()}
                            break
                    else:
                        # Propagate negation
                        inner_holds = _evaluate_at_symbol(f.inner, symbol)
                        if inner_holds:
                            next_formulas = {Bottom()}
                            break
                elif isinstance(f, And):
                    next_formulas.add(f.left)
                    next_formulas.add(f.right)
                elif isinstance(f, Or):
                    # Non-determinism resolved by choosing satisfying branch
                    left_ok = _can_satisfy(f.left, symbol)
                    right_ok = _can_satisfy(f.right, symbol)
                    if left_ok and right_ok:
                        # Choose based on which leads to more options
                        next_formulas.add(f.left)
                    elif left_ok:
                        next_formulas.add(f.left)
                    elif right_ok:
                        next_formulas.add(f.right)
                    else:
                        next_formulas = {Bottom()}
                        break
                elif isinstance(f, Next):
                    next_formulas.add(f.inner)
                elif isinstance(f, Until):
                    # φ U ψ ≡ ψ ∨ (φ ∧ X(φ U ψ))
                    right_ok = _can_satisfy(f.right, symbol)
                    if right_ok:
                        next_formulas.add(f.right)
                    else:
                        left_ok = _can_satisfy(f.left, symbol)
                        if left_ok:
                            next_formulas.add(f.left)
                            next_formulas.add(Next(f))
                        else:
                            next_formulas = {Bottom()}
                            break

            # Simplify and normalize next formulas
            next_formulas_clean: Set[LTLfFormula] = set()
            has_bottom = False
            for nf in next_formulas:
                if isinstance(nf, Bottom):
                    has_bottom = True
                    break
                if isinstance(nf, Top):
                    continue
                if isinstance(nf, Next):
                    next_formulas_clean.add(nf.inner)
                elif isinstance(nf, Atom) or isinstance(nf, Not):
                    # These should be evaluated now, not carried forward
                    continue
                else:
                    next_formulas_clean.add(nf)

            if has_bottom:
                next_formulas_frozen = frozenset({Bottom()})
            else:
                next_formulas_frozen = frozenset(next_formulas_clean)

            next_id = get_state_id(next_formulas_frozen)
            states.add(next_id)
            transitions[(current_id, symbol)] = next_id

            # Check if accepting (can stop here and be satisfied)
            if next_formulas_frozen not in visited:
                visited.add(next_formulas_frozen)
                queue.append(next_formulas_frozen)

                # A state is accepting if all its formulas can be satisfied
                # by stopping (empty continuation)
                is_accepting = all(
                    _accepts_empty(f) for f in next_formulas_frozen
                )
                if is_accepting and Bottom() not in next_formulas_frozen:
                    accepting.add(next_id)

    return DFA(
        alphabet=alphabet_frozen,
        states=states,
        initial_state=initial_id,
        transitions=transitions,
        accepting_states=accepting,
    )


def _evaluate_at_symbol(formula: LTLfFormula, symbol: FrozenSet[str]) -> bool:
    """Evaluate a formula at a single symbol (for atomic formulas)."""
    if isinstance(formula, Top):
        return True
    if isinstance(formula, Bottom):
        return False
    if isinstance(formula, Atom):
        return formula.name in symbol
    if isinstance(formula, Not):
        return not _evaluate_at_symbol(formula.inner, symbol)
    if isinstance(formula, And):
        return _evaluate_at_symbol(formula.left, symbol) and _evaluate_at_symbol(
            formula.right, symbol
        )
    if isinstance(formula, Or):
        return _evaluate_at_symbol(formula.left, symbol) or _evaluate_at_symbol(
            formula.right, symbol
        )
    # For temporal operators, we can't fully evaluate
    return True


def _can_satisfy(formula: LTLfFormula, symbol: FrozenSet[str]) -> bool:
    """Check if formula can be satisfied starting with given symbol."""
    if isinstance(formula, Top):
        return True
    if isinstance(formula, Bottom):
        return False
    if isinstance(formula, Atom):
        return formula.name in symbol
    if isinstance(formula, Not):
        if isinstance(formula.inner, Atom):
            return formula.inner.name not in symbol
        return True  # Conservative
    if isinstance(formula, And):
        return _can_satisfy(formula.left, symbol) and _can_satisfy(
            formula.right, symbol
        )
    if isinstance(formula, Or):
        return _can_satisfy(formula.left, symbol) or _can_satisfy(
            formula.right, symbol
        )
    if isinstance(formula, Next):
        return True  # Can always continue
    if isinstance(formula, Until):
        # Can satisfy if right holds or left holds
        return _can_satisfy(formula.right, symbol) or _can_satisfy(
            formula.left, symbol
        )
    return True


def ltlf_to_symbolic_dfa(
    formula: LTLfFormula,
    input_vars: List[str],
    output_vars: List[str],
    bdd: Optional[BDD] = None,
) -> SymbolicDFA:
    """
    Convert an LTLf formula to a symbolic DFA.

    Args:
        formula: The LTLf formula to convert.
        input_vars: Environment input variable names.
        output_vars: Agent output variable names.
        bdd: Optional existing BDD manager.

    Returns:
        Symbolic DFA representation.
    """
    alphabet = set(input_vars) | set(output_vars)
    explicit_dfa = ltlf_to_dfa(formula, alphabet)
    return SymbolicDFA.from_explicit(explicit_dfa, input_vars, output_vars, bdd)
