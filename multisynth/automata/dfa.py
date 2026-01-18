"""
Deterministic Finite Automaton (DFA) Data Structures

Provides both explicit-state and symbolic (BDD-based) representations
of DFAs for LTLf synthesis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import (
    Dict,
    FrozenSet,
    Generic,
    Iterable,
    List,
    Mapping,
    Optional,
    Set,
    Tuple,
    TypeVar,
)

import math

try:
    from dd.autoref import BDD
except ImportError:
    from dd.bdd import BDD  # type: ignore

S = TypeVar("S")  # State type


@dataclass
class DFA(Generic[S]):
    """
    Explicit-state Deterministic Finite Automaton.

    A DFA G = (Σ, S, s₀, δ, F) where:
        - Σ is the alphabet (represented as sets of atomic propositions)
        - S is a finite set of states
        - s₀ ∈ S is the initial state
        - δ: S × Σ → S is the transition function
        - F ⊆ S is the set of accepting (final) states
    """

    alphabet: FrozenSet[str]  # Set of atomic propositions
    states: Set[S]
    initial_state: S
    transitions: Dict[Tuple[S, FrozenSet[str]], S]  # (state, symbol) -> next_state
    accepting_states: Set[S]

    def __post_init__(self) -> None:
        if self.initial_state not in self.states:
            raise ValueError("Initial state must be in states set")
        if not self.accepting_states.issubset(self.states):
            raise ValueError("Accepting states must be a subset of states")

    @property
    def num_states(self) -> int:
        """Number of states in the DFA."""
        return len(self.states)

    def is_accepting(self, state: S) -> bool:
        """Check if a state is accepting."""
        return state in self.accepting_states

    def transition(self, state: S, symbol: FrozenSet[str]) -> S:
        """
        Get the next state from a given state and input symbol.

        Args:
            state: Current state.
            symbol: Input symbol (set of true propositions).

        Returns:
            Next state.

        Raises:
            KeyError: If no transition is defined.
        """
        return self.transitions[(state, symbol)]

    def run(self, word: Iterable[FrozenSet[str]]) -> S:
        """
        Run the DFA on a word and return the final state.

        Args:
            word: Sequence of symbols (sets of true propositions).

        Returns:
            Final state after reading the word.
        """
        state = self.initial_state
        for symbol in word:
            state = self.transition(state, symbol)
        return state

    def accepts(self, word: Iterable[FrozenSet[str]]) -> bool:
        """
        Check if the DFA accepts a word.

        Args:
            word: Sequence of symbols.

        Returns:
            True if the word is accepted.
        """
        return self.is_accepting(self.run(word))


@dataclass
class SymbolicDFA:
    """
    Symbolic (BDD-based) representation of a DFA.

    The DFA is represented using Boolean formulas:
        - States are encoded as bit vectors (state variables Z)
        - Transitions are encoded as BDD relations
        - Accepting condition is a BDD formula

    This is the representation from Definition 6 of the paper:
    F = (X, Y, Z, Z₀, η, f)
    """

    # Variable sets
    input_vars: List[str]  # X - environment input variables
    output_vars: List[str]  # Y - agent output variables
    state_vars: List[str]  # Z - state encoding variables
    next_state_vars: List[str]  # Z' - primed state variables for transitions

    # BDD manager
    bdd: BDD = field(default_factory=BDD)

    # Initial state encoding (assignment to state vars)
    initial_state: Dict[str, bool] = field(default_factory=dict)

    # Transition relation as BDD: η(X, Y, Z, Z')
    # True when Z' = δ(Z, X ∪ Y)
    transition_bdd: Optional[object] = None

    # Accepting condition as BDD: f(Z)
    accepting_bdd: Optional[object] = None

    # Number of states (for reference)
    num_states: int = 0

    def __post_init__(self) -> None:
        # Declare all variables in the BDD manager
        all_vars = (
            self.input_vars
            + self.output_vars
            + self.state_vars
            + self.next_state_vars
        )
        for var in all_vars:
            if var not in self.bdd.vars:
                self.bdd.declare(var)

    @classmethod
    def from_explicit(
        cls,
        dfa: DFA[int],
        input_vars: List[str],
        output_vars: List[str],
        bdd: Optional[BDD] = None,
    ) -> "SymbolicDFA":
        """
        Convert an explicit-state DFA to symbolic representation.

        Args:
            dfa: Explicit DFA with integer states.
            input_vars: Environment input variable names.
            output_vars: Agent output variable names.
            bdd: Optional existing BDD manager to use.

        Returns:
            Symbolic DFA representation.
        """
        num_states = dfa.num_states
        num_bits = max(1, math.ceil(math.log2(num_states + 1)))

        # Create state variable names
        state_vars = [f"z{i}" for i in range(num_bits)]
        next_state_vars = [f"z{i}_next" for i in range(num_bits)]

        # Create BDD manager if not provided
        if bdd is None:
            bdd = BDD()

        # Declare all variables
        all_vars = input_vars + output_vars + state_vars + next_state_vars
        for var in all_vars:
            if var not in bdd.vars:
                bdd.declare(var)

        # Create state encoding
        def state_to_assignment(state: int, vars_list: List[str]) -> Dict[str, bool]:
            """Encode a state as a bit vector assignment."""
            assignment = {}
            for i, var in enumerate(vars_list):
                assignment[var] = bool((state >> i) & 1)
            return assignment

        def assignment_to_bdd(assignment: Dict[str, bool]) -> object:
            """Convert an assignment to a BDD."""
            result = bdd.true
            for var, val in assignment.items():
                if val:
                    result = result & bdd.var(var)
                else:
                    result = result & ~bdd.var(var)
            return result

        # Encode initial state
        initial_state = state_to_assignment(dfa.initial_state, state_vars)

        # Build accepting condition BDD: ∨{state_encoding(s) : s ∈ F}
        accepting_bdd = bdd.false
        for state in dfa.accepting_states:
            state_assign = state_to_assignment(state, state_vars)
            accepting_bdd = accepting_bdd | assignment_to_bdd(state_assign)

        # Build transition relation BDD
        # For each transition (s, σ) → s', add:
        # state_encoding(s) ∧ input_encoding(σ) ∧ next_state_encoding(s')
        transition_bdd = bdd.false

        # Get all possible input combinations
        all_props = set(input_vars) | set(output_vars)

        for (state, symbol), next_state in dfa.transitions.items():
            # Encode current state
            curr_state_bdd = assignment_to_bdd(state_to_assignment(state, state_vars))

            # Encode input symbol
            symbol_bdd = bdd.true
            for var in input_vars + output_vars:
                if var in symbol:
                    symbol_bdd = symbol_bdd & bdd.var(var)
                else:
                    symbol_bdd = symbol_bdd & ~bdd.var(var)

            # Encode next state
            next_state_bdd = assignment_to_bdd(
                state_to_assignment(next_state, next_state_vars)
            )

            # Add this transition
            transition_bdd = transition_bdd | (
                curr_state_bdd & symbol_bdd & next_state_bdd
            )

        return cls(
            input_vars=input_vars,
            output_vars=output_vars,
            state_vars=state_vars,
            next_state_vars=next_state_vars,
            bdd=bdd,
            initial_state=initial_state,
            transition_bdd=transition_bdd,
            accepting_bdd=accepting_bdd,
            num_states=num_states,
        )

    def get_initial_state_bdd(self) -> object:
        """Get BDD representing the initial state."""
        result = self.bdd.true
        for var, val in self.initial_state.items():
            if val:
                result = result & self.bdd.var(var)
            else:
                result = result & ~self.bdd.var(var)
        return result

    def compute_successor(self, state_bdd: object, input_bdd: object) -> object:
        """
        Compute the successor state BDD given current state and input.

        This performs: Z' = η(X, Y, Z) by:
        1. Conjoining state_bdd and input_bdd with transition relation
        2. Existentially quantifying out current state and input variables
        3. Renaming next-state variables to current-state variables
        """
        if self.transition_bdd is None:
            raise ValueError("Transition BDD not initialized")

        # Conjoin with transition relation
        result = self.transition_bdd & state_bdd & input_bdd

        # Quantify out current state and input variables
        quantify_vars = self.state_vars + self.input_vars + self.output_vars
        result = self.bdd.exist(quantify_vars, result)

        # Rename next-state variables to current-state variables
        rename_map = {nv: sv for nv, sv in zip(self.next_state_vars, self.state_vars)}
        result = self.bdd.let(rename_map, result)

        return result
