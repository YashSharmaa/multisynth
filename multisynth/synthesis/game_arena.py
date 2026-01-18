"""
Game Arena Construction

Implements DFA game arenas for LTLf synthesis as described in the paper.
A game arena G = (2^{X∪Y}, S, s₀, δ, F) represents a two-player game
between the agent (controlling Y) and the environment (controlling X).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Set, Tuple
import math
import itertools

try:
    from dd.autoref import BDD
except ImportError:
    from dd.bdd import BDD  # type: ignore

from multisynth.ltlf.syntax import LTLfFormula
from multisynth.automata.dfa import DFA, SymbolicDFA
from multisynth.automata.ltlf_to_dfa import ltlf_to_dfa


@dataclass
class GameArena:
    """
    DFA Game Arena for LTLf synthesis.

    From Definition 2: G = (2^{X∪Y}, S, s₀, δ, F)

    Attributes:
        input_vars: Environment-controlled input variables (X)
        output_vars: Agent-controlled output variables (Y)
        dfa: The underlying DFA
    """

    input_vars: List[str]
    output_vars: List[str]
    dfa: DFA[int]

    @classmethod
    def from_formula(
        cls,
        formula: LTLfFormula,
        input_vars: List[str],
        output_vars: List[str],
    ) -> "GameArena":
        """
        Construct a game arena from an LTLf formula.

        Args:
            formula: The LTLf specification.
            input_vars: Environment input variables.
            output_vars: Agent output variables.

        Returns:
            GameArena for the synthesis game.
        """
        alphabet = set(input_vars) | set(output_vars)
        dfa = ltlf_to_dfa(formula, alphabet)
        return cls(input_vars=input_vars, output_vars=output_vars, dfa=dfa)

    @property
    def num_states(self) -> int:
        """Number of states in the arena."""
        return self.dfa.num_states

    @property
    def initial_state(self) -> int:
        """Initial state of the game."""
        return self.dfa.initial_state

    @property
    def accepting_states(self) -> Set[int]:
        """Set of accepting (winning for agent) states."""
        return self.dfa.accepting_states


@dataclass
class SymbolicGameArena:
    """
    Symbolic (BDD-based) game arena.

    From Definition 6: F = (X, Y, Z, Z₀, η, f)

    This represents the game arena using BDDs for efficient
    fixed-point computations.
    """

    input_vars: List[str]  # X - environment variables
    output_vars: List[str]  # Y - agent variables
    state_vars: List[str]  # Z - state encoding
    next_state_vars: List[str]  # Z' - primed state variables

    bdd: BDD = field(default_factory=BDD)

    # Initial state as BDD
    initial_bdd: Optional[object] = None

    # Transition relation: η(X, Y, Z, Z')
    transition_bdd: Optional[object] = None

    # Accepting condition: f(Z)
    accepting_bdd: Optional[object] = None

    num_states: int = 0

    @classmethod
    def from_dfa(
        cls,
        dfa: DFA[int],
        input_vars: List[str],
        output_vars: List[str],
        bdd: Optional[BDD] = None,
    ) -> "SymbolicGameArena":
        """Create symbolic arena from explicit DFA."""
        symbolic_dfa = SymbolicDFA.from_explicit(dfa, input_vars, output_vars, bdd)

        return cls(
            input_vars=input_vars,
            output_vars=output_vars,
            state_vars=symbolic_dfa.state_vars,
            next_state_vars=symbolic_dfa.next_state_vars,
            bdd=symbolic_dfa.bdd,
            initial_bdd=symbolic_dfa.get_initial_state_bdd(),
            transition_bdd=symbolic_dfa.transition_bdd,
            accepting_bdd=symbolic_dfa.accepting_bdd,
            num_states=symbolic_dfa.num_states,
        )

    @classmethod
    def from_formula(
        cls,
        formula: LTLfFormula,
        input_vars: List[str],
        output_vars: List[str],
        bdd: Optional[BDD] = None,
    ) -> "SymbolicGameArena":
        """Create symbolic arena from LTLf formula."""
        alphabet = set(input_vars) | set(output_vars)
        dfa = ltlf_to_dfa(formula, alphabet)
        return cls.from_dfa(dfa, input_vars, output_vars, bdd)


@dataclass
class ProductGameArena:
    """
    Multi-property product game arena.

    From Definition 4: G× = (2^{X∪Y}, S×, s₀×, δ×)

    The product arena tracks progress toward multiple goals simultaneously.
    S× = S₁ × S₂ × ... × Sₙ is the Cartesian product of individual DFA states.
    """

    input_vars: List[str]
    output_vars: List[str]
    individual_arenas: List[GameArena]

    # Cached product state information
    _product_states: Optional[Dict[Tuple[int, ...], int]] = field(
        default=None, repr=False
    )
    _reverse_map: Optional[Dict[int, Tuple[int, ...]]] = field(
        default=None, repr=False
    )
    _next_id: int = field(default=0, repr=False)

    def __post_init__(self) -> None:
        self._product_states = {}
        self._reverse_map = {}
        self._next_id = 0

    @classmethod
    def from_formulas(
        cls,
        formulas: List[LTLfFormula],
        input_vars: List[str],
        output_vars: List[str],
    ) -> "ProductGameArena":
        """
        Create product arena from multiple LTLf formulas.

        Args:
            formulas: List of LTLf properties Φ = {φ₁, ..., φₙ}
            input_vars: Environment input variables
            output_vars: Agent output variables

        Returns:
            Product game arena for multi-property synthesis.
        """
        arenas = [
            GameArena.from_formula(f, input_vars, output_vars) for f in formulas
        ]
        return cls(
            input_vars=input_vars,
            output_vars=output_vars,
            individual_arenas=arenas,
        )

    @property
    def num_properties(self) -> int:
        """Number of properties."""
        return len(self.individual_arenas)

    def get_product_state_id(self, component_states: Tuple[int, ...]) -> int:
        """Get or create ID for a product state."""
        if self._product_states is None:
            self._product_states = {}
            self._reverse_map = {}

        if component_states not in self._product_states:
            self._product_states[component_states] = self._next_id
            if self._reverse_map is not None:
                self._reverse_map[self._next_id] = component_states
            self._next_id += 1

        return self._product_states[component_states]

    def get_component_states(self, product_id: int) -> Tuple[int, ...]:
        """Get component states from product state ID."""
        if self._reverse_map is None:
            raise ValueError("Product states not initialized")
        return self._reverse_map[product_id]

    @property
    def initial_state(self) -> int:
        """Initial product state."""
        component_initials = tuple(
            arena.dfa.initial_state for arena in self.individual_arenas
        )
        return self.get_product_state_id(component_initials)

    def is_accepting_for_goals(
        self, product_state: int, goal_indices: FrozenSet[int]
    ) -> bool:
        """
        Check if product state satisfies a set of goals.

        From Definition 5: s |= C if for every φᵢ ∈ C, qᵢ ∈ Fᵢ

        Args:
            product_state: Product state ID
            goal_indices: Set of goal indices to check

        Returns:
            True if all specified goals are satisfied.
        """
        component_states = self.get_component_states(product_state)

        for i in goal_indices:
            if i >= len(self.individual_arenas):
                return False
            arena = self.individual_arenas[i]
            if component_states[i] not in arena.dfa.accepting_states:
                return False

        return True

    def get_satisfied_goals(self, product_state: int) -> FrozenSet[int]:
        """Get the set of goal indices satisfied at a product state."""
        component_states = self.get_component_states(product_state)
        satisfied = set()

        for i, (state, arena) in enumerate(
            zip(component_states, self.individual_arenas)
        ):
            if state in arena.dfa.accepting_states:
                satisfied.add(i)

        return frozenset(satisfied)

    def transition(
        self, product_state: int, symbol: FrozenSet[str]
    ) -> int:
        """
        Compute product transition.

        δ×((q₁,...,qₙ), a) = (δ₁(q₁,a), ..., δₙ(qₙ,a))
        """
        component_states = self.get_component_states(product_state)
        next_components = tuple(
            arena.dfa.transition(state, symbol)
            for state, arena in zip(component_states, self.individual_arenas)
        )
        return self.get_product_state_id(next_components)


@dataclass
class SymbolicProductArena:
    """
    Symbolic representation of the product game arena.

    From Definition 7: F× = (X, Y, Z, Z₀, η)
    where Z = Z₁ ∪ ... ∪ Zₙ
    """

    input_vars: List[str]
    output_vars: List[str]
    goal_vars: List[str]  # K = {k₁, ..., kₙ} - Boolean goal variables

    # State variables for each property's DFA
    state_vars_per_property: List[List[str]]
    next_state_vars_per_property: List[List[str]]

    # Combined state variables
    all_state_vars: List[str] = field(default_factory=list)
    all_next_state_vars: List[str] = field(default_factory=list)

    bdd: BDD = field(default_factory=BDD)

    # Per-property accepting conditions
    accepting_bdds: List[object] = field(default_factory=list)

    # Combined transition relation
    transition_bdd: Optional[object] = None

    # Initial state
    initial_bdd: Optional[object] = None

    num_properties: int = 0

    @classmethod
    def from_formulas(
        cls,
        formulas: List[LTLfFormula],
        input_vars: List[str],
        output_vars: List[str],
        bdd: Optional[BDD] = None,
    ) -> "SymbolicProductArena":
        """
        Create symbolic product arena from LTLf formulas.

        This is the key construction from Section 5.2 of the paper.
        """
        if bdd is None:
            bdd = BDD()

        n = len(formulas)
        goal_vars = [f"k{i}" for i in range(n)]

        # Declare goal variables
        for gv in goal_vars:
            if gv not in bdd.vars:
                bdd.declare(gv)

        # Convert each formula to symbolic DFA
        symbolic_dfas: List[SymbolicDFA] = []
        state_vars_per_property: List[List[str]] = []
        next_state_vars_per_property: List[List[str]] = []

        for i, formula in enumerate(formulas):
            # Create unique state variable names for this property
            alphabet = set(input_vars) | set(output_vars)
            explicit_dfa = ltlf_to_dfa(formula, alphabet)

            num_bits = max(1, math.ceil(math.log2(explicit_dfa.num_states + 1)))
            state_vars_i = [f"z{i}_{j}" for j in range(num_bits)]
            next_state_vars_i = [f"z{i}_{j}_next" for j in range(num_bits)]

            state_vars_per_property.append(state_vars_i)
            next_state_vars_per_property.append(next_state_vars_i)

            # Declare variables
            for v in state_vars_i + next_state_vars_i:
                if v not in bdd.vars:
                    bdd.declare(v)

            # Declare input/output vars if needed
            for v in input_vars + output_vars:
                if v not in bdd.vars:
                    bdd.declare(v)

            # Create symbolic DFA with these variables
            symbolic_dfa = SymbolicDFA(
                input_vars=input_vars,
                output_vars=output_vars,
                state_vars=state_vars_i,
                next_state_vars=next_state_vars_i,
                bdd=bdd,
            )

            # Build accepting condition and transitions
            _build_symbolic_dfa(symbolic_dfa, explicit_dfa)
            symbolic_dfas.append(symbolic_dfa)

        # Combine all state variables
        all_state_vars = [v for vars_i in state_vars_per_property for v in vars_i]
        all_next_state_vars = [
            v for vars_i in next_state_vars_per_property for v in vars_i
        ]

        # Build combined transition relation (conjunction of individual transitions)
        combined_transition = bdd.true
        for sdfa in symbolic_dfas:
            if sdfa.transition_bdd is not None:
                combined_transition = combined_transition & sdfa.transition_bdd

        # Build combined initial state
        combined_initial = bdd.true
        for sdfa in symbolic_dfas:
            combined_initial = combined_initial & sdfa.get_initial_state_bdd()

        # Collect accepting BDDs
        accepting_bdds = [
            sdfa.accepting_bdd if sdfa.accepting_bdd is not None else bdd.true
            for sdfa in symbolic_dfas
        ]

        return cls(
            input_vars=input_vars,
            output_vars=output_vars,
            goal_vars=goal_vars,
            state_vars_per_property=state_vars_per_property,
            next_state_vars_per_property=next_state_vars_per_property,
            all_state_vars=all_state_vars,
            all_next_state_vars=all_next_state_vars,
            bdd=bdd,
            accepting_bdds=accepting_bdds,
            transition_bdd=combined_transition,
            initial_bdd=combined_initial,
            num_properties=n,
        )

    def build_initial_winning_formula(self) -> object:
        """
        Build the initial winning relation formula w₀(Z, K).

        From Section 5.2:
        w₀(Z, K) := ⋀ᵢ (kᵢ ⇒ fᵢ(Zᵢ))

        This captures: state Z satisfies all goals in K.
        The implication structure captures monotonicity.
        """
        w0 = self.bdd.true

        for i, (goal_var, accepting_bdd) in enumerate(
            zip(self.goal_vars, self.accepting_bdds)
        ):
            # kᵢ ⇒ fᵢ(Zᵢ) ≡ ¬kᵢ ∨ fᵢ(Zᵢ)
            ki = self.bdd.var(goal_var)
            implication = ~ki | accepting_bdd
            w0 = w0 & implication

        return w0


def _build_symbolic_dfa(symbolic_dfa: SymbolicDFA, explicit_dfa: DFA[int]) -> None:
    """Helper to build BDD representations for a symbolic DFA."""
    bdd = symbolic_dfa.bdd
    state_vars = symbolic_dfa.state_vars
    next_state_vars = symbolic_dfa.next_state_vars
    input_vars = symbolic_dfa.input_vars
    output_vars = symbolic_dfa.output_vars

    def state_to_bdd(state: int, vars_list: List[str]) -> object:
        """Encode state as BDD."""
        result = bdd.true
        for i, var in enumerate(vars_list):
            bit = bool((state >> i) & 1)
            if bit:
                result = result & bdd.var(var)
            else:
                result = result & ~bdd.var(var)
        return result

    # Build initial state
    symbolic_dfa.initial_state = {}
    for i, var in enumerate(state_vars):
        symbolic_dfa.initial_state[var] = bool(
            (explicit_dfa.initial_state >> i) & 1
        )

    # Build accepting condition
    accepting = bdd.false
    for state in explicit_dfa.accepting_states:
        accepting = accepting | state_to_bdd(state, state_vars)
    symbolic_dfa.accepting_bdd = accepting

    # Build transition relation
    transition = bdd.false
    for (state, symbol), next_state in explicit_dfa.transitions.items():
        curr_bdd = state_to_bdd(state, state_vars)
        next_bdd = state_to_bdd(next_state, next_state_vars)

        # Encode symbol
        symbol_bdd = bdd.true
        all_props = set(input_vars) | set(output_vars)
        for prop in all_props:
            if prop in symbol:
                symbol_bdd = symbol_bdd & bdd.var(prop)
            else:
                symbol_bdd = symbol_bdd & ~bdd.var(prop)

        transition = transition | (curr_bdd & symbol_bdd & next_bdd)

    symbolic_dfa.transition_bdd = transition
    symbolic_dfa.num_states = explicit_dfa.num_states
