"""
Strategy and Transducer Representations

Implements winning strategies as finite-state transducers for LTLf synthesis.
A transducer T = (2^{X∪Y}, Q, q₀, η, ω) implements a winning strategy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, Generic, List, Optional, Set, TypeVar

try:
    from dd.autoref import BDD
except ImportError:
    from dd.bdd import BDD  # type: ignore

S = TypeVar("S")


@dataclass
class Strategy(Generic[S]):
    """
    Abstract strategy representation.

    A strategy g: (2^X)* → 2^Y maps input history to output choice.
    """

    def choose_output(self, history: List[FrozenSet[str]]) -> FrozenSet[str]:
        """
        Choose output given input history.

        Args:
            history: Sequence of past environment inputs.

        Returns:
            Agent output (set of true output variables).
        """
        raise NotImplementedError


@dataclass
class Transducer(Generic[S]):
    """
    Finite-state transducer implementing a winning strategy.

    T = (2^{X∪Y}, Q, q₀, η, ω) where:
        - Q is the set of states
        - q₀ is the initial state
        - η: Q × 2^X → Q is the transition function
        - ω: Q → 2^Y is the output function
    """

    states: Set[S]
    initial_state: S
    output_function: Dict[S, FrozenSet[str]]  # ω: Q → 2^Y
    transition_function: Dict[tuple[S, FrozenSet[str]], S]  # η: Q × 2^X → Q
    input_vars: List[str]
    output_vars: List[str]

    # Optional: mark terminal states where agent should stop
    terminal_states: Set[S] = field(default_factory=set)

    def __post_init__(self) -> None:
        if self.initial_state not in self.states:
            raise ValueError("Initial state must be in states")

    def get_output(self, state: S) -> FrozenSet[str]:
        """Get the output for a state."""
        return self.output_function.get(state, frozenset())

    def get_next_state(self, state: S, env_input: FrozenSet[str]) -> S:
        """Get next state given current state and environment input."""
        return self.transition_function[(state, env_input)]

    def is_terminal(self, state: S) -> bool:
        """Check if state is terminal (agent should stop)."""
        return state in self.terminal_states

    def run(
        self, inputs: List[FrozenSet[str]], max_steps: Optional[int] = None
    ) -> tuple[List[FrozenSet[str]], List[S], bool]:
        """
        Run the transducer on a sequence of inputs.

        Args:
            inputs: Sequence of environment inputs.
            max_steps: Maximum steps to run (default: len(inputs)).

        Returns:
            Tuple of (outputs, state_trace, terminated).
        """
        outputs: List[FrozenSet[str]] = []
        state_trace: List[S] = [self.initial_state]
        state = self.initial_state

        if max_steps is None:
            max_steps = len(inputs)

        for i, env_input in enumerate(inputs[:max_steps]):
            if self.is_terminal(state):
                return outputs, state_trace, True

            output = self.get_output(state)
            outputs.append(output)

            state = self.get_next_state(state, env_input)
            state_trace.append(state)

        terminated = self.is_terminal(state)
        return outputs, state_trace, terminated


@dataclass
class SymbolicStrategy:
    """
    Symbolic (BDD-based) strategy representation.

    Stores the winning move formula t(Z, Y) from which concrete
    strategies can be extracted.
    """

    bdd: BDD
    state_vars: List[str]
    output_vars: List[str]
    input_vars: List[str]

    # t(Z, Y): winning move formula
    winning_moves_bdd: Optional[object] = None

    # w(Z): winning states formula
    winning_states_bdd: Optional[object] = None

    def extract_transducer(self) -> Transducer[int]:
        """
        Extract a concrete transducer from the symbolic strategy.

        For each winning state Z, selects some Y where t(Z, Y) is true.
        """
        if self.winning_moves_bdd is None or self.winning_states_bdd is None:
            raise ValueError("Strategy BDDs not computed")

        bdd = self.bdd

        # Find all winning states
        winning_states: Set[int] = set()
        output_function: Dict[int, FrozenSet[str]] = {}
        transition_function: Dict[tuple[int, FrozenSet[str]], int] = {}
        terminal_states: Set[int] = set()

        # Enumerate winning state assignments
        state_assignments = list(bdd.pick_iter(self.winning_states_bdd, self.state_vars))

        for i, state_assign in enumerate(state_assignments):
            winning_states.add(i)

            # Find a winning output for this state
            state_bdd = self._assignment_to_bdd(state_assign)
            moves_for_state = self.winning_moves_bdd & state_bdd

            if moves_for_state == bdd.false:
                # Terminal state
                terminal_states.add(i)
                output_function[i] = frozenset()
                continue

            # Pick a winning output
            output_picks = list(bdd.pick_iter(moves_for_state, self.output_vars))
            if output_picks:
                output_assign = output_picks[0]
                output = frozenset(v for v, val in output_assign.items() if val)
                output_function[i] = output
            else:
                terminal_states.add(i)
                output_function[i] = frozenset()

        # Note: transition function requires more complex extraction
        # For simplicity, we provide a basic implementation
        initial_state = 0 if winning_states else -1

        return Transducer(
            states=winning_states,
            initial_state=initial_state,
            output_function=output_function,
            transition_function=transition_function,
            input_vars=self.input_vars,
            output_vars=self.output_vars,
            terminal_states=terminal_states,
        )

    def _assignment_to_bdd(self, assignment: Dict[str, bool]) -> object:
        """Convert variable assignment to BDD."""
        result = self.bdd.true
        for var, val in assignment.items():
            if val:
                result = result & self.bdd.var(var)
            else:
                result = result & ~self.bdd.var(var)
        return result


@dataclass
class MultiPropertyStrategy:
    """
    Strategy for multi-property synthesis.

    Stores the winning relation over states and goal sets, and allows
    extracting strategies for specific goal combinations.
    """

    bdd: BDD
    state_vars: List[str]
    goal_vars: List[str]
    output_vars: List[str]
    input_vars: List[str]

    # w(Z, K): winning relation formula
    winning_relation_bdd: Optional[object] = None

    # t(Z, Y, K): winning moves formula
    winning_moves_bdd: Optional[object] = None

    def get_maximal_realizable_goals(self) -> List[FrozenSet[int]]:
        """
        Find maximal realizable goal sets from the initial state.

        Returns:
            List of maximal realizable goal sets (as sets of goal indices).
        """
        if self.winning_relation_bdd is None:
            return []

        bdd = self.bdd

        # Get winning relation at initial state
        # (Need initial state BDD - assuming it's encoded in state_vars as all-false)
        initial_bdd = bdd.true
        for sv in self.state_vars:
            initial_bdd = initial_bdd & ~bdd.var(sv)

        winning_at_initial = self.winning_relation_bdd & initial_bdd

        if winning_at_initial == bdd.false:
            return []

        # Enumerate all satisfying goal assignments
        goal_sets: List[FrozenSet[int]] = []
        for goal_assign in bdd.pick_iter(winning_at_initial, self.goal_vars):
            goals = frozenset(
                i for i, gv in enumerate(self.goal_vars) if goal_assign.get(gv, False)
            )
            goal_sets.append(goals)

        # Filter to maximal sets
        maximal: List[FrozenSet[int]] = []
        for gs in goal_sets:
            is_maximal = True
            for other in goal_sets:
                if gs < other:  # gs is strict subset of other
                    is_maximal = False
                    break
            if is_maximal and gs not in maximal:
                maximal.append(gs)

        return maximal

    def extract_strategy_for_goals(
        self, goal_indices: FrozenSet[int]
    ) -> SymbolicStrategy:
        """
        Extract a strategy for achieving a specific set of goals.

        Args:
            goal_indices: Set of goal indices to achieve.

        Returns:
            SymbolicStrategy for the specified goals.
        """
        if self.winning_moves_bdd is None:
            raise ValueError("Winning moves not computed")

        bdd = self.bdd

        # Fix goal variables to the specified goals
        goal_assignment = bdd.true
        for i, gv in enumerate(self.goal_vars):
            if i in goal_indices:
                goal_assignment = goal_assignment & bdd.var(gv)
            else:
                goal_assignment = goal_assignment & ~bdd.var(gv)

        # Project winning relation and moves to these goals
        winning_states = bdd.exist(
            self.goal_vars, self.winning_relation_bdd & goal_assignment
        )
        winning_moves = bdd.exist(
            self.goal_vars, self.winning_moves_bdd & goal_assignment
        )

        return SymbolicStrategy(
            bdd=bdd,
            state_vars=self.state_vars,
            output_vars=self.output_vars,
            input_vars=self.input_vars,
            winning_moves_bdd=winning_moves,
            winning_states_bdd=winning_states,
        )
