"""
Multi-Property LTLf Synthesis

This is the main contribution implementing the algorithm from
"Multi-Property Synthesis" (Weinhuber et al., 2026).

Key insight: Instead of enumerating all 2^n subsets of n properties,
we compute in ONE fixed-point the relation between states and realizable
goal sets, exploiting monotonicity for compact BDD representation.

The algorithm from Section 5.2:
    w₀(Z, K) := ⋀ᵢ (kᵢ ⇒ fᵢ(Zᵢ))
    tᵢ₊₁(Z, Y, K) ≡ tᵢ(Z, Y, K) ∨ (¬wᵢ(Z, K) ∧ ∀X. wᵢ(η(X, Y, Z), K))
    wᵢ₊₁(Z, K) ≡ ∃Y. tᵢ₊₁(Z, Y, K)

The monotonicity is captured by the implication structure in w₀:
if w(Z, K) holds for some K, it also holds for all subsets of K.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import FrozenSet, List, Optional, Set, Tuple
import time

try:
    from dd.autoref import BDD
except ImportError:
    from dd.bdd import BDD  # type: ignore

from multisynth.ltlf.syntax import LTLfFormula
from multisynth.synthesis.game_arena import SymbolicProductArena
from multisynth.synthesis.strategy import MultiPropertyStrategy


@dataclass
class MultiPropertyResult:
    """Result of multi-property synthesis."""

    # Is at least one non-empty goal set realizable?
    any_realizable: bool

    # Maximal realizable goal sets from initial state
    maximal_realizable_sets: List[FrozenSet[int]]

    # The full winning relation w(Z, K)
    winning_relation_bdd: Optional[object] = None

    # The winning moves t(Z, Y, K)
    winning_moves_bdd: Optional[object] = None

    # Multi-property strategy for extracting per-goal-set strategies
    strategy: Optional[MultiPropertyStrategy] = None

    # Statistics
    iterations: int = 0
    elapsed_time: float = 0.0


@dataclass
class MultiPropertySynthesizer:
    """
    Symbolic multi-property LTLf synthesizer.

    This implements the algorithm from Section 5.2 of the paper.
    Given n LTLf properties Φ = {φ₁, ..., φₙ}, computes:
    - Which subsets of Φ are realizable from each state
    - Maximal realizable sets from the initial state
    - Winning strategies for any realizable goal combination

    The key innovation is using Boolean goal variables K = {k₁, ..., kₙ}
    to represent goal sets symbolically, with implication structure
    capturing monotonicity: if a goal set is realizable, so are all subsets.
    """

    input_vars: List[str]
    output_vars: List[str]
    bdd: BDD = field(default_factory=BDD)

    # Formulas (set during synthesis)
    _formulas: List[LTLfFormula] = field(default_factory=list, repr=False)
    _arena: Optional[SymbolicProductArena] = field(default=None, repr=False)

    def synthesize(self, formulas: List[LTLfFormula]) -> MultiPropertyResult:
        """
        Perform multi-property synthesis.

        Args:
            formulas: List of LTLf properties Φ = {φ₁, ..., φₙ}.

        Returns:
            MultiPropertyResult with maximal realizable sets and strategies.
        """
        start_time = time.perf_counter()

        self._formulas = formulas
        n = len(formulas)

        if n == 0:
            return MultiPropertyResult(
                any_realizable=False,
                maximal_realizable_sets=[],
                elapsed_time=time.perf_counter() - start_time,
            )

        # Build symbolic product arena
        self._arena = SymbolicProductArena.from_formulas(
            formulas, self.input_vars, self.output_vars, self.bdd
        )

        # Run the multi-property fixed-point computation
        w, t, iterations = self._compute_multi_property_winning_region()

        # Find maximal realizable sets from initial state
        maximal_sets = self._find_maximal_realizable_sets(w)

        elapsed = time.perf_counter() - start_time

        # Build strategy object
        strategy = MultiPropertyStrategy(
            bdd=self.bdd,
            state_vars=self._arena.all_state_vars,
            goal_vars=self._arena.goal_vars,
            output_vars=self.output_vars,
            input_vars=self.input_vars,
            winning_relation_bdd=w,
            winning_moves_bdd=t,
        )

        return MultiPropertyResult(
            any_realizable=len(maximal_sets) > 0 and any(len(s) > 0 for s in maximal_sets),
            maximal_realizable_sets=maximal_sets,
            winning_relation_bdd=w,
            winning_moves_bdd=t,
            strategy=strategy,
            iterations=iterations,
            elapsed_time=elapsed,
        )

    def _compute_multi_property_winning_region(
        self,
    ) -> Tuple[object, object, int]:
        """
        Compute the multi-property winning relation.

        This is Algorithm 1 from the paper:
            w₀(Z, K) := ⋀ᵢ (kᵢ ⇒ fᵢ(Zᵢ))
            tᵢ₊₁(Z, Y, K) ≡ tᵢ(Z, Y, K) ∨ (¬wᵢ(Z, K) ∧ ∀X. wᵢ(η(X, Y, Z), K))
            wᵢ₊₁(Z, K) ≡ ∃Y. tᵢ₊₁(Z, Y, K)

        Returns:
            Tuple of (w(Z,K), t(Z,Y,K), iterations).
        """
        if self._arena is None:
            raise ValueError("Arena not initialized")

        bdd = self.bdd
        arena = self._arena

        # Initialize w₀(Z, K) := ⋀ᵢ (kᵢ ⇒ fᵢ(Zᵢ))
        # This captures: state Z satisfies all goals in K
        w = arena.build_initial_winning_formula()

        # t₀(Z, Y, K) = w₀(Z, K) (doesn't depend on Y initially)
        t = w

        iterations = 0
        # Upper bound: |S×| states times 2^|Φ| goal combinations
        # In practice, converges much faster due to BDD compaction
        max_iterations = 10000  # Practical limit

        while iterations < max_iterations:
            iterations += 1

            # Compute controllable predecessor:
            # ∀X. wᵢ(η(X, Y, Z), K)
            pre_c = self._compute_multi_predecessor(w, arena)

            # New winning moves:
            # tᵢ₊₁(Z, Y, K) ≡ tᵢ(Z, Y, K) ∨ (¬wᵢ(Z, K) ∧ pre_c)
            not_yet_winning = ~w
            additional_moves = not_yet_winning & pre_c
            t_new = t | additional_moves

            # New winning states:
            # wᵢ₊₁(Z, K) ≡ ∃Y. tᵢ₊₁(Z, Y, K)
            w_new = bdd.exist(self.output_vars, t_new)

            # Check for fixed point
            if w_new == w:
                break

            w = w_new
            t = t_new

        return w, t, iterations

    def _compute_multi_predecessor(
        self, target: object, arena: SymbolicProductArena
    ) -> object:
        """
        Compute the multi-property controllable predecessor.

        For multi-property synthesis, this computes:
        PreMC(E) = {(s, C) | ∃Y ∈ 2^Y. ∀X ∈ 2^X. (δ×(s, Y∪X), C) ∈ E}

        Symbolically: ∃Y. ∀X. target[Z ← η(X, Y, Z)]

        Note: The K variables are NOT quantified - they flow through,
        which preserves the monotonicity structure.

        Args:
            target: Target relation BDD w(Z, K).
            arena: Product arena.

        Returns:
            BDD representing the predecessor (Z, Y, K) tuples.
        """
        bdd = self.bdd

        if arena.transition_bdd is None:
            return bdd.false

        # Step 1: Rename Z to Z' in target to get target(Z', K)
        rename_to_next = {}
        for prop_state_vars, prop_next_vars in zip(
            arena.state_vars_per_property, arena.next_state_vars_per_property
        ):
            for sv, nsv in zip(prop_state_vars, prop_next_vars):
                rename_to_next[sv] = nsv

        target_next = bdd.let(rename_to_next, target)

        # Step 2: Conjoin with transition relation
        # This gives us (Z, X, Y, Z', K) where Z' satisfies target for goals K
        valid_transitions = arena.transition_bdd & target_next

        # Step 3: Existentially quantify out Z' (next-state variables)
        # Result: (Z, X, Y, K) such that this move leads to a state satisfying K
        valid_moves = bdd.exist(arena.all_next_state_vars, valid_transitions)

        # Step 4: Universal quantification over X
        # ∀X. valid_moves(Z, X, Y, K)
        # We need: for ALL environment choices X, the move (Z, Y) works for goals K
        not_valid = ~valid_moves
        some_bad_x = bdd.exist(self.input_vars, not_valid)
        all_x_valid = ~some_bad_x

        # Result is (Z, Y, K) where agent can force progress toward K
        return all_x_valid

    def _find_maximal_realizable_sets(
        self, winning_relation: object
    ) -> List[FrozenSet[int]]:
        """
        Find maximal realizable goal sets from the initial state.

        Given w(Z, K), find maximal K where w(Z₀, K) holds.

        Args:
            winning_relation: The winning relation BDD w(Z, K).

        Returns:
            List of maximal realizable goal sets.
        """
        if self._arena is None:
            return []

        bdd = self.bdd
        arena = self._arena

        # Restrict to initial state
        initial_state_bdd = arena.initial_bdd
        if initial_state_bdd is None:
            return []

        winning_at_initial = winning_relation & initial_state_bdd

        if winning_at_initial == bdd.false:
            return [frozenset()]  # Only empty set is realizable

        # Existentially quantify out state variables to get winning goal sets
        winning_goals = bdd.exist(arena.all_state_vars, winning_at_initial)

        if winning_goals == bdd.false:
            return [frozenset()]

        # Enumerate all satisfying goal assignments
        all_realizable: List[FrozenSet[int]] = []
        try:
            for goal_assign in bdd.pick_iter(winning_goals, arena.goal_vars):
                goals = frozenset(
                    i
                    for i, gv in enumerate(arena.goal_vars)
                    if goal_assign.get(gv, False)
                )
                all_realizable.append(goals)
        except Exception:
            # BDD iteration may fail for complex formulas
            # Fall back to checking individual goal combinations
            all_realizable = self._enumerate_realizable_sets(winning_goals)

        # Filter to maximal sets
        maximal: List[FrozenSet[int]] = []
        for gs in all_realizable:
            is_maximal = True
            for other in all_realizable:
                if gs < other:  # gs is strict subset
                    is_maximal = False
                    break
            if is_maximal and gs not in maximal:
                maximal.append(gs)

        # Sort by size (descending) for convenience
        maximal.sort(key=lambda s: -len(s))

        return maximal if maximal else [frozenset()]

    def _enumerate_realizable_sets(
        self, winning_goals: object
    ) -> List[FrozenSet[int]]:
        """Enumerate realizable goal sets by checking all combinations."""
        if self._arena is None:
            return []

        bdd = self.bdd
        arena = self._arena
        n = len(arena.goal_vars)

        realizable: List[FrozenSet[int]] = []

        # Check each possible goal combination
        for mask in range(2**n):
            goals = frozenset(i for i in range(n) if (mask >> i) & 1)

            # Build BDD for this goal assignment
            goal_bdd = bdd.true
            for i, gv in enumerate(arena.goal_vars):
                if i in goals:
                    goal_bdd = goal_bdd & bdd.var(gv)
                else:
                    goal_bdd = goal_bdd & ~bdd.var(gv)

            # Check if this goal set is realizable
            if (winning_goals & goal_bdd) != bdd.false:
                realizable.append(goals)

        return realizable


def multi_synthesize(
    formulas: List[LTLfFormula],
    input_vars: List[str],
    output_vars: List[str],
) -> MultiPropertyResult:
    """
    Convenience function for multi-property synthesis.

    Args:
        formulas: List of LTLf formulas.
        input_vars: Environment input variables.
        output_vars: Agent output variables.

    Returns:
        MultiPropertyResult with maximal realizable sets and strategies.

    Example:
        >>> from multisynth import parse_ltlf, multi_synthesize
        >>> phi1 = parse_ltlf("F goal1")
        >>> phi2 = parse_ltlf("F goal2")
        >>> phi3 = parse_ltlf("G !bad")
        >>> result = multi_synthesize([phi1, phi2, phi3], ["x"], ["goal1", "goal2", "bad"])
        >>> print(result.maximal_realizable_sets)
    """
    synthesizer = MultiPropertySynthesizer(
        input_vars=input_vars,
        output_vars=output_vars,
    )
    return synthesizer.synthesize(formulas)


# Enumeration baseline for comparison
def enumerate_synthesize(
    formulas: List[LTLfFormula],
    input_vars: List[str],
    output_vars: List[str],
) -> MultiPropertyResult:
    """
    Baseline enumeration-based multi-property synthesis.

    This is the naive approach that the paper improves upon:
    enumerate all 2^n subsets, check each one, prune supersets
    of unrealizable sets.

    Args:
        formulas: List of LTLf formulas.
        input_vars: Environment input variables.
        output_vars: Agent output variables.

    Returns:
        MultiPropertyResult (without full BDD strategy).
    """
    from multisynth.synthesis.single_property import SinglePropertySynthesizer
    from multisynth.ltlf.syntax import And

    start_time = time.perf_counter()
    n = len(formulas)

    # Track which subsets are realizable
    realizable_sets: List[FrozenSet[int]] = []
    unrealizable_sets: Set[FrozenSet[int]] = set()

    synthesizer = SinglePropertySynthesizer(
        input_vars=input_vars,
        output_vars=output_vars,
    )

    # Enumerate subsets from largest to smallest (for efficient pruning)
    for size in range(n, -1, -1):
        from itertools import combinations

        for combo in combinations(range(n), size):
            goal_set = frozenset(combo)

            # Check if any superset is already known unrealizable
            # (If superset unrealizable, this subset might still be realizable)
            # Check if this exact set is subsumed by known realizable
            skip = False
            for real_set in realizable_sets:
                if goal_set <= real_set:
                    # Already covered by a larger realizable set
                    skip = True
                    break

            if skip:
                realizable_sets.append(goal_set)
                continue

            # Build conjunction of formulas in this subset
            if len(goal_set) == 0:
                # Empty set is always realizable
                realizable_sets.append(goal_set)
                continue

            formula_list = [formulas[i] for i in sorted(goal_set)]
            if len(formula_list) == 1:
                conj_formula = formula_list[0]
            else:
                conj_formula = formula_list[0]
                for f in formula_list[1:]:
                    conj_formula = And(conj_formula, f)

            # Synthesize
            result = synthesizer.synthesize(conj_formula)

            if result.realizable:
                realizable_sets.append(goal_set)
            else:
                unrealizable_sets.add(goal_set)

    # Filter to maximal sets
    maximal: List[FrozenSet[int]] = []
    for gs in realizable_sets:
        is_maximal = True
        for other in realizable_sets:
            if gs < other:
                is_maximal = False
                break
        if is_maximal and gs not in maximal:
            maximal.append(gs)

    maximal.sort(key=lambda s: -len(s))

    elapsed = time.perf_counter() - start_time

    return MultiPropertyResult(
        any_realizable=len(maximal) > 0 and any(len(s) > 0 for s in maximal),
        maximal_realizable_sets=maximal,
        elapsed_time=elapsed,
    )
