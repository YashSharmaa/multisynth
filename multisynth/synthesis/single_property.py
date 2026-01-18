"""
Single-Property LTLf Synthesis

Implements the standard symbolic LTLf synthesis algorithm based on
Zhu et al. (2017) and De Giacomo & Vardi (2015).

The algorithm computes the winning region via fixed-point iteration:
    Win₀ := F
    Winᵢ₊₁ := Winᵢ ∪ PreC(Winᵢ)

where PreC(E) = {s | ∃Y.∀X. δ(s, Y∪X) ∈ E}
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import time

try:
    from dd.autoref import BDD
except ImportError:
    from dd.bdd import BDD  # type: ignore

from multisynth.ltlf.syntax import LTLfFormula
from multisynth.synthesis.game_arena import SymbolicGameArena
from multisynth.synthesis.strategy import SymbolicStrategy


@dataclass
class SynthesisResult:
    """Result of a synthesis computation."""

    realizable: bool
    strategy: Optional[SymbolicStrategy] = None
    winning_states_bdd: Optional[object] = None
    winning_moves_bdd: Optional[object] = None
    iterations: int = 0
    elapsed_time: float = 0.0


@dataclass
class SinglePropertySynthesizer:
    """
    Symbolic LTLf synthesizer for single properties.

    Implements the algorithm from Section 5.1 of the paper:
    - Maintain winning-state formula w(Z) and winning-move formula t(Z, Y)
    - Initialize with accepting condition
    - Iterate until fixed point
    """

    input_vars: List[str]
    output_vars: List[str]
    bdd: BDD = field(default_factory=BDD)

    # Internal state
    _arena: Optional[SymbolicGameArena] = field(default=None, repr=False)

    def synthesize(self, formula: LTLfFormula) -> SynthesisResult:
        """
        Synthesize a winning strategy for the given LTLf formula.

        Args:
            formula: The LTLf specification.

        Returns:
            SynthesisResult containing realizability and strategy.
        """
        start_time = time.perf_counter()

        # Build symbolic game arena
        self._arena = SymbolicGameArena.from_formula(
            formula, self.input_vars, self.output_vars, self.bdd
        )

        # Run fixed-point computation
        w, t, iterations = self._compute_winning_region()

        # Check if initial state is winning
        initial_bdd = self._arena.initial_bdd
        realizable = (w & initial_bdd) != self.bdd.false

        elapsed = time.perf_counter() - start_time

        strategy = None
        if realizable:
            strategy = SymbolicStrategy(
                bdd=self.bdd,
                state_vars=self._arena.state_vars,
                output_vars=self.output_vars,
                input_vars=self.input_vars,
                winning_moves_bdd=t,
                winning_states_bdd=w,
            )

        return SynthesisResult(
            realizable=realizable,
            strategy=strategy,
            winning_states_bdd=w,
            winning_moves_bdd=t,
            iterations=iterations,
            elapsed_time=elapsed,
        )

    def _compute_winning_region(self) -> Tuple[object, object, int]:
        """
        Compute the winning region via symbolic fixed-point.

        Returns:
            Tuple of (winning_states_bdd, winning_moves_bdd, iterations).
        """
        if self._arena is None:
            raise ValueError("Arena not initialized")

        bdd = self.bdd
        arena = self._arena

        # Initialize with accepting condition
        # t₀(Z, Y) ≡ f(Z) and w₀(Z) ≡ f(Z)
        f = arena.accepting_bdd
        if f is None:
            f = bdd.false

        w = f
        t = f  # t₀ doesn't depend on Y, but we treat it as t(Z, Y)

        iterations = 0
        max_iterations = arena.num_states + 1

        while iterations < max_iterations:
            iterations += 1

            # Compute new winning moves:
            # tᵢ₊₁(Z, Y) ≡ tᵢ(Z, Y) ∨ (¬wᵢ(Z) ∧ ∀X. wᵢ(η(X, Y, Z)))
            new_moves = self._compute_predecessor(w, arena)
            not_already_winning = ~w
            additional_moves = not_already_winning & new_moves

            t_new = t | additional_moves

            # Compute new winning states:
            # wᵢ₊₁(Z) ≡ ∃Y. tᵢ₊₁(Z, Y)
            w_new = bdd.exist(self.output_vars, t_new)

            # Check for fixed point
            if w_new == w:
                break

            w = w_new
            t = t_new

        return w, t, iterations

    def _compute_predecessor(self, target: object, arena: SymbolicGameArena) -> object:
        """
        Compute the controllable predecessor.

        PreC(E) = {s | ∃Y.∀X. δ(s, Y∪X) ∈ E}

        Symbolically: ∃Y. ∀X. E[Z ← η(X, Y, Z)]

        Args:
            target: Target set BDD (E).
            arena: Game arena.

        Returns:
            BDD representing PreC(E).
        """
        bdd = self.bdd

        if arena.transition_bdd is None:
            return bdd.false

        # We need to compute: ∃Y. ∀X. successor_in_target
        # where successor_in_target means: if we take action Y and env plays X,
        # the resulting state is in target

        # Step 1: Compute successor relation with target
        # transition_bdd encodes (Z, X, Y, Z')
        # target encodes Z
        # We need target[Z ← Z'] (rename state vars to next-state vars)
        rename_to_next = {
            sv: nsv for sv, nsv in zip(arena.state_vars, arena.next_state_vars)
        }
        target_next = bdd.let(rename_to_next, target)

        # Step 2: Conjoin transition with target condition on successor
        # (Z, X, Y) such that for this transition, Z' ∈ target
        valid_transitions = arena.transition_bdd & target_next

        # Step 3: Existentially quantify out next-state variables
        # This gives us (Z, X, Y) pairs that lead to target
        valid_moves = bdd.exist(arena.next_state_vars, valid_transitions)

        # Step 4: For each (Z, Y), check if ALL X lead to target
        # ∀X. valid_moves(Z, X, Y)
        # This is equivalent to: ¬∃X. ¬valid_moves(Z, X, Y)

        # For universal quantification over X:
        # We need to check that for EVERY X value, the move is valid
        # ∀X. φ ≡ ¬∃X. ¬φ
        not_valid = ~valid_moves
        some_bad_x = bdd.exist(self.input_vars, not_valid)
        all_x_valid = ~some_bad_x

        # Step 5: Existentially quantify Y to get winning states
        # But we want to return the moves, not just states
        # So we return the (Z, Y) pairs where ∀X the move works
        return all_x_valid


def synthesize(
    formula: LTLfFormula,
    input_vars: List[str],
    output_vars: List[str],
) -> SynthesisResult:
    """
    Convenience function for single-property synthesis.

    Args:
        formula: LTLf formula to synthesize.
        input_vars: Environment input variables.
        output_vars: Agent output variables.

    Returns:
        SynthesisResult with realizability and strategy.
    """
    synthesizer = SinglePropertySynthesizer(
        input_vars=input_vars,
        output_vars=output_vars,
    )
    return synthesizer.synthesize(formula)
