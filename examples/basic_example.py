#!/usr/bin/env python3
"""
Basic Multi-Property Synthesis Example

This example demonstrates the core functionality of MultiSynth:
finding maximal realizable goal sets when not all goals can be
achieved simultaneously.

Scenario: A robot must satisfy multiple competing objectives:
- Goal 1: Eventually reach region A
- Goal 2: Eventually reach region B
- Goal 3: Always avoid hazard zone

The environment controls obstacles that may make some combinations
of goals impossible to achieve together.
"""

from multisynth import (
    parse_ltlf,
    MultiPropertySynthesizer,
    Atom,
    Eventually,
    Always,
    Not,
    And,
)


def main():
    print("=" * 60)
    print("MultiSynth: Multi-Property LTLf Synthesis")
    print("=" * 60)
    print()

    # Define the properties
    # phi1: Eventually reach goal region A
    phi1 = Eventually(Atom("at_A"))

    # phi2: Eventually reach goal region B
    phi2 = Eventually(Atom("at_B"))

    # phi3: Always avoid the hazard zone
    phi3 = Always(Not(Atom("hazard")))

    formulas = [phi1, phi2, phi3]

    print("Properties:")
    print(f"  phi1: {phi1}  (Eventually reach A)")
    print(f"  phi2: {phi2}  (Eventually reach B)")
    print(f"  phi3: {phi3}  (Always avoid hazard)")
    print()

    # Define variables
    input_vars = ["obstacle"]  # Environment controls obstacles
    output_vars = ["at_A", "at_B", "hazard", "move"]  # Agent controls position

    print(f"Input variables (environment): {input_vars}")
    print(f"Output variables (agent): {output_vars}")
    print()

    # Run multi-property synthesis
    print("Running multi-property synthesis...")
    synthesizer = MultiPropertySynthesizer(
        input_vars=input_vars,
        output_vars=output_vars,
    )

    result = synthesizer.synthesize(formulas)

    # Display results
    print()
    print("=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Any goal realizable: {result.any_realizable}")
    print(f"Fixed-point iterations: {result.iterations}")
    print(f"Computation time: {result.elapsed_time:.4f} seconds")
    print()

    print("Maximal realizable goal sets:")
    for i, goal_set in enumerate(result.maximal_realizable_sets):
        if goal_set:
            goals = [f"phi{j+1}" for j in sorted(goal_set)]
            print(f"  Option {i+1}: {{{', '.join(goals)}}}")
            print(f"           = ", end="")
            descriptions = []
            for j in goal_set:
                if j == 0:
                    descriptions.append("reach A")
                elif j == 1:
                    descriptions.append("reach B")
                elif j == 2:
                    descriptions.append("avoid hazard")
            print(" + ".join(descriptions))
        else:
            print(f"  Option {i+1}: {{}} (only trivial behavior possible)")
    print()

    # Demonstrate strategy extraction for a specific goal set
    if result.maximal_realizable_sets and result.strategy:
        best_goals = result.maximal_realizable_sets[0]
        if best_goals:
            print(f"Best achievable: {{{', '.join(f'phi{j+1}' for j in sorted(best_goals))}}}")
            print()

    print("=" * 60)
    print("Interpretation:")
    print("=" * 60)
    print("""
The multi-property synthesis computes which combinations of goals
can be guaranteed against ALL possible environment behaviors.

Unlike single-property synthesis (all-or-nothing), this approach:
1. Finds ALL maximal realizable subsets in ONE fixed-point computation
2. Avoids exponential enumeration of 2^n goal subsets
3. Provides winning strategies for each realizable combination

Key insight: Monotonicity - if {phi1, phi2} is realizable, so is {phi1}.
This is captured compactly using BDD-based symbolic computation.
""")


if __name__ == "__main__":
    main()
