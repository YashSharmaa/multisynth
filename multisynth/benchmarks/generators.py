"""
Benchmark Generators

Generates parametric benchmark instances for evaluating multi-property
synthesis algorithms. Based on the benchmark families from the paper:

- chain: Long dependency chains between properties
- until: Nested Until operators
- next: Deep Next operator nesting
- counter: Counter game with conflicting policies
- robotnav: Robot navigation with spatial objectives
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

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
    Top,
)


@dataclass
class BenchmarkInstance:
    """A benchmark instance for multi-property synthesis."""

    name: str
    formulas: List[LTLfFormula]
    input_vars: List[str]
    output_vars: List[str]
    description: str = ""

    @property
    def num_properties(self) -> int:
        return len(self.formulas)


def generate_chain_benchmark(depth: int, num_goals: int) -> BenchmarkInstance:
    """
    Generate a chain benchmark with dependency chains between properties.

    Each property requires reaching a goal through a chain of states.
    Properties share some variables, creating conflicts.

    Args:
        depth: Length of each chain (number of Next operators).
        num_goals: Number of goal properties.

    Returns:
        BenchmarkInstance with chain formulas.
    """
    input_vars = [f"x{i}" for i in range(num_goals)]
    output_vars = [f"y{i}" for i in range(num_goals)]

    formulas = []
    for i in range(num_goals):
        # Property i: reach goal_i through a chain
        # F(y_i & X(y_i & X(... & X(goal_i))))
        goal = Atom(f"goal{i}")
        chain: LTLfFormula = goal

        for _ in range(depth):
            chain = And(Atom(output_vars[i]), Next(chain))

        formulas.append(Eventually(chain))

    return BenchmarkInstance(
        name=f"chain_{depth}_{num_goals}",
        formulas=formulas,
        input_vars=input_vars,
        output_vars=output_vars + [f"goal{i}" for i in range(num_goals)],
        description=f"Chain benchmark with depth {depth} and {num_goals} goals",
    )


def generate_until_benchmark(depth: int, num_goals: int) -> BenchmarkInstance:
    """
    Generate an Until benchmark with nested Until operators.

    Creates formulas of the form: a U (b U (c U ... U goal))

    Args:
        depth: Nesting depth of Until operators.
        num_goals: Number of goal properties.

    Returns:
        BenchmarkInstance with Until formulas.
    """
    input_vars = [f"x{i}" for i in range(num_goals)]
    output_vars = []

    for i in range(num_goals):
        for j in range(depth + 1):
            output_vars.append(f"p{i}_{j}")

    formulas = []
    for i in range(num_goals):
        # Build nested Until: p0 U (p1 U (p2 U ... U p_depth))
        props = [Atom(f"p{i}_{j}") for j in range(depth + 1)]

        formula: LTLfFormula = props[-1]
        for j in range(depth - 1, -1, -1):
            formula = Until(props[j], formula)

        formulas.append(formula)

    return BenchmarkInstance(
        name=f"until_{depth}_{num_goals}",
        formulas=formulas,
        input_vars=input_vars,
        output_vars=list(set(output_vars)),
        description=f"Until benchmark with depth {depth} and {num_goals} goals",
    )


def generate_next_benchmark(depth: int, num_goals: int) -> BenchmarkInstance:
    """
    Generate a Next benchmark with deep Next operator nesting.

    Creates formulas of the form: X X X ... X goal

    Args:
        depth: Number of Next operators.
        num_goals: Number of goal properties.

    Returns:
        BenchmarkInstance with Next formulas.
    """
    input_vars = [f"x{i}" for i in range(num_goals)]
    output_vars = [f"goal{i}" for i in range(num_goals)]

    formulas = []
    for i in range(num_goals):
        # X^depth goal_i
        formula: LTLfFormula = Atom(f"goal{i}")
        for _ in range(depth):
            formula = Next(formula)
        formulas.append(formula)

    return BenchmarkInstance(
        name=f"next_{depth}_{num_goals}",
        formulas=formulas,
        input_vars=input_vars,
        output_vars=output_vars,
        description=f"Next benchmark with depth {depth} and {num_goals} goals",
    )


def generate_counter_benchmark(bits: int, num_policies: int) -> BenchmarkInstance:
    """
    Generate a counter benchmark with conflicting increment policies.

    The agent controls a k-bit counter. The environment requests
    different increment/decrement policies that may conflict.

    Args:
        bits: Number of bits in the counter.
        num_policies: Number of conflicting policies.

    Returns:
        BenchmarkInstance with counter formulas.
    """
    # Counter state variables
    counter_vars = [f"c{i}" for i in range(bits)]

    # Environment request variables
    input_vars = [f"req{i}" for i in range(num_policies)]

    # Output: counter bits and done flag
    output_vars = counter_vars + ["done"]

    formulas = []
    for i in range(num_policies):
        # Policy i: when req_i, eventually reach a specific counter value
        target_val = (i + 1) % (2**bits)

        # Build target state formula
        target_formula: LTLfFormula = Top()
        for j in range(bits):
            bit_val = (target_val >> j) & 1
            if bit_val:
                target_formula = And(target_formula, Atom(counter_vars[j]))
            else:
                target_formula = And(target_formula, Not(Atom(counter_vars[j])))

        # Policy: req_i -> F(target & done)
        policy = Or(
            Not(Atom(f"req{i}")),
            Eventually(And(target_formula, Atom("done"))),
        )
        formulas.append(policy)

    return BenchmarkInstance(
        name=f"counter_{bits}_{num_policies}",
        formulas=formulas,
        input_vars=input_vars,
        output_vars=output_vars,
        description=f"Counter benchmark with {bits} bits and {num_policies} policies",
    )


def generate_robotnav_benchmark(
    grid_size: int, num_targets: int
) -> BenchmarkInstance:
    """
    Generate a robot navigation benchmark.

    Robot moves on a grid, must reach multiple target locations.
    Environment can block certain cells, creating conflicts.

    Args:
        grid_size: Size of the grid (grid_size x grid_size).
        num_targets: Number of target locations to reach.

    Returns:
        BenchmarkInstance with navigation formulas.
    """
    # Position variables (binary encoding)
    pos_bits = (grid_size - 1).bit_length() or 1
    x_vars = [f"x{i}" for i in range(pos_bits)]
    y_vars = [f"y{i}" for i in range(pos_bits)]

    # Movement commands
    output_vars = x_vars + y_vars + ["north", "south", "east", "west", "stay"]

    # Environment can block cells
    input_vars = [f"blocked{i}" for i in range(num_targets)]

    def pos_formula(x: int, y: int) -> LTLfFormula:
        """Create formula for being at position (x, y)."""
        formula: LTLfFormula = Top()
        for i in range(pos_bits):
            x_bit = (x >> i) & 1
            y_bit = (y >> i) & 1
            if x_bit:
                formula = And(formula, Atom(x_vars[i]))
            else:
                formula = And(formula, Not(Atom(x_vars[i])))
            if y_bit:
                formula = And(formula, Atom(y_vars[i]))
            else:
                formula = And(formula, Not(Atom(y_vars[i])))
        return formula

    formulas = []
    for i in range(num_targets):
        # Target i is at position (i % grid_size, i // grid_size)
        tx = i % grid_size
        ty = (i // grid_size) % grid_size

        # Goal: reach target i unless it's blocked
        # !blocked_i -> F(at_target_i)
        at_target = pos_formula(tx, ty)
        goal = Or(Atom(f"blocked{i}"), Eventually(at_target))
        formulas.append(goal)

    return BenchmarkInstance(
        name=f"robotnav_{grid_size}_{num_targets}",
        formulas=formulas,
        input_vars=input_vars,
        output_vars=output_vars,
        description=f"Robot navigation on {grid_size}x{grid_size} grid with {num_targets} targets",
    )


def generate_all_benchmarks() -> List[BenchmarkInstance]:
    """Generate all benchmark instances used in the paper evaluation."""
    benchmarks = []

    # Chain benchmarks
    for depth in [3, 4]:
        for num_goals in [2, 4, 6]:
            if depth * num_goals <= 24:  # Limit size
                benchmarks.append(generate_chain_benchmark(depth, num_goals))

    # Until benchmarks
    for depth in [3, 4, 5, 6]:
        for num_goals in [3, 4, 5, 6]:
            if depth * num_goals <= 30:
                benchmarks.append(generate_until_benchmark(depth, num_goals))

    # Next benchmarks
    for depth in [8, 10]:
        for num_goals in [3, 5, 7]:
            benchmarks.append(generate_next_benchmark(depth, num_goals))

    # Counter benchmarks
    for bits in [2, 3, 4, 5, 6]:
        for policies in [3, 4, 5]:
            benchmarks.append(generate_counter_benchmark(bits, policies))

    # Robot navigation
    for grid_size in [2, 3, 4, 5]:
        for num_targets in [10, 11, 12, 13, 14, 15, 16, 17]:
            if num_targets <= grid_size * grid_size:
                benchmarks.append(generate_robotnav_benchmark(grid_size, num_targets))

    return benchmarks
