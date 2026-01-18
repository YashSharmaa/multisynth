"""
Command-line interface for MultiSynth.

Usage:
    multisynth --help
    multisynth synthesize -f "F goal1" -f "F goal2" -i x -o goal1 -o goal2
    multisynth benchmark --family chain --depth 3 --goals 4
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import List, Optional

from multisynth.ltlf.parser import parse_ltlf, ParseError, LexerError
from multisynth.synthesis.multi_property import (
    MultiPropertySynthesizer,
    multi_synthesize,
    enumerate_synthesize,
)
from multisynth.benchmarks.generators import (
    generate_chain_benchmark,
    generate_until_benchmark,
    generate_next_benchmark,
    generate_counter_benchmark,
    generate_robotnav_benchmark,
    generate_all_benchmarks,
)


def synthesize_command(args: argparse.Namespace) -> int:
    """Run multi-property synthesis."""
    # Parse formulas
    formulas = []
    for formula_str in args.formulas:
        try:
            formula = parse_ltlf(formula_str)
            formulas.append(formula)
        except (ParseError, LexerError) as e:
            print(f"Error parsing formula '{formula_str}': {e}", file=sys.stderr)
            return 1

    if not formulas:
        print("Error: At least one formula is required", file=sys.stderr)
        return 1

    # Run synthesis
    print(f"Running multi-property synthesis with {len(formulas)} properties...")
    print(f"Input variables: {args.inputs}")
    print(f"Output variables: {args.outputs}")
    print()

    result = multi_synthesize(formulas, args.inputs, args.outputs)

    # Print results
    print("=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Realizable: {result.any_realizable}")
    print(f"Iterations: {result.iterations}")
    print(f"Time: {result.elapsed_time:.4f} seconds")
    print()
    print("Maximal realizable goal sets:")
    for i, goal_set in enumerate(result.maximal_realizable_sets):
        if goal_set:
            goals_str = ", ".join(f"phi{j+1}" for j in sorted(goal_set))
            print(f"  {i+1}. {{{goals_str}}}")
        else:
            print(f"  {i+1}. {{}} (empty set)")

    if args.compare:
        print()
        print("Running enumeration baseline for comparison...")
        enum_result = enumerate_synthesize(formulas, args.inputs, args.outputs)
        print(f"Enumeration time: {enum_result.elapsed_time:.4f} seconds")
        speedup = enum_result.elapsed_time / max(result.elapsed_time, 0.0001)
        print(f"Speedup: {speedup:.2f}x")

    return 0


def benchmark_command(args: argparse.Namespace) -> int:
    """Run benchmarks."""
    if args.family == "all":
        benchmarks = generate_all_benchmarks()
    elif args.family == "chain":
        benchmarks = [generate_chain_benchmark(args.depth, args.goals)]
    elif args.family == "until":
        benchmarks = [generate_until_benchmark(args.depth, args.goals)]
    elif args.family == "next":
        benchmarks = [generate_next_benchmark(args.depth, args.goals)]
    elif args.family == "counter":
        benchmarks = [generate_counter_benchmark(args.bits, args.policies)]
    elif args.family == "robotnav":
        benchmarks = [generate_robotnav_benchmark(args.grid, args.targets)]
    else:
        print(f"Unknown benchmark family: {args.family}", file=sys.stderr)
        return 1

    print(f"Running {len(benchmarks)} benchmark(s)...")
    print()
    print(f"{'Benchmark':<30} {'Props':>6} {'MPSynth (s)':>12} {'Enum (s)':>12} {'Speedup':>10}")
    print("-" * 75)

    for bench in benchmarks:
        # Run multi-property synthesis
        mp_result = multi_synthesize(
            bench.formulas, bench.input_vars, bench.output_vars
        )

        # Run enumeration baseline
        enum_result = enumerate_synthesize(
            bench.formulas, bench.input_vars, bench.output_vars
        )

        speedup = enum_result.elapsed_time / max(mp_result.elapsed_time, 0.0001)

        print(
            f"{bench.name:<30} {bench.num_properties:>6} "
            f"{mp_result.elapsed_time:>12.4f} {enum_result.elapsed_time:>12.4f} "
            f"{speedup:>9.2f}x"
        )

    return 0


def parse_command(args: argparse.Namespace) -> int:
    """Parse and display formula AST."""
    try:
        formula = parse_ltlf(args.formula)
        print(f"Input:  {args.formula}")
        print(f"Parsed: {formula}")
        print(f"Repr:   {repr(formula)}")
        print(f"Atoms:  {formula.atoms}")
        print(f"Size:   {formula.size}")
    except (ParseError, LexerError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        prog="multisynth",
        description="Symbolic Multi-Property LTLf Synthesis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Synthesize with two properties
  multisynth synthesize -f "F goal1" -f "F goal2" -i x -o goal1 -o goal2

  # Run a benchmark
  multisynth benchmark --family chain --depth 3 --goals 4

  # Parse a formula
  multisynth parse "G (req -> F ack)"
""",
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Synthesize command
    synth_parser = subparsers.add_parser(
        "synthesize", aliases=["synth"], help="Run multi-property synthesis"
    )
    synth_parser.add_argument(
        "-f", "--formula", dest="formulas", action="append", default=[],
        help="LTLf formula (can be specified multiple times)"
    )
    synth_parser.add_argument(
        "-i", "--input", dest="inputs", action="append", default=[],
        help="Input variable (environment-controlled)"
    )
    synth_parser.add_argument(
        "-o", "--output", dest="outputs", action="append", default=[],
        help="Output variable (agent-controlled)"
    )
    synth_parser.add_argument(
        "-c", "--compare", action="store_true",
        help="Compare with enumeration baseline"
    )
    synth_parser.set_defaults(func=synthesize_command)

    # Benchmark command
    bench_parser = subparsers.add_parser(
        "benchmark", aliases=["bench"], help="Run benchmarks"
    )
    bench_parser.add_argument(
        "--family", choices=["chain", "until", "next", "counter", "robotnav", "all"],
        default="chain", help="Benchmark family"
    )
    bench_parser.add_argument("--depth", type=int, default=3, help="Depth parameter")
    bench_parser.add_argument("--goals", type=int, default=4, help="Number of goals")
    bench_parser.add_argument("--bits", type=int, default=3, help="Counter bits")
    bench_parser.add_argument("--policies", type=int, default=4, help="Counter policies")
    bench_parser.add_argument("--grid", type=int, default=3, help="Grid size")
    bench_parser.add_argument("--targets", type=int, default=4, help="Number of targets")
    bench_parser.set_defaults(func=benchmark_command)

    # Parse command
    parse_parser = subparsers.add_parser("parse", help="Parse an LTLf formula")
    parse_parser.add_argument("formula", help="LTLf formula to parse")
    parse_parser.set_defaults(func=parse_command)

    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
