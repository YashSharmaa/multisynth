#!/usr/bin/env python3
"""
Benchmark Comparison Example

Compares the multi-property synthesis algorithm against the naive
enumeration baseline, demonstrating the speedup achieved by the
symbolic fixed-point approach.
"""

import time
from multisynth.synthesis.multi_property import multi_synthesize, enumerate_synthesize
from multisynth.benchmarks.generators import (
    generate_chain_benchmark,
    generate_until_benchmark,
    generate_counter_benchmark,
)


def run_comparison(benchmark):
    """Run both algorithms and compare results."""
    print(f"\n{'='*60}")
    print(f"Benchmark: {benchmark.name}")
    print(f"Properties: {benchmark.num_properties}")
    print(f"Description: {benchmark.description}")
    print("=" * 60)

    # Run multi-property synthesis
    print("\n[1] Multi-Property Synthesis (our approach)...")
    mp_result = multi_synthesize(
        benchmark.formulas,
        benchmark.input_vars,
        benchmark.output_vars,
    )
    print(f"    Time: {mp_result.elapsed_time:.4f} seconds")
    print(f"    Iterations: {mp_result.iterations}")
    print(f"    Maximal sets found: {len(mp_result.maximal_realizable_sets)}")

    # Run enumeration baseline
    print("\n[2] Enumeration Baseline...")
    enum_result = enumerate_synthesize(
        benchmark.formulas,
        benchmark.input_vars,
        benchmark.output_vars,
    )
    print(f"    Time: {enum_result.elapsed_time:.4f} seconds")
    print(f"    Maximal sets found: {len(enum_result.maximal_realizable_sets)}")

    # Compare
    speedup = enum_result.elapsed_time / max(mp_result.elapsed_time, 0.0001)
    print(f"\n>>> SPEEDUP: {speedup:.2f}x")

    # Verify results match
    mp_sets = set(frozenset(s) for s in mp_result.maximal_realizable_sets)
    enum_sets = set(frozenset(s) for s in enum_result.maximal_realizable_sets)

    if mp_sets == enum_sets:
        print(">>> Results MATCH ✓")
    else:
        print(">>> Results DIFFER (may be due to different maximality handling)")
        print(f"    MP:   {mp_sets}")
        print(f"    Enum: {enum_sets}")

    return mp_result.elapsed_time, enum_result.elapsed_time, speedup


def main():
    print("=" * 60)
    print("MultiSynth: Algorithm Comparison")
    print("=" * 60)
    print("""
This script compares our symbolic multi-property synthesis algorithm
against the naive enumeration baseline that checks each subset
of goals separately.

The paper shows speedups of up to 2 orders of magnitude on large
benchmarks. Small benchmarks may show smaller differences due to
BDD overhead.
""")

    benchmarks = [
        generate_chain_benchmark(depth=2, num_goals=3),
        generate_chain_benchmark(depth=3, num_goals=4),
        generate_until_benchmark(depth=3, num_goals=3),
        generate_until_benchmark(depth=4, num_goals=4),
        generate_counter_benchmark(bits=2, num_policies=3),
        generate_counter_benchmark(bits=3, num_policies=4),
    ]

    results = []
    for bench in benchmarks:
        try:
            mp_time, enum_time, speedup = run_comparison(bench)
            results.append((bench.name, mp_time, enum_time, speedup))
        except Exception as e:
            print(f"\nError on {bench.name}: {e}")
            continue

    # Summary table
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"\n{'Benchmark':<25} {'MPSynth':>10} {'Enum':>10} {'Speedup':>10}")
    print("-" * 55)
    for name, mp_time, enum_time, speedup in results:
        print(f"{name:<25} {mp_time:>10.4f} {enum_time:>10.4f} {speedup:>9.2f}x")

    total_mp = sum(r[1] for r in results)
    total_enum = sum(r[2] for r in results)
    avg_speedup = sum(r[3] for r in results) / len(results) if results else 0

    print("-" * 55)
    print(f"{'TOTAL':<25} {total_mp:>10.4f} {total_enum:>10.4f}")
    print(f"{'AVERAGE SPEEDUP':<25} {'':<10} {'':<10} {avg_speedup:>9.2f}x")


if __name__ == "__main__":
    main()
