<p align="center">
  <img src="logo.svg" alt="MultiSynth Logo" width="600"/>
</p>

<p align="center">
  <strong>Symbolic synthesis for LTLf specifications with multiple competing goals</strong><br>
  Find maximal realizable property sets in one pass
</p>

<p align="center">
  <a href="#installation">Installation</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#how-it-works">How It Works</a> •
  <a href="#api">API</a> •
  <a href="#benchmarks">Benchmarks</a>
</p>

---

## The Problem

In LTLf synthesis, you have temporal properties that an agent must satisfy against all environment behaviors. But what if you have **multiple properties** and **not all can be satisfied simultaneously**?

Traditional synthesis is all-or-nothing: succeed or fail. **MultiSynth** computes **which subsets of goals are achievable** in a single computation, avoiding exponential enumeration.

```
Properties: { φ₁: reach A,  φ₂: reach B,  φ₃: avoid hazard }

Traditional approach: Check 2³ = 8 subsets one by one 😰

MultiSynth: One fixed-point → All maximal realizable sets ⚡
```

## Installation

```bash
pip install multisynth
```

Or from source:
```bash
git clone https://github.com/multisynth/multisynth
cd multisynth
pip install -e ".[dev]"
```

## Quick Start

```python
from multisynth import parse_ltlf, MultiPropertySynthesizer

# Define competing goals
phi1 = parse_ltlf("F goal_a")      # Eventually reach A
phi2 = parse_ltlf("F goal_b")      # Eventually reach B
phi3 = parse_ltlf("G !hazard")     # Always avoid hazard

# Run multi-property synthesis
synth = MultiPropertySynthesizer(
    input_vars=["obstacle"],
    output_vars=["goal_a", "goal_b", "hazard"]
)
result = synth.synthesize([phi1, phi2, phi3])

# Get maximal achievable goal combinations
print(f"Realizable: {result.any_realizable}")
for goals in result.maximal_realizable_sets:
    print(f"  Can achieve: {goals}")
```

## How It Works

### The Key Insight

If goal set `{φ₁, φ₂}` is realizable, then so is `{φ₁}` (monotonicity). We exploit this with **Boolean goal variables** and **BDD-based symbolic computation**.

### The Algorithm

```
1. Build product arena G× tracking all goals simultaneously

2. Initialize: w₀(Z, K) := ⋀ᵢ (kᵢ ⇒ fᵢ(Zᵢ))
   └─ Encodes "state Z satisfies goals K" with implications capturing monotonicity

3. Fixed-point iteration:
   tᵢ₊₁(Z, Y, K) = tᵢ ∨ (¬wᵢ ∧ ∀X. wᵢ(η(X,Y,Z), K))
   wᵢ₊₁(Z, K) = ∃Y. tᵢ₊₁(Z, Y, K)

4. Result: w(Z, K) encodes ALL (state, goal-set) winning pairs
```

### Why It's Fast

| Approach | Synthesis Calls | Complexity |
|----------|----------------|------------|
| Enumeration | 2ⁿ | Exponential in #goals |
| **MultiSynth** | **1** | Single fixed-point |

Speedups of **10-100x** on benchmarks from the paper.

## API

### Formula Construction

```python
from multisynth import Atom, Not, And, Or, Next, Until, Eventually, Always

# Atomic propositions
a = Atom("a")
b = Atom("b")

# Boolean operators
neg_a = Not(a)           # ¬a
conj = And(a, b)         # a ∧ b
disj = Or(a, b)          # a ∨ b

# Operator overloading
conj = a & b             # a ∧ b
disj = a | b             # a ∨ b
neg = ~a                 # ¬a

# Temporal operators
next_a = Next(a)         # X a
until = Until(a, b)      # a U b
eventually = Eventually(a)  # F a (= true U a)
always = Always(a)       # G a (= ¬F¬a)
```

### Parsing Formulas

```python
from multisynth import parse_ltlf

phi = parse_ltlf("G (request -> F acknowledge)")
phi = parse_ltlf("(a U b) & F c")
phi = parse_ltlf("X X X goal")  # Three nested nexts
```

### Multi-Property Synthesis

```python
from multisynth import MultiPropertySynthesizer

synth = MultiPropertySynthesizer(
    input_vars=["x1", "x2"],      # Environment controls
    output_vars=["y1", "y2"]      # Agent controls
)

result = synth.synthesize([phi1, phi2, phi3])

# Results
result.any_realizable           # bool: any non-empty goal set achievable?
result.maximal_realizable_sets  # List[FrozenSet[int]]: maximal goal indices
result.iterations               # int: fixed-point iterations
result.elapsed_time             # float: seconds
result.strategy                 # MultiPropertyStrategy for extraction
```

### CLI

```bash
# Synthesize
multisynth synthesize -f "F a" -f "F b" -i x -o a -o b

# Run benchmarks
multisynth benchmark --family chain --depth 3 --goals 4

# Parse formula
multisynth parse "G (req -> F ack)"
```

## Benchmarks

Run the benchmark comparison:

```python
from multisynth.benchmarks import generate_chain_benchmark
from multisynth.synthesis.multi_property import multi_synthesize, enumerate_synthesize

bench = generate_chain_benchmark(depth=3, num_goals=4)

mp_result = multi_synthesize(bench.formulas, bench.input_vars, bench.output_vars)
enum_result = enumerate_synthesize(bench.formulas, bench.input_vars, bench.output_vars)

speedup = enum_result.elapsed_time / mp_result.elapsed_time
print(f"Speedup: {speedup:.1f}x")
```

### Benchmark Families

| Family | Description |
|--------|-------------|
| `chain` | Dependency chains between goals |
| `until` | Nested Until operators |
| `next` | Deep Next operator nesting |
| `counter` | Counter with conflicting policies |
| `robotnav` | Robot navigation with spatial goals |

## Based On

This implements the algorithm from:

> **Multi-Property Synthesis**
> Weinhuber, Schnitzer, Abate, Parker, De Giacomo, Vardi
> arXiv:2601.10651, January 2026

Key contributions:
- Fixed-point characterization computing all maximal realizable sets
- Symbolic BDD algorithm exploiting monotonicity
- Up to 100x speedup over enumeration baselines

## License

MIT License - see [LICENSE](LICENSE) for details.
