"""
MultiSynth: Symbolic Multi-Property LTLf Synthesis

A Python implementation of symbolic synthesis for LTLf specifications with
multiple competing goals. Computes maximal realizable property sets in a
single fixed-point computation using BDDs.

Based on: "Multi-Property Synthesis" (Weinhuber et al., 2026)
"""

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
    Implies,
)
from multisynth.ltlf.parser import parse_ltlf
from multisynth.synthesis.multi_property import MultiPropertySynthesizer
from multisynth.synthesis.single_property import SinglePropertySynthesizer

__version__ = "0.1.0"
__all__ = [
    # Formula types
    "LTLfFormula",
    "Atom",
    "Not",
    "And",
    "Or",
    "Next",
    "Until",
    "Eventually",
    "Always",
    "Implies",
    # Parser
    "parse_ltlf",
    # Synthesizers
    "MultiPropertySynthesizer",
    "SinglePropertySynthesizer",
]
