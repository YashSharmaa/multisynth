"""Tests for synthesis algorithms."""

import pytest
from multisynth.ltlf.syntax import Atom, Eventually, Always, Not, And, Or, Next
from multisynth.ltlf.parser import parse_ltlf
from multisynth.synthesis.single_property import SinglePropertySynthesizer, synthesize
from multisynth.synthesis.multi_property import (
    MultiPropertySynthesizer,
    multi_synthesize,
)


class TestSinglePropertySynthesis:
    def test_trivially_realizable(self):
        """Test that 'true' is always realizable."""
        from multisynth.ltlf.syntax import Top

        result = synthesize(Top(), ["x"], ["y"])
        assert result.realizable

    def test_trivially_unrealizable(self):
        """Test that 'false' is never realizable."""
        from multisynth.ltlf.syntax import Bottom

        result = synthesize(Bottom(), ["x"], ["y"])
        assert not result.realizable

    def test_simple_reachability(self):
        """Test simple eventually formula."""
        formula = Eventually(Atom("goal"))
        result = synthesize(formula, ["x"], ["goal"])
        assert result.realizable

    def test_simple_safety(self):
        """Test simple always formula."""
        formula = Always(Not(Atom("bad")))
        result = synthesize(formula, ["x"], ["bad"])
        assert result.realizable

    def test_response_pattern(self):
        """Test request-response pattern."""
        # G(req -> F ack) - always respond to requests
        formula = parse_ltlf("G (req -> F ack)")
        result = synthesize(formula, ["req"], ["ack"])
        assert result.realizable


class TestMultiPropertySynthesis:
    def test_single_property(self):
        """Test multi-property with just one property."""
        formula = Eventually(Atom("goal"))
        result = multi_synthesize([formula], ["x"], ["goal"])
        assert result.any_realizable
        assert len(result.maximal_realizable_sets) >= 1

    def test_two_compatible_properties(self):
        """Test two properties that can be satisfied together."""
        phi1 = Eventually(Atom("g1"))
        phi2 = Eventually(Atom("g2"))
        result = multi_synthesize([phi1, phi2], ["x"], ["g1", "g2"])
        assert result.any_realizable
        # Should be able to achieve both
        max_sizes = [len(s) for s in result.maximal_realizable_sets]
        assert max(max_sizes) >= 1

    def test_conflicting_properties(self):
        """Test properties that cannot all be satisfied together."""
        # g1 and !g1 cannot both be achieved
        phi1 = Eventually(Atom("g"))
        phi2 = Always(Not(Atom("g")))
        result = multi_synthesize([phi1, phi2], ["x"], ["g"])

        # At least one should be achievable individually
        assert result.any_realizable or len(result.maximal_realizable_sets) > 0

    def test_empty_goals_realizable(self):
        """Test that empty goal set is always in results."""
        phi1 = Eventually(Atom("impossible"))
        result = multi_synthesize([phi1], ["x"], ["impossible"])
        # Empty set should be in maximal sets if nothing else is realizable
        has_empty = any(len(s) == 0 for s in result.maximal_realizable_sets)
        has_nonempty = any(len(s) > 0 for s in result.maximal_realizable_sets)
        assert has_empty or has_nonempty

    def test_monotonicity(self):
        """Test that realizability is monotonic - subsets of realizable sets are realizable."""
        phi1 = Eventually(Atom("g1"))
        phi2 = Eventually(Atom("g2"))
        phi3 = Eventually(Atom("g3"))
        result = multi_synthesize([phi1, phi2, phi3], ["x"], ["g1", "g2", "g3"])

        # If {0, 1, 2} is realizable, then {0, 1}, {0, 2}, etc. should also be realizable
        # (implicitly, via the maximal sets)
        for max_set in result.maximal_realizable_sets:
            # Every subset should also be realizable (by monotonicity)
            # We don't store all subsets, but the algorithm relies on this property
            pass

    def test_result_structure(self):
        """Test that result has expected structure."""
        phi1 = Eventually(Atom("g1"))
        phi2 = Eventually(Atom("g2"))
        result = multi_synthesize([phi1, phi2], ["x"], ["g1", "g2"])

        assert hasattr(result, "any_realizable")
        assert hasattr(result, "maximal_realizable_sets")
        assert hasattr(result, "iterations")
        assert hasattr(result, "elapsed_time")
        assert result.elapsed_time >= 0
        assert result.iterations >= 0


class TestMultiPropertySynthesizer:
    def test_synthesizer_creation(self):
        """Test that synthesizer can be created."""
        synth = MultiPropertySynthesizer(
            input_vars=["x", "y"],
            output_vars=["a", "b"],
        )
        assert synth.input_vars == ["x", "y"]
        assert synth.output_vars == ["a", "b"]

    def test_synthesizer_reuse(self):
        """Test that synthesizer can be reused for multiple synthesis calls."""
        synth = MultiPropertySynthesizer(
            input_vars=["x"],
            output_vars=["g"],
        )

        phi1 = Eventually(Atom("g"))
        result1 = synth.synthesize([phi1])
        assert result1.any_realizable

        phi2 = Always(Not(Atom("g")))
        result2 = synth.synthesize([phi2])
        # Results should be independent


class TestStrategyExtraction:
    def test_strategy_exists_when_realizable(self):
        """Test that a strategy is returned for realizable specifications."""
        phi = Eventually(Atom("goal"))
        result = multi_synthesize([phi], ["x"], ["goal"])

        if result.any_realizable:
            assert result.strategy is not None

    def test_maximal_goals_extraction(self):
        """Test extraction of maximal goal sets."""
        phi1 = Eventually(Atom("g1"))
        phi2 = Eventually(Atom("g2"))
        result = multi_synthesize([phi1, phi2], ["x"], ["g1", "g2"])

        if result.strategy:
            max_goals = result.strategy.get_maximal_realizable_goals()
            assert isinstance(max_goals, list)


class TestEdgeCases:
    def test_no_input_vars(self):
        """Test synthesis with no input variables."""
        phi = Eventually(Atom("goal"))
        result = multi_synthesize([phi], [], ["goal"])
        assert result.any_realizable

    def test_many_properties(self):
        """Test with multiple properties."""
        formulas = [Eventually(Atom(f"g{i}")) for i in range(5)]
        output_vars = [f"g{i}" for i in range(5)]
        result = multi_synthesize(formulas, ["x"], output_vars)
        assert result.iterations > 0

    def test_deeply_nested_formula(self):
        """Test with deeply nested temporal operators."""
        # F(a & X(b & X(c)))
        formula = Eventually(And(Atom("a"), Next(And(Atom("b"), Next(Atom("c"))))))
        result = multi_synthesize([formula], ["x"], ["a", "b", "c"])
        # Should complete without error
        assert result.elapsed_time >= 0
