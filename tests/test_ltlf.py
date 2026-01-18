"""Tests for LTLf formula syntax and parsing."""

import pytest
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
    Top,
    Bottom,
)
from multisynth.ltlf.parser import parse_ltlf, ParseError, LexerError


class TestAtom:
    def test_creation(self):
        a = Atom("a")
        assert a.name == "a"
        assert str(a) == "a"

    def test_atoms_property(self):
        a = Atom("test")
        assert a.atoms == frozenset({"test"})

    def test_equality(self):
        a1 = Atom("a")
        a2 = Atom("a")
        a3 = Atom("b")
        assert a1 == a2
        assert a1 != a3

    def test_hash(self):
        a1 = Atom("a")
        a2 = Atom("a")
        assert hash(a1) == hash(a2)
        assert len({a1, a2}) == 1


class TestNot:
    def test_creation(self):
        a = Atom("a")
        neg = Not(a)
        assert neg.inner == a
        assert str(neg) == "!a"

    def test_simplify_double_negation(self):
        a = Atom("a")
        double_neg = Not(Not(a))
        simplified = double_neg.simplify()
        assert simplified == a


class TestAnd:
    def test_creation(self):
        a, b = Atom("a"), Atom("b")
        conj = And(a, b)
        assert conj.left == a
        assert conj.right == b

    def test_atoms_property(self):
        a, b = Atom("a"), Atom("b")
        conj = And(a, b)
        assert conj.atoms == frozenset({"a", "b"})

    def test_simplify_with_true(self):
        a = Atom("a")
        conj = And(a, Top())
        simplified = conj.simplify()
        assert simplified == a

    def test_simplify_with_false(self):
        a = Atom("a")
        conj = And(a, Bottom())
        simplified = conj.simplify()
        assert isinstance(simplified, Bottom)


class TestOr:
    def test_creation(self):
        a, b = Atom("a"), Atom("b")
        disj = Or(a, b)
        assert disj.left == a
        assert disj.right == b

    def test_simplify_with_true(self):
        a = Atom("a")
        disj = Or(a, Top())
        simplified = disj.simplify()
        assert isinstance(simplified, Top)


class TestTemporalOperators:
    def test_next(self):
        a = Atom("a")
        nxt = Next(a)
        assert nxt.inner == a
        assert str(nxt) == "X a"

    def test_until(self):
        a, b = Atom("a"), Atom("b")
        until = Until(a, b)
        assert until.left == a
        assert until.right == b
        assert str(until) == "(a U b)"

    def test_eventually(self):
        a = Atom("a")
        ev = Eventually(a)
        assert ev.inner == a
        assert str(ev) == "F a"

    def test_always(self):
        a = Atom("a")
        always = Always(a)
        assert always.inner == a
        assert str(always) == "G a"


class TestParser:
    def test_parse_atom(self):
        formula = parse_ltlf("a")
        assert isinstance(formula, Atom)
        assert formula.name == "a"

    def test_parse_true_false(self):
        assert isinstance(parse_ltlf("true"), Top)
        assert isinstance(parse_ltlf("false"), Bottom)

    def test_parse_negation(self):
        formula = parse_ltlf("!a")
        assert isinstance(formula, Not)
        assert isinstance(formula.inner, Atom)

    def test_parse_conjunction(self):
        formula = parse_ltlf("a & b")
        assert isinstance(formula, And)

    def test_parse_disjunction(self):
        formula = parse_ltlf("a | b")
        assert isinstance(formula, Or)

    def test_parse_next(self):
        formula = parse_ltlf("X a")
        assert isinstance(formula, Next)

    def test_parse_until(self):
        formula = parse_ltlf("a U b")
        assert isinstance(formula, Until)

    def test_parse_eventually(self):
        formula = parse_ltlf("F a")
        assert isinstance(formula, Eventually)

    def test_parse_always(self):
        formula = parse_ltlf("G a")
        assert isinstance(formula, Always)

    def test_parse_implication(self):
        formula = parse_ltlf("a -> b")
        assert isinstance(formula, Implies)

    def test_parse_complex(self):
        formula = parse_ltlf("G (req -> F ack)")
        assert isinstance(formula, Always)

    def test_parse_nested(self):
        formula = parse_ltlf("a U (b U c)")
        assert isinstance(formula, Until)
        assert isinstance(formula.right, Until)

    def test_parse_with_parentheses(self):
        formula = parse_ltlf("(a & b) | c")
        assert isinstance(formula, Or)
        assert isinstance(formula.left, And)

    def test_parse_error_invalid_char(self):
        with pytest.raises(LexerError):
            parse_ltlf("a @ b")

    def test_parse_error_unbalanced(self):
        with pytest.raises(ParseError):
            parse_ltlf("(a & b")


class TestOperatorOverloading:
    def test_and_operator(self):
        a, b = Atom("a"), Atom("b")
        result = a & b
        assert isinstance(result, And)

    def test_or_operator(self):
        a, b = Atom("a"), Atom("b")
        result = a | b
        assert isinstance(result, Or)

    def test_invert_operator(self):
        a = Atom("a")
        result = ~a
        assert isinstance(result, Not)

    def test_rshift_operator(self):
        a, b = Atom("a"), Atom("b")
        result = a >> b
        assert isinstance(result, Implies)


class TestSubformulas:
    def test_atom_subformulas(self):
        a = Atom("a")
        subs = list(a.subformulas())
        assert subs == [a]

    def test_and_subformulas(self):
        a, b = Atom("a"), Atom("b")
        conj = And(a, b)
        subs = list(conj.subformulas())
        assert conj in subs
        assert a in subs
        assert b in subs

    def test_nested_subformulas(self):
        formula = parse_ltlf("F (a & b)")
        subs = list(formula.subformulas())
        assert len(subs) == 4  # F(...), And(...), a, b
