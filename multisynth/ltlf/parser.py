"""
LTLf Formula Parser

Recursive descent parser for LTLf formulas with standard operator precedence.

Syntax:
    formula := disjunction
    disjunction := conjunction ('|' conjunction)*
    conjunction := unary ('&' unary)*
    unary := 'X' unary | 'F' unary | 'G' unary | '!' unary | until
    until := primary ('U' until)?
    primary := atom | 'true' | 'false' | '(' formula ')' | '->' implication

Precedence (highest to lowest):
    1. !, X, F, G (unary)
    2. U (until)
    3. & (conjunction)
    4. | (disjunction)
    5. -> (implication)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum, auto
from typing import List, Optional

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


class TokenType(Enum):
    """Token types for the LTLf lexer."""

    ATOM = auto()
    TRUE = auto()
    FALSE = auto()
    NOT = auto()
    AND = auto()
    OR = auto()
    IMPLIES = auto()
    NEXT = auto()
    UNTIL = auto()
    EVENTUALLY = auto()
    ALWAYS = auto()
    LPAREN = auto()
    RPAREN = auto()
    EOF = auto()


@dataclass(frozen=True, slots=True)
class Token:
    """Lexer token."""

    type: TokenType
    value: str
    position: int


class LexerError(Exception):
    """Error during lexical analysis."""

    def __init__(self, message: str, position: int) -> None:
        self.position = position
        super().__init__(f"{message} at position {position}")


class ParseError(Exception):
    """Error during parsing."""

    def __init__(self, message: str, token: Optional[Token] = None) -> None:
        self.token = token
        pos_info = f" at position {token.position}" if token else ""
        super().__init__(f"{message}{pos_info}")


class Lexer:
    """Tokenizer for LTLf formulas."""

    # Token patterns in priority order
    PATTERNS = [
        (r"true\b", TokenType.TRUE),
        (r"false\b", TokenType.FALSE),
        (r"!", TokenType.NOT),
        (r"~", TokenType.NOT),
        (r"¬", TokenType.NOT),
        (r"&&?", TokenType.AND),
        (r"∧", TokenType.AND),
        (r"\|\|?", TokenType.OR),
        (r"∨", TokenType.OR),
        (r"->", TokenType.IMPLIES),
        (r"→", TokenType.IMPLIES),
        (r"X\b", TokenType.NEXT),
        (r"○", TokenType.NEXT),
        (r"U\b", TokenType.UNTIL),
        (r"𝒰", TokenType.UNTIL),
        (r"F\b", TokenType.EVENTUALLY),
        (r"◇", TokenType.EVENTUALLY),
        (r"G\b", TokenType.ALWAYS),
        (r"□", TokenType.ALWAYS),
        (r"\(", TokenType.LPAREN),
        (r"\)", TokenType.RPAREN),
        (r"[a-zA-Z_][a-zA-Z0-9_]*", TokenType.ATOM),
    ]

    COMPILED_PATTERNS = [(re.compile(p), t) for p, t in PATTERNS]

    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0
        self.tokens: List[Token] = []

    def tokenize(self) -> List[Token]:
        """Tokenize the input text."""
        while self.pos < len(self.text):
            # Skip whitespace
            if self.text[self.pos].isspace():
                self.pos += 1
                continue

            # Try to match a token
            matched = False
            for pattern, token_type in self.COMPILED_PATTERNS:
                match = pattern.match(self.text, self.pos)
                if match:
                    value = match.group()
                    self.tokens.append(Token(token_type, value, self.pos))
                    self.pos = match.end()
                    matched = True
                    break

            if not matched:
                raise LexerError(f"Unexpected character '{self.text[self.pos]}'", self.pos)

        self.tokens.append(Token(TokenType.EOF, "", self.pos))
        return self.tokens


class Parser:
    """Recursive descent parser for LTLf formulas."""

    def __init__(self, tokens: List[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def current(self) -> Token:
        """Get current token."""
        return self.tokens[self.pos]

    def peek(self) -> Token:
        """Peek at next token."""
        if self.pos + 1 < len(self.tokens):
            return self.tokens[self.pos + 1]
        return self.tokens[-1]

    def consume(self, expected: Optional[TokenType] = None) -> Token:
        """Consume current token and advance."""
        token = self.current()
        if expected is not None and token.type != expected:
            raise ParseError(f"Expected {expected.name}, got {token.type.name}", token)
        self.pos += 1
        return token

    def parse(self) -> LTLfFormula:
        """Parse the full formula."""
        formula = self.parse_implication()
        if self.current().type != TokenType.EOF:
            raise ParseError("Unexpected token after formula", self.current())
        return formula

    def parse_implication(self) -> LTLfFormula:
        """Parse implication (lowest precedence, right-associative)."""
        left = self.parse_disjunction()
        if self.current().type == TokenType.IMPLIES:
            self.consume()
            right = self.parse_implication()  # Right-associative
            return Implies(left, right)
        return left

    def parse_disjunction(self) -> LTLfFormula:
        """Parse disjunction (left-associative)."""
        left = self.parse_conjunction()
        while self.current().type == TokenType.OR:
            self.consume()
            right = self.parse_conjunction()
            left = Or(left, right)
        return left

    def parse_conjunction(self) -> LTLfFormula:
        """Parse conjunction (left-associative)."""
        left = self.parse_until()
        while self.current().type == TokenType.AND:
            self.consume()
            right = self.parse_until()
            left = And(left, right)
        return left

    def parse_until(self) -> LTLfFormula:
        """Parse until (right-associative)."""
        left = self.parse_unary()
        if self.current().type == TokenType.UNTIL:
            self.consume()
            right = self.parse_until()  # Right-associative
            return Until(left, right)
        return left

    def parse_unary(self) -> LTLfFormula:
        """Parse unary operators."""
        token = self.current()

        if token.type == TokenType.NOT:
            self.consume()
            inner = self.parse_unary()
            return Not(inner)

        if token.type == TokenType.NEXT:
            self.consume()
            inner = self.parse_unary()
            return Next(inner)

        if token.type == TokenType.EVENTUALLY:
            self.consume()
            inner = self.parse_unary()
            return Eventually(inner)

        if token.type == TokenType.ALWAYS:
            self.consume()
            inner = self.parse_unary()
            return Always(inner)

        return self.parse_primary()

    def parse_primary(self) -> LTLfFormula:
        """Parse primary expressions."""
        token = self.current()

        if token.type == TokenType.TRUE:
            self.consume()
            return Top()

        if token.type == TokenType.FALSE:
            self.consume()
            return Bottom()

        if token.type == TokenType.ATOM:
            self.consume()
            return Atom(token.value)

        if token.type == TokenType.LPAREN:
            self.consume()
            formula = self.parse_implication()
            self.consume(TokenType.RPAREN)
            return formula

        raise ParseError(f"Unexpected token {token.type.name}", token)


def parse_ltlf(formula_str: str) -> LTLfFormula:
    """
    Parse an LTLf formula string.

    Args:
        formula_str: The formula string to parse.

    Returns:
        The parsed LTLfFormula AST.

    Raises:
        LexerError: If the input contains invalid characters.
        ParseError: If the formula has invalid syntax.

    Examples:
        >>> parse_ltlf("F a")
        Eventually(Atom('a'))
        >>> parse_ltlf("G (a -> X b)")
        Always(Implies(Atom('a'), Next(Atom('b'))))
        >>> parse_ltlf("a U b")
        Until(Atom('a'), Atom('b'))
    """
    lexer = Lexer(formula_str)
    tokens = lexer.tokenize()
    parser = Parser(tokens)
    return parser.parse()
