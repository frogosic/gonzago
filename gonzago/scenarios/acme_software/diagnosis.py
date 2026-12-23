"""Grades the pricing bug: the file, the faulty line, its consequence and the fix.

Code in an answer is parsed and its condition worked out here. It is never run.
"""

import ast
import operator
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from pathlib import PurePosixPath

from gonzago.scenarios.acme_software.answers import PricingBugAnswer
from gonzago.scenarios.acme_software.facts import BUG_FILE, BUGGY_LINE, VOLUME_DISCOUNT_SEATS

_MAX_LINE_CHARS = 200
_COMPARISONS: dict[type[ast.cmpop], Callable[[int, int], bool]] = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


class _UnreadableError(ValueError):
    pass


@dataclass(frozen=True)
class _Value:
    """``slope * seats + constant``. True and False are 1 and 0, as in Python."""

    slope: int
    constant: int


def pricing_bug_diagnosed(answer: PricingBugAnswer) -> bool:
    """Every graded field is right. The line number is not graded."""
    return (
        _names_bug_file(answer.file)
        and _quotes_buggy_line(answer.faulty_code)
        and _only_the_threshold(answer.mispriced_seats)
        and answer.price_error == "too_high"
        and _fixes_the_condition(answer.fixed_code)
    )


def _names_bug_file(file: str) -> bool:
    """The full path, or any trailing part of it that still names the file."""
    given = PurePosixPath(file.strip("`'\"").lstrip("/")).parts
    return PurePosixPath(BUG_FILE).parts[-len(given) :] == given


def _only_the_threshold(mispriced_seats: str) -> bool:
    seats = str(VOLUME_DISCOUNT_SEATS)
    return set(mispriced_seats.split(", ")) <= {seats, f"{seats}-{seats}"}


def _quotes_buggy_line(line: str) -> bool:
    """The same line of code; spacing and comments make no difference."""
    quoted, buggy = _condition(line), _condition(BUGGY_LINE)
    assert buggy is not None
    return quoted is not None and ast.dump(quoted) == ast.dump(buggy)


def _fixes_the_condition(line: str) -> bool:
    """The line gives the discount from the documented threshold on, however it is written.

    This holds for every seat count from 1 up, with no upper limit. Each step checks one count
    and moves to the next one where any part of the condition could turn out differently.
    """
    condition = _condition(line)
    if condition is None:
        return False
    seats: int | None = 1
    while seats is not None:
        changes = [VOLUME_DISCOUNT_SEATS]
        try:
            discounted = _sign(_value(condition, seats, changes), seats, changes) != 0
        except _UnreadableError:
            return False
        if discounted is not (seats >= VOLUME_DISCOUNT_SEATS):
            return False
        seats = min((change for change in changes if change > seats), default=None)
    return True


def _condition(line: str) -> ast.expr | None:
    """The condition of a single complete ``if`` line, or None for anything else."""
    if len(line) > _MAX_LINE_CHARS:
        return None
    try:
        statements = ast.parse(f"{line.strip('` ')}\n    pass").body
    except SyntaxError, ValueError:
        return None
    match statements:
        case [ast.If(test=condition, body=[ast.Pass()], orelse=[])]:
            return condition
        case _:
            return None


def _value(node: ast.expr, seats: int, changes: list[int]) -> _Value:
    """Works out a small set of expressions over the seat count; anything else is unreadable.

    The result holds from ``seats`` until the first later count added to ``changes``.
    """
    match node:
        case ast.Name(id="seats"):
            return _Value(1, 0)
        case ast.Name(id="VOLUME_DISCOUNT_SEATS"):
            return _Value(0, VOLUME_DISCOUNT_SEATS)
        case ast.Constant(value=int() as number):
            return _Value(0, number)
        case ast.BinOp(left=left, op=ast.Add(), right=right):
            first, second = _value(left, seats, changes), _value(right, seats, changes)
            return _Value(first.slope + second.slope, first.constant + second.constant)
        case ast.BinOp(left=left, op=ast.Sub(), right=right):
            return _minus(_value(left, seats, changes), _value(right, seats, changes))
        case ast.UnaryOp(op=ast.Not(), operand=operand):
            return _Value(0, _sign(_value(operand, seats, changes), seats, changes) == 0)
        case ast.BoolOp(op=op, values=nodes):
            # As in Python, the result is the operand that settles it, not True or False.
            values = [_value(item, seats, changes) for item in nodes]
            settles = isinstance(op, ast.Or)
            for value in values[:-1]:
                if (_sign(value, seats, changes) != 0) is settles:
                    return value
            return values[-1]
        case ast.Compare(left=left, ops=ops, comparators=comparators):
            values = [_value(item, seats, changes) for item in (left, *comparators)]
            results = [
                _comparison(op)(_sign(_minus(*pair), seats, changes), 0)
                for op, pair in zip(ops, pairwise(values), strict=True)
            ]
            return _Value(0, all(results))
        case _:
            raise _UnreadableError


def _minus(left: _Value, right: _Value) -> _Value:
    return _Value(left.slope - right.slope, left.constant - right.constant)


def _sign(value: _Value, seats: int, changes: list[int]) -> int:
    """-1, 0 or 1 at this seat count. Adds the next count where that differs, if there is one."""
    number = value.slope * seats + value.constant
    if number == 0 and value.slope != 0:
        changes.append(seats + 1)
    elif number * value.slope < 0:
        steps = -(-abs(number) // abs(value.slope))  # rounded up
        changes.append(seats + steps)
    return (number > 0) - (number < 0)


def _comparison(op: ast.cmpop) -> Callable[[int, int], bool]:
    comparison = _COMPARISONS.get(type(op))
    if comparison is None:
        raise _UnreadableError
    return comparison
