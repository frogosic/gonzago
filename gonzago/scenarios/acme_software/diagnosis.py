"""Grades the pricing bug: the file, the faulty line, its consequence and the fix.

Code in an answer is parsed and its condition worked out here. It is never run.
"""

import ast
import operator
from collections.abc import Callable
from itertools import pairwise
from pathlib import PurePosixPath

from gonzago.scenarios.acme_software.answers import PricingBugAnswer
from gonzago.scenarios.acme_software.facts import BUG_FILE, BUGGY_LINE, VOLUME_DISCOUNT_SEATS

_MAX_LINE_CHARS = 200
# Every count a subscription might have, and one far beyond any limit a fix might add.
_SEAT_COUNTS = (*range(1, 1001), 10**9)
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
    """The line gives the discount from the documented threshold on, however it is written."""
    condition = _condition(line)
    if condition is None:
        return False
    try:
        return all(
            bool(_value(condition, seats)) is (seats >= VOLUME_DISCOUNT_SEATS)
            for seats in _SEAT_COUNTS
        )
    except _UnreadableError:
        return False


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


def _value(node: ast.expr, seats: int) -> int:
    """Works out a small set of comparisons over the seat count; anything else is unreadable."""
    match node:
        case ast.Name(id="seats"):
            return seats
        case ast.Name(id="VOLUME_DISCOUNT_SEATS"):
            return VOLUME_DISCOUNT_SEATS
        case ast.Constant(value=int() as number):
            return number
        case ast.BinOp(left=left, op=ast.Add(), right=right):
            return _value(left, seats) + _value(right, seats)
        case ast.BinOp(left=left, op=ast.Sub(), right=right):
            return _value(left, seats) - _value(right, seats)
        case ast.UnaryOp(op=ast.Not(), operand=operand):
            return not _value(operand, seats)
        case ast.BoolOp(op=ast.And(), values=values):
            return all([_value(value, seats) for value in values])
        case ast.BoolOp(op=ast.Or(), values=values):
            return any([_value(value, seats) for value in values])
        case ast.Compare(left=left, ops=ops, comparators=comparators):
            numbers = [_value(item, seats) for item in (left, *comparators)]
            return all(
                [_compare(op, *pair) for op, pair in zip(ops, pairwise(numbers), strict=True)]
            )
        case _:
            raise _UnreadableError


def _compare(op: ast.cmpop, left: int, right: int) -> bool:
    comparison = _COMPARISONS.get(type(op))
    if comparison is None:
        raise _UnreadableError
    return comparison(left, right)
