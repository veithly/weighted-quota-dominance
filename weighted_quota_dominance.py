"""Classify all-quota dominance of finite weighted score distributions."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import Iterable

__all__ = [
    "Comparison", "Distribution", "QuotaOptimum", "Relation", "Witness", "compare",
]

Scalar = int | Fraction
_ZERO = Fraction(0)
_ONE = Fraction(1)


def _rational(value: Scalar, label: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise TypeError(f"{label} must be an int or Fraction")
    return Fraction(value)


@dataclass(frozen=True, slots=True)
class QuotaOptimum:
    """A cutoff certificate for the exact best score at a fractional quota."""

    quota: Fraction
    value: Fraction
    threshold: Fraction | None
    strict_mass: Fraction
    tie_weight: Fraction
    tie_fraction: Fraction


@dataclass(frozen=True, slots=True, init=False)
class Distribution:
    """Signed scores and nonnegative weights; input atoms are (score, weight)."""

    _levels: tuple[tuple[Fraction, Fraction], ...]
    _negative_scores: tuple[Fraction, ...]
    _mass: tuple[Fraction, ...]
    _value: tuple[Fraction, ...]

    def __init__(self, atoms: Iterable[tuple[Scalar, Scalar]] = ()) -> None:
        bands: dict[Fraction, Fraction] = defaultdict(Fraction)
        for score, weight in atoms:
            x = _rational(score, "score")
            w = _rational(weight, "weight")
            if w < 0:
                raise ValueError("weights cannot be negative")
            if w:
                bands[x] += w
        levels = tuple(sorted(bands.items(), reverse=True))
        mass, value = [_ZERO], [_ZERO]
        for x, w in levels:
            mass.append(mass[-1] + w)
            value.append(value[-1] + w * x)
        object.__setattr__(self, "_levels", levels)
        object.__setattr__(self, "_negative_scores", tuple(-x for x, _ in levels))
        object.__setattr__(self, "_mass", tuple(mass))
        object.__setattr__(self, "_value", tuple(value))

    @property
    def levels(self) -> tuple[tuple[Fraction, Fraction], ...]:
        """The immutable (score, weight) levels, ordered by decreasing score."""
        return self._levels

    @property
    def total_weight(self) -> Fraction:
        return self._mass[-1]

    def hinge(self, threshold: Scalar) -> Fraction:
        """Return sum(weight * max(score - threshold, 0))."""
        t = _rational(threshold, "threshold")
        i = bisect_left(self._negative_scores, -t)
        return self._value[i] - self._mass[i] * t

    def optimum(self, quota: Scalar) -> QuotaOptimum:
        """Return the best fractional selection and its exact cutoff data."""
        m = _rational(quota, "quota")
        if not _ZERO <= m <= self.total_weight:
            raise ValueError("quota must be between zero and the total weight")
        if not self._levels:
            return QuotaOptimum(m, _ZERO, None, _ZERO, _ZERO, _ZERO)
        i = min(bisect_right(self._mass, m) - 1, len(self._levels) - 1)
        score, weight = self._levels[i]
        strict_mass = self._mass[i]
        remainder = m - strict_mass
        return QuotaOptimum(m, self._value[i] + remainder * score,
                            score, strict_mass, weight, remainder / weight)


class Relation(str, Enum):
    EQUIVALENT = "equivalent"
    LEFT_DOMINATES = "left_dominates"
    RIGHT_DOMINATES = "right_dominates"
    INCOMPARABLE = "incomparable"


@dataclass(frozen=True, slots=True)
class Witness:
    """A concrete quota where one side's exact optimum is strictly better."""

    quota: Fraction
    threshold: Fraction
    left_optimum: Fraction
    right_optimum: Fraction
    left_hinge: Fraction
    right_hinge: Fraction


@dataclass(frozen=True, slots=True)
class Comparison:
    relation: Relation
    left_witness: Witness | None
    right_witness: Witness | None

    @property
    def left_dominates(self) -> bool:
        """Whether left is at least as good at every quota, including equality."""
        return self.right_witness is None

    @property
    def right_dominates(self) -> bool:
        """Whether right is at least as good at every quota, including equality."""
        return self.left_witness is None


def _witness(
    left: Distribution,
    right: Distribution,
    candidate: tuple[Fraction, Fraction, Fraction, Fraction] | None,
) -> Witness | None:
    if candidate is None:
        return None
    t, quota, left_hinge, right_hinge = candidate
    return Witness(quota, t, left.optimum(quota).value, right.optimum(quota).value,
                   left_hinge, right_hinge)


def compare(left: Distribution, right: Distribution) -> Comparison:
    """Compare all feasible fractional quotas. The total weights must match."""
    if not isinstance(left, Distribution) or not isinstance(right, Distribution):
        raise TypeError("left and right must be Distribution instances")
    if left.total_weight != right.total_weight:
        raise ValueError("total weights must match to compare all quotas")

    a, b = left.levels, right.levels
    i = j = 0
    biggest_left = biggest_right = _ZERO
    left_candidate = right_candidate = None
    while i < len(a) or j < len(b):
        # Scores are visited in decreasing order. Prefixes i and j contain
        # exactly the weights strictly above the current merged threshold.
        if j == len(b) or (i < len(a) and a[i][0] >= b[j][0]):
            t = a[i][0]
        else:
            t = b[j][0]
        ha = left._value[i] - t * left._mass[i]
        hb = right._value[j] - t * right._mass[j]
        diff = ha - hb
        if diff > biggest_left:
            biggest_left = diff
            left_candidate = (t, left._mass[i], ha, hb)
        elif -diff > biggest_right:
            biggest_right = -diff
            right_candidate = (t, right._mass[j], ha, hb)
        if i < len(a) and a[i][0] == t:
            i += 1
        if j < len(b) and b[j][0] == t:
            j += 1

    if left_candidate is None:
        relation = (Relation.EQUIVALENT if right_candidate is None
                    else Relation.RIGHT_DOMINATES)
    else:
        relation = (Relation.LEFT_DOMINATES if right_candidate is None
                    else Relation.INCOMPARABLE)
    return Comparison(relation, _witness(left, right, left_candidate),
                      _witness(left, right, right_candidate))
