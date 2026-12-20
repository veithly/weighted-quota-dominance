# Weighted Quota Dominance

Compare two finite weighted score distributions at **every** common
fractional quota. This is useful when comparing offers, rankings, or
allocations that have different weighted tails: checking just the total
score or one percentile can miss a reversal.

An atom has a signed score and a nonnegative weight. To fill quota m, choose
any fraction in [0, 1] of each atom whose selected weights sum to m and
maximize the selected weighted score. Two distributions must have the
same total weight. This is **not** a comparison of indivisible selections,
nor a comparison of the two original distributions' pointwise scores.

Python 3.10 or later. No runtime dependencies. Both inputs and outputs
use exact integers and fractions.Fraction rather than binary floats.

## Examples

    from fractions import Fraction as F
    from weighted_quota_dominance import Distribution, Relation, compare

    spread = Distribution([(2, 1), (0, 1)])       # (score, weight)
    flat = Distribution([(1, 2)])
    result = compare(spread, flat)
    assert result.relation is Relation.LEFT_DOMINATES
    assert result.left_witness.quota == 1
    assert result.left_witness.left_optimum == 2
    assert result.left_witness.right_optimum == 1
    assert result.right_witness is None

    mixed = Distribution([(5, F(1)), (-10, F(1))])
    result = compare(mixed, Distribution([(3, 2)]))
    assert result.relation is Relation.INCOMPARABLE
    assert result.left_witness.left_optimum > result.left_witness.right_optimum
    assert result.right_witness.left_optimum < result.right_witness.right_optimum

    split = spread.optimum(F(3, 4))
    assert split.value == F(3, 2)
    assert split.threshold == 2
    assert split.tie_fraction == F(3, 4)

The four relations are equivalent, left dominates, right dominates, and
incomparable. The boolean properties left_dominates and right_dominates
include equivalence. A witness names an exact quota and gives both
optimum values, along with the hinge scores and a threshold supporting
that witness. Each direction with a strict advantage gets one witness;
the chosen threshold has the largest corresponding hinge difference
among the observed scores (breaking ties toward the higher score). It
need not maximize the gap at a particular quota.

Distribution.optimum(m) returns the value and a selection rule: take
all positive-weight atoms strictly above its threshold, take the same
tie_fraction of each positive-weight atom at the threshold, and take
none below it. A distribution of total weight zero has no cutoff and
only accepts quota zero. Distribution.hinge(t) evaluates the weighted
positive part at any exact rational threshold.

## Why the comparison is finite

For scores x_i and weights w_i, write H(t) = sum_i w_i max(x_i - t, 0).
At any threshold t, m*t + H(t) upper-bounds the optimum V(m), with
equality at an observed cutoff for every quota in a nonempty distribution.
If H_A never falls below H_B, then V_A never falls below V_B.
Conversely, when H_A(t) > H_B(t), take m to be A's total weight strictly
above t. Then V_A(m) = m*t + H_A(t) > m*t + H_B(t) >= V_B(m).
A threshold with the opposite sign gives the other direction's witness.

Each hinge is affine between adjacent observed scores, each is zero
above the greatest score, and their difference is constant below the
least score when total weights agree. Thus it suffices to compare on the
union of observed scores. The implementation sorts and merges the levels,
then sweeps their union in descending order, using accumulated weights
and weighted values. It uses no quota discretization or float tolerance.

For n input atoms and u distinct positive-weight scores, preprocessing
uses O(n + u log u) dictionary/sort operations, and subsequent hinge or
quota queries use O(log u) comparisons. Comparing two prepared
distributions uses O(u + v) rational operations/comparisons, plus at most
two logarithmic witness queries per distribution. Operand sizes affect
exact arithmetic cost. Zero-weight atoms do not affect the result.

## Development

    python -m unittest discover -s tests -v
