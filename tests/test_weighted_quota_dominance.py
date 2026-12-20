from fractions import Fraction as F
from itertools import product
from random import Random
import unittest

from weighted_quota_dominance import Distribution, QuotaOptimum, Relation, compare


def literal_hinge(atoms, threshold):
    return sum((F(w) * max(F(0), x - threshold) for x, w in atoms), F(0))


def vertex_optimum(atoms, quota):
    # Vertices of a box sliced by one mass constraint have at most one
    # interior coordinate of positive weight. Enumerate all such vertices.
    positive = [(F(x), F(w)) for x, w in atoms if w]
    if not positive:
        assert quota == 0
        return F(0)
    best = None
    for k, (score, cap) in enumerate(positive):
        other = positive[:k] + positive[k + 1:]
        for picked in product((0, 1), repeat=len(other)):
            mass = sum(w for (_, w), on in zip(other, picked) if on)
            remainder = quota - mass
            if 0 <= remainder <= cap:
                value = score * remainder + sum(x * w for (x, w), on in zip(other, picked) if on)
                best = value if best is None else max(best, value)
    assert best is not None
    return best


def quota_knots(atoms):
    total = F(0)
    result = {total}
    for _, mass in sorted(atoms, key=lambda a: a[0], reverse=True):
        total += mass
        result.add(total)
    return result


def parts(rng, units, length):
    cuts = [0, *sorted(rng.randrange(units + 1) for _ in range(length - 1)), units]
    return [b - a for a, b in zip(cuts, cuts[1:])]


class WeightedQuotaDominanceTest(unittest.TestCase):
    def test_documented_relations_and_witnesses(self):
        spread = Distribution([(2, 1), (0, 1)])
        flat = Distribution([(1, 2)])
        a = compare(spread, flat)
        self.assertEqual(a.relation, Relation.LEFT_DOMINATES)
        self.assertTrue(a.left_dominates)
        self.assertFalse(a.right_dominates)
        self.assertEqual(a.left_witness.quota, 1)
        self.assertEqual(a.left_witness.threshold, 1)
        self.assertEqual(a.left_witness.left_optimum, 2)
        self.assertEqual(a.left_witness.right_optimum, 1)
        self.assertEqual(a.left_witness.left_hinge, 1)
        self.assertEqual(a.left_witness.right_hinge, 0)
        self.assertIsNone(a.right_witness)
        self.assertEqual(compare(flat, spread).relation, Relation.RIGHT_DOMINATES)
        mixed = Distribution([(5, 1), (-10, 1)])
        cross = compare(mixed, Distribution([(3, 2)]))
        self.assertEqual(cross.relation, Relation.INCOMPARABLE)
        self.assertGreater(cross.left_witness.left_optimum, cross.left_witness.right_optimum)
        self.assertLess(cross.right_witness.left_optimum, cross.right_witness.right_optimum)
        same = compare(flat, Distribution([(1, 1), (1, 1), (999, 0)]))
        self.assertEqual(same.relation, Relation.EQUIVALENT)
        self.assertTrue(same.left_dominates and same.right_dominates)

    def test_empty_tied_signed_and_fractional_boundaries(self):
        empty = Distribution()
        self.assertEqual(empty.total_weight, 0)
        zero = Distribution([(F(7, 11), 0), (-10, 0)])
        self.assertEqual(zero.levels, ())
        self.assertEqual(zero.optimum(0), QuotaOptimum(F(0), F(0), None, F(0), F(0), F(0)))
        self.assertEqual(zero.hinge(F(-9, 7)), 0)
        self.assertEqual(compare(empty, zero).relation, Relation.EQUIVALENT)
        dist = Distribution([(4, F(1, 2)), (-2, F(3, 2)), (9, 0), (-2, 1)])
        self.assertEqual(dist.levels, ((F(4), F(1, 2)), (F(-2), F(5, 2))))
        self.assertEqual(dist.optimum(0), QuotaOptimum(F(0), F(0), F(4), F(0), F(1, 2), F(0)))
        self.assertEqual(dist.optimum(F(1, 2)).tie_fraction, 0)
        self.assertEqual(dist.optimum(F(1, 2)).threshold, -2)
        self.assertEqual(dist.optimum(2), QuotaOptimum(F(2), F(-1), F(-2), F(1, 2), F(5, 2), F(3, 5)))
        self.assertEqual(dist.optimum(3).value, -3)
        self.assertEqual(dist.optimum(3).tie_fraction, 1)

    def test_random_literal_vertices_and_cutoff_certificates(self):
        rng = Random(6031709)
        queries = 0
        for k in range(288):
            atoms = [(F(rng.randrange(-8, 9), rng.randrange(1, 7)),
                      F(rng.randrange(7), rng.randrange(1, 8))) for _ in range(rng.randrange(7))]
            dist = Distribution(iter(atoms))
            total_weight = sum((w for _, w in atoms), F(0))
            self.assertEqual(total_weight, dist.total_weight)
            quotas = [F(0), total_weight, total_weight * F(k % 17, 16),
                      total_weight * F(rng.randrange(14), 13)]
            for m in quotas:
                queries += 1
                q = dist.optimum(m)
                self.assertEqual(q.value, vertex_optimum(atoms, m))
                if q.threshold is None:
                    self.assertEqual(total_weight, 0)
                    continue
                t = q.threshold
                factors = [F(1) if score > t else q.tie_fraction if score == t else F(0)
                           for score, _ in atoms]
                self.assertEqual(sum(w * z for z, (_, w) in zip(factors, atoms)), m)
                self.assertEqual(sum(x * w * z for z, (x, w) in zip(factors, atoms)), q.value)
                self.assertTrue(0 <= q.tie_fraction <= 1)
                self.assertEqual(q.strict_mass, sum(w for x, w in atoms if x > t))
                self.assertEqual(q.tie_weight, sum(w for x, w in atoms if x == t))
                self.assertEqual(q.value, m * t + literal_hinge(atoms, t))
                check_t = F(rng.randrange(-12, 13), rng.randrange(1, 8))
                self.assertEqual(dist.hinge(check_t), literal_hinge(atoms, check_t))
                self.assertLessEqual(q.value, m * check_t + literal_hinge(atoms, check_t))
        self.assertEqual(queries, 1152)

    def test_random_all_quota_oracle_and_witness_direction(self):
        rng = Random(377236)
        relations = set()
        for case in range(252):
            units = rng.randrange(1, 11)
            d = rng.randrange(1, 8)
            w = [F(a, d) for a in parts(rng, units, rng.randrange(1, 6))]
            W = [F(a, d) for a in parts(rng, units, rng.randrange(1, 6))]
            x = [F(rng.randrange(-8, 9), rng.randrange(1, 7)) for _ in w]
            y = [F(rng.randrange(-8, 9), rng.randrange(1, 7)) for _ in W]
            left = list(zip(x, w))
            if case % 7 == 0:
                right = [(a, b * F(2, 3)) for a, b in left] + [(a, b / 3) for a, b in left]
                # Avoid a quadratic number of zero-weight representations in the LP oracle.
                right = [(a, b) for a, b in right if b]
            elif case % 7 == 1:
                right = [(a + 1, b) for a, b in left]
            elif case % 7 == 2:
                right = [(a - 1, b) for a, b in left]
            else:
                right = list(zip(y, W))
            knots = sorted(quota_knots(left) | quota_knots(right))
            quotas = knots + [(a + b) / 2 for a, b in zip(knots, knots[1:])]
            diff = [vertex_optimum(left, m) - vertex_optimum(right, m) for m in quotas]
            wins_l, wins_r = any(x > 0 for x in diff), any(x < 0 for x in diff)
            oracle_relation = {
                (False, False): Relation.EQUIVALENT,
                (True, False): Relation.LEFT_DOMINATES,
                (False, True): Relation.RIGHT_DOMINATES,
                (True, True): Relation.INCOMPARABLE,
            }[wins_l, wins_r]
            got = compare(Distribution(left), Distribution(right))
            self.assertEqual(got.relation, oracle_relation, msg=(left, right))
            relations.add(got.relation)
            self.assertEqual(got.left_dominates, not wins_r)
            self.assertEqual(got.right_dominates, not wins_l)
            scores = {score for score, w in left + right if w}
            for side, expected, witness, winner in (
                (1, wins_l, got.left_witness, left), (-1, wins_r, got.right_witness, right)
            ):
                self.assertEqual(witness is not None, expected)
                if witness is None:
                    continue
                t, m = witness.threshold, witness.quota
                self.assertEqual(witness.left_hinge, literal_hinge(left, t))
                self.assertEqual(witness.right_hinge, literal_hinge(right, t))
                self.assertEqual(m, sum(w for x, w in winner if x > t))
                self.assertEqual(witness.left_optimum, vertex_optimum(left, m))
                self.assertEqual(witness.right_optimum, vertex_optimum(right, m))
                self.assertGreater(side * (witness.left_optimum - witness.right_optimum), 0)
                peak = max((side * (literal_hinge(left, k) - literal_hinge(right, k)), k)
                           for k in scores)
                self.assertEqual((side * (witness.left_hinge - witness.right_hinge), t), peak)
        self.assertEqual(relations, set(Relation))

    def test_distinct_large_level_lists(self):
        n = 18_000
        a = Distribution((3 * i, 1) for i in range(n))
        b = Distribution((3 * i + 1, 1) for i in range(n))
        cmp = compare(a, b)
        self.assertEqual(cmp.relation, Relation.RIGHT_DOMINATES)
        self.assertEqual(cmp.right_witness.quota, n)
        self.assertEqual(cmp.right_witness.right_optimum - cmp.right_witness.left_optimum, n)

    def test_bigints_exactness_and_no_float_roundoff(self):
        large = 1 << 4307
        unit = F(1, large + 1)
        total_weight = F(large + 3, large + 5)
        center = F(large + 9)
        left = Distribution([(center + unit, total_weight / 2),
                             (center - unit, total_weight / 2)])
        right = Distribution([(center, total_weight)])
        result = compare(left, right)
        self.assertEqual(result.relation, Relation.LEFT_DOMINATES)
        self.assertEqual(result.left_witness.quota, total_weight / 2)
        self.assertEqual(result.left_witness.left_optimum - result.left_witness.right_optimum,
                         unit * total_weight / 2)
        self.assertEqual(left.optimum(total_weight).value, right.optimum(total_weight).value)

    def test_input_validation(self):
        for atoms, error in (
            ([(0.1, 0)], TypeError), ([(0, 0.5)], TypeError), ([(False, 1)], TypeError),
            ([(3, True)], TypeError), ([("3", 1)], TypeError), ([(1, -1)], ValueError),
            ([(1, F(-1, 2))], ValueError)
        ):
            with self.subTest(atoms=atoms), self.assertRaises(error):
                Distribution(atoms)
        d = Distribution([(1, 1)])
        for quota, error in ((F(-1, 3), ValueError), (2, ValueError), (0.25, TypeError),
                             (False, TypeError)):
            with self.subTest(quota=quota), self.assertRaises(error):
                d.optimum(quota)
        with self.assertRaises(TypeError):
            d.hinge(0.5)
        with self.assertRaises(ValueError):
            compare(d, Distribution([(1, 2)]))
        with self.assertRaises(TypeError):
            compare(d, [(1, 1)])
