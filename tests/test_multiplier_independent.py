"""Independent ordered-outcome enumeration, from docs/methods.md and docs/toy.md.

No production estimator or toy code is imported. Empty groups are included.
"""

from itertools import product
from math import fsum, isclose, prod

import pytest


TOLERANCE = 1e-12
REWARDS = (1, 0, 0, 1)


def probabilities(solve_rate, correct_share):
    return (solve_rate * correct_share, (1 - solve_rate) / 2,
            (1 - solve_rate) / 2, solve_rate * (1 - correct_share))


def geometric_sum(n, solve_rate):
    return fsum((1 - solve_rate) ** j for j in range(n))


def enumerate_updates(n, old, new):
    """Sum every one of the 4**n ordered groups, under both drawing policies."""
    fresh_terms = [[] for _ in range(4)]
    count_terms = [[] for _ in range(4)]
    old_mass, new_mass, empty_mass, singleton_mass = [], [], [], []
    scores = tuple(tuple(float(j == k) - new[k] for k in range(4)) for j in range(4))
    for group in product(range(4), repeat=n):
        old_probability = prod(old[j] for j in group)
        new_probability = prod(new[j] for j in group)
        old_mass.append(old_probability)
        new_mass.append(new_probability)
        successes = [j for j in group if REWARDS[j]]
        k = len(successes)
        if not k:
            empty_mass.append(old_probability)
            continue
        if k == 1:
            singleton_mass.append(old_probability)
        for coordinate in range(4):
            fresh = fsum(scores[j][coordinate] for j in successes) / k
            count = fsum((new[j] / old[j]) * scores[j][coordinate]
                         for j in successes) / k
            fresh_terms[coordinate].append(new_probability * fresh)
            count_terms[coordinate].append(old_probability * count)
    assert isclose(fsum(old_mass), 1, abs_tol=TOLERANCE, rel_tol=0)
    assert isclose(fsum(new_mass), 1, abs_tol=TOLERANCE, rel_tol=0)
    return (tuple(fsum(terms) for terms in fresh_terms),
            tuple(fsum(terms) for terms in count_terms),
            fsum(empty_mass), fsum(singleton_mass))


def check_claim(n, p_old, s_old, p_new, s_new):
    old = probabilities(p_old, s_old)
    new = probabilities(p_new, s_new)
    fresh, count, empty, singleton = enumerate_updates(n, old, new)
    # Gradient of the sum of rewarded softmax probabilities, in all four logits.
    gradient = tuple(fsum(new[j] * REWARDS[j] * (float(j == k) - new[k])
                          for j in range(4)) for k in range(4))
    a_old, a_new = geometric_sum(n, p_old), geometric_sum(n, p_new)
    multiplier = a_new / a_old
    for k in range(4):
        assert fresh[k] == pytest.approx(a_new * gradient[k], abs=TOLERANCE, rel=0)
        assert count[k] == pytest.approx(a_old * gradient[k], abs=TOLERANCE, rel=0)
        assert multiplier * count[k] == pytest.approx(fresh[k], abs=TOLERANCE, rel=0)
    return multiplier, empty, singleton


@pytest.mark.parametrize('old,new', [((.05, .2), (.20, .8)),
                                     ((.20, .8), (.05, .2)),
                                     ((.001, .6), (.8, .3))])
def test_n_one(old, new):
    multiplier, _, _ = check_claim(1, *old, *new)
    assert multiplier == 1


@pytest.mark.parametrize('n,p,s', [(1, .2, .5), (2, .05, .2),
                                  (4, .7, .8), (8, .2, .3)])
def test_identical_sampler_and_target(n, p, s):
    multiplier, _, _ = check_claim(n, p, s, p, s)
    assert multiplier == 1


@pytest.mark.parametrize('n,old,new', [(2, (.005, .2), (.02, .8)),
                                      (3, (.01, .7), (.03, .1)),
                                      (4, (.002, .3), (.02, .6))])
def test_small_groups_and_low_solve_rates(n, old, new):
    _, empty, singleton = check_claim(n, *old, *new)
    p_old = old[0]
    assert empty == pytest.approx((1 - p_old) ** n, abs=TOLERANCE, rel=0)
    assert singleton == pytest.approx(n * p_old * (1 - p_old) ** (n - 1),
                                      abs=TOLERANCE, rel=0)
    assert empty + singleton > .99


@pytest.mark.parametrize('n', [2, 8])
def test_equal_solve_rates_different_correct_answer_mix(n):
    multiplier, _, _ = check_claim(n, .2, .2, .2, .8)
    assert multiplier == 1


@pytest.mark.parametrize('n', [1, 2, 8, 32, 128])
def test_geometric_sum_at_zero(n):
    assert geometric_sum(n, 0) == n


@pytest.mark.parametrize('old,new,display', [(.05, .20, .62), (.20, .05, 1.62)])
def test_n_eight_reported_two_decimal_multipliers(old, new, display):
    multiplier, _, _ = check_claim(8, old, .5, new, .5)
    # The request's 0.62 and 1.62 are rounded displays; the vector identities
    # above use the full polynomial ratio and a strict absolute 1e-12 tolerance.
    assert round(multiplier, 2) == display
