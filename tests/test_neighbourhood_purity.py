import numpy as np
import pandas as pd
import pytest

from pages.data.grammarFunctions import compute_neighbourhood_purity


def test_separated_groups_depend_on_the_distance_metric():
    X = [[1, 0], [12, 0], [1, 0.2], [12, 1.9]]
    labels = ['A', 'A', 'B', 'B']
    cosine = compute_neighbourhood_purity(X, labels, 1, 'cosine')
    euclidean = compute_neighbourhood_purity(X, labels, 1, 'euclidean')
    assert cosine['per_participant'] == list(zip(labels, [1.] * 4))
    assert cosine['composition'] == [[1, 0], [0, 1]]
    assert euclidean['composition'] == [[0, 1], [1, 0]]
    for group in cosine['summary']:
        assert group['chance'] == pytest.approx(1 / 3)
        assert group['difference'] == pytest.approx(2 / 3)


def test_shuffled_labels_are_close_to_each_groups_chance():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(240, 6))
    labels = rng.permutation(['A'] * 140 + ['B'] * 60 + ['C'] * 40)
    result = compute_neighbourhood_purity(X, labels, 12, 'manhattan')
    for group, row in zip(result['summary'], result['composition']):
        assert group['mean'] == pytest.approx((group['n'] - 1) / 239, abs=0.05)
        assert sum(row) == pytest.approx(1)


def test_small_group_is_included_in_participant_weighted_mean():
    result = compute_neighbourhood_purity([[0], [1], [2], [3], [10]], list('AAAAB'), 2, 'euclidean')
    large, singleton = result['summary']
    assert not large['unreliable']
    assert singleton == {'group': 'B', 'n': 1, 'mean': 0, 'chance': 0, 'difference': 0, 'unreliable': True}
    assert result['composition'] == [[1, 0], [1, 0]]
    assert result['mean'] == 0.8


def test_clips_k_after_excluding_missing_labels_and_self_even_for_duplicates():
    labels = ['A', None, 'A', '  ', 'B', pd.NA]
    result = compute_neighbourhood_purity(np.ones((6, 2)), labels, 20, 'cosine')
    assert result['k'] == 2
    assert result['per_participant'] == [('A', 0.5), (None, None), ('A', 0.5),
                                         (None, None), ('B', 0), (None, None)]
    assert result['composition'] == [[0.5, 0.5], [1, 0]]
    assert all(g['unreliable'] and g['difference'] == 0 for g in result['summary'])


@pytest.mark.parametrize('labels', [[None, None], [None, 'A']])
def test_no_labelled_neighbour_is_undefined_not_zero(labels):
    result = compute_neighbourhood_purity([[0], [1]], labels, 1, 'euclidean')
    assert result['k'] == 0 and result['mean'] is None
    assert result['per_participant'] == list(zip(labels, [None, None]))
    assert result['summary'] == result['composition'] == []


def test_cosine_zero_profiles_are_neighbours_under_umaps_metric():
    result = compute_neighbourhood_purity([[1, 1], [0, 0], [1, 1], [0, 0]], list('ABAB'), 1, 'cosine')
    assert result['per_participant'] == [('A', 1), ('B', 1), ('A', 1), ('B', 1)]
