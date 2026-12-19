import unittest

import matplotlib

matplotlib.use('Agg')

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn_rvm import EMRVR
from skrvm import RVR

from main import benchmark, generate_training_data, get_relevant_vectors


class FakeModel:
    def __init__(self, relevance):
        self.relevance_ = relevance


class GenerateTrainingDataTest(unittest.TestCase):
    def test_shapes(self):
        X, y = generate_training_data(50, 0.1, 10)
        self.assertEqual(X.shape, (50, 1))
        self.assertEqual(y.shape, (50,))

    def test_reproducible_with_same_seed(self):
        X1, y1 = generate_training_data(50, 0.1, 10, seed=42)
        X2, y2 = generate_training_data(50, 0.1, 10, seed=42)
        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)

    def test_different_seeds_give_different_data(self):
        X1, y1 = generate_training_data(50, 0.1, 10, seed=1)
        X2, y2 = generate_training_data(50, 0.1, 10, seed=2)
        self.assertFalse(np.array_equal(X1, X2))
        self.assertFalse(np.array_equal(y1, y2))

    def test_zero_noise_recovers_sinc(self):
        X, y = generate_training_data(50, 0.0, 10)
        np.testing.assert_allclose(y, np.sinc(X).ravel())

    def test_data_within_training_range(self):
        X, _ = generate_training_data(100, 0.1, 10)
        self.assertTrue(np.all(np.abs(X) <= 10 / 2))


class GetRelevantVectorsTest(unittest.TestCase):
    def setUp(self):
        self.X = np.array([[0.0], [1.0], [2.0], [3.0]])
        self.y = np.array([10.0, 11.0, 12.0, 13.0])

    def test_integer_relevance_is_treated_as_indices(self):
        model = FakeModel(np.array([0, 2]))
        X_relevant, y_relevant = get_relevant_vectors(self.X, self.y, model)
        np.testing.assert_array_equal(X_relevant, [[0.0], [2.0]])
        np.testing.assert_array_equal(y_relevant, [10.0, 12.0])

    def test_float_relevance_is_treated_as_abscissas(self):
        model = FakeModel(np.array([[1.0], [3.0]]))
        X_relevant, y_relevant = get_relevant_vectors(self.X, self.y, model)
        np.testing.assert_array_equal(X_relevant, [[1.0], [3.0]])
        np.testing.assert_array_equal(y_relevant, [11.0, 13.0])

    def test_integer_valued_floats_are_not_treated_as_indices(self):
        model = FakeModel(np.array([1.0, 2.0]))
        X_relevant, y_relevant = get_relevant_vectors(self.X, self.y, model)
        np.testing.assert_array_equal(X_relevant, [[1.0], [2.0]])
        np.testing.assert_array_equal(y_relevant, [11.0, 12.0])

    def test_model_without_relevance_returns_none(self):
        self.assertIsNone(get_relevant_vectors(self.X, self.y, object()))
        self.assertIsNone(get_relevant_vectors(self.X, self.y, GaussianProcessRegressor()))


class FittedModelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = generate_training_data(40, 0.1, 10)

        cls.emrvr = EMRVR(kernel='rbf', gamma='auto')
        cls.emrvr.fit(cls.X, cls.y)

        cls.rvr = RVR(kernel='rbf')
        cls.rvr.fit(cls.X, cls.y)

    def test_emrvr_relevance_vectors_match_its_indices(self):
        X_relevant, y_relevant = get_relevant_vectors(self.X, self.y, self.emrvr)
        self.assertGreater(len(X_relevant), 0)
        np.testing.assert_array_equal(X_relevant, self.X[self.emrvr.relevance_])
        np.testing.assert_array_equal(y_relevant, self.y[self.emrvr.relevance_])

    def test_skrvm_relevance_vectors_match_its_abscissas(self):
        X_relevant, y_relevant = get_relevant_vectors(self.X, self.y, self.rvr)
        self.assertGreater(len(X_relevant), 0)
        np.testing.assert_array_equal(
            np.sort(X_relevant.ravel()),
            np.sort(self.rvr.relevance_.ravel()),
        )

    def test_skrvm_relevance_pairs_exist_in_training_data(self):
        X_relevant, y_relevant = get_relevant_vectors(self.X, self.y, self.rvr)
        for x, target in zip(X_relevant.ravel(), y_relevant):
            matches = (self.X.ravel() == x) & (self.y == target)
            self.assertTrue(np.any(matches))


class BenchmarkTest(unittest.TestCase):
    def test_single_subplot(self):
        fig = benchmark(num_samples=30, num_figures=1, num_plot_points=200)
        self.assertEqual(len(fig.axes), 1)

    def test_three_subplots(self):
        fig = benchmark(num_samples=30, num_figures=3, num_plot_points=200)
        self.assertEqual(len(fig.axes), 3)


if __name__ == '__main__':
    unittest.main()
