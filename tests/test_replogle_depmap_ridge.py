"""Check the ridge fit and its matched cross-line scoring contract."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
from numpy.testing import assert_allclose
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT)]

from replogle_evaluation.metrics import score
from replogle_ridge.comparison import cross_checks
from replogle_ridge.study import predict, select_model
from replogle_ridge import transfer


class DepMapRidgeTests(TestCase):
    def test_transfer_adjustment_uses_paired_fit_targets_and_preserves_the_source_response(self):
        expression = np.array([[2., 8.], [4., 10.], [80., 80.], [5., 9.], [9., 15.]])
        controls = np.array([[1., 2.], [3., 4.]])
        train = dict(rows=np.arange(5), cell_line_ids=np.array([0, 0, 0, 1, 1]), target_ids=np.array([0, 1, 2, 0, 1]))
        read = lambda rows: csr_matrix(expression[rows])
        data = SimpleNamespace(train=train, target_ids=np.array([2]), genes=['a', 'b'],
                               training_expression=SimpleNamespace(read=read), control_statistics=lambda: (controls,))
        ids = transfer.fit_target_ids(data, destination=1)
        assert_allclose(ids, [0, 1])
        adjustment = transfer.training_adjustments(data, destination=1, target_ids=ids)
        assert_allclose(adjustment, [[1., -1.], [3., 3.]])
        model = dict(center=np.zeros(1), scale=np.ones(1), weights=np.array([[1., 2.]]),
                     intercept=np.array([1., -1.]), fallback=adjustment.mean(0))
        copied = np.array([[25., 50.], [100., 300.]])
        prediction = transfer.predict(model, np.array([[2.], [60.]]), np.array([True, False]), copied)
        assert_allclose(prediction, [[28., 53.], [102., 301.]])
        with self.assertRaisesRegex(ValueError, 'must be disjoint'):
            transfer.fit_target_ids(data, destination=0)

    def test_selected_fit_matches_independent_normal_equations(self):
        features = np.array([[0., 9.], [1., 9.], [2., 9.], [80., 9.], [3., 9.], [900., 9.]])
        matched = np.array([True, True, True, False, True, False])
        training_ids = np.arange(4)
        slope = np.array([[1., 3.], [2., -1.]])
        responses = features[:4, 0][None, :, None] * slope[:, None, :]
        data = SimpleNamespace(lines=np.array([0, 0, 1, 1]), target_ids=np.array([4, 5, 4, 5]))
        controls = np.array([[10., 11.], [21., 22.]])
        expected_effect = np.array([[3., 9.], [0., 0.], [6., -3.], [0., 0.]])
        validation = dict(truth=expected_effect + controls[data.lines], control_means=controls,
                          de_indices=np.tile([0, 1], (4, 1)))

        model, candidates = select_model(features, matched, training_ids, responses, data, validation)
        self.assertEqual(model['alpha'], min(candidates, key=lambda row: row['mse_de'])['alpha'])
        assert_allclose(model['center'], [1., 9.])
        standardized = (features[:3] - model['center']) / model['scale']
        for line in (0, 1):
            centered = responses[line, :3] - responses[line, :3].mean(0)
            expected = np.linalg.solve(standardized.T @ standardized + model['alpha'] * np.eye(2),
                                       standardized.T @ centered)
            assert_allclose(model['weights'][line], expected, atol=1e-12)
        predicted, references = predict(model, features, matched, data.lines, data.target_ids, controls)
        assert_allclose(references, controls[data.lines])
        assert_allclose((predicted - references)[[1, 3]], responses.mean(1))

    def test_ridge_predictions_use_signed_contrasts_after_centering(self):
        controls = np.array([[10., 11., 12.], [20., 21., 22.]])
        observed = np.array([[2., 0., 1.], [-1., 1., 4.]])
        result, _, target_rows = score(dict(prediction=observed[::-1] + controls, truth=observed + controls,
            input_means=controls, control_means=controls, lines=np.array([0, 1]), targets=np.array(['gene', 'gene']),
            counts=np.array([10, 9]), low_cell_count=30, de_indices=np.tile([0, 1], (2, 1))))
        self.assertEqual(result['cross_line']['similarity_mae'], 0.)
        self.assertAlmostEqual(result['cross_line']['response_difference_mse'], 4 * np.mean((observed[0] - observed[1]) ** 2))
        ridge = {row['target']: {key: str(value) for key, value in row.items()} for row in target_rows}
        self.assertEqual(cross_checks(ridge, ridge), 0.)
        wrong_count = {'gene': dict(ridge['gene'], k562_cells='11')}
        with self.assertRaisesRegex(ValueError, 'test cell count differs'):
            cross_checks(wrong_count, ridge)
