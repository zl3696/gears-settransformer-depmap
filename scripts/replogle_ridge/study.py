"""Fit and score a training-only DepMap ridge baseline on joint-unseen Replogle."""

from pathlib import Path
import tempfile

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from gears.depmap import align_features, load_features
from replogle_data.io import digest, require, write_json
from replogle_data.workflow import REPOSITORY
from replogle_evaluation.artifacts import load_arrays, read_json, seal, source_hashes, verify_result, write_rows
from replogle_evaluation.dataset import EvaluationData
from replogle_evaluation.metrics import score
from replogle_evaluation.workflow import output_directory, require_output_root, targets


VARIANT = 'DepMap ridge'
ALPHAS = (0.1, 1., 10., 100., 1000., 10000.)
METHOD = 'replogle_depmap_ridge_v1'


def ridge_sources():
    return {name: digest(REPOSITORY / name) for name in (
        'scripts/replogle_depmap_ridge.py', 'scripts/replogle_ridge/study.py')}


def training_responses(data):
    """Read only fit rows and weight target means equally within each line."""
    view = data.train
    treated = view['target_ids'] >= 0
    size = data.target_count
    codes = view['cell_line_ids'][treated] * size + view['target_ids'][treated]
    groups, inverse = np.unique(codes, return_inverse=True)
    training_ids = groups[groups < size]
    require(len(training_ids) and np.array_equal(groups, np.r_[training_ids, size + training_ids]),
            'Joint fit must contain the same training targets in both lines')
    require(not np.intersect1d(training_ids, data.target_ids).size, 'Scoring target occurs in fit rows')
    rows = view['rows'][treated]
    totals = np.zeros((len(groups), len(data.genes)), dtype=np.float64)
    for start in range(0, len(rows), 1024):
        batch = slice(start, start + 1024)
        values = data.training_expression.read(rows[batch]).toarray().astype(np.float64)
        np.add.at(totals, inverse[batch], values)
    counts = np.bincount(inverse)
    means = (totals / counts[:, None]).reshape(2, len(training_ids), -1)
    controls = data.control_statistics()[0]
    return training_ids, means - controls[:, None, :]


def predict(model, features, matched, lines, target_ids, control_means):
    """Return condition-mean expression and the matching control reference."""
    effects = model['fallback'][lines].copy()
    available = matched[target_ids]
    for line in (0, 1):
        use = available & (lines == line)
        if np.any(use):
            embeddings = (features[target_ids[use]] - model['center']) / model['scale']
            effects[use] = embeddings @ model['weights'][line] + model['intercept'][line]
    reference = control_means[lines]
    return effects + reference, reference


def select_model(features, matched, training_ids, responses, data, validation):
    """Ridge is fit on covered training targets and selected on validation DE MSE."""
    covered = matched[training_ids]
    require(covered.sum() >= 2, 'Ridge requires at least two matched training targets')
    training_features = features[training_ids[covered]]
    center, scale = training_features.mean(0), training_features.std(0)
    scale[scale == 0] = 1.
    matrix = (training_features - center) / scale
    # Columns are independent. A shared factorization fits both line-specific maps.
    intercept = responses[:, covered].mean(1)
    centered = responses[:, covered] - intercept[:, None, :]
    joined = centered.transpose(1, 0, 2).reshape(len(matrix), -1)
    gram = matrix @ matrix.T
    fallback = responses.mean(1)
    observed_de = np.take_along_axis(validation['truth'], validation['de_indices'], axis=1)
    candidates, best, best_loss = [], None, np.inf
    for alpha in ALPHAS:
        factor = cho_factor(gram + alpha * np.eye(len(matrix)))
        weights = (matrix.T @ cho_solve(factor, joined)).reshape(len(center), 2, -1).transpose(1, 0, 2)
        model = dict(alpha=np.asarray(alpha), weights=weights, center=center, scale=scale,
                     intercept=intercept, fallback=fallback, training_ids=training_ids,
                     covered_training_ids=training_ids[covered])
        prediction, _ = predict(model, features, matched, data.lines, data.target_ids, validation['control_means'])
        prediction_de = np.take_along_axis(prediction, validation['de_indices'], axis=1)
        errors = np.mean((prediction_de - observed_de) ** 2, axis=1)
        by_line = [float(errors[data.lines == line].mean()) for line in (0, 1)]
        loss = float(np.mean(by_line))
        candidates.append(dict(alpha=alpha, k562_mse_de=by_line[0], rpe1_mse_de=by_line[1], mse_de=loss))
        if loss < best_loss:
            best, best_loss = model, loss
    require(best is not None, 'No finite validation ridge score')
    return best, candidates


def verify_run(directory):
    result = verify_result(directory)
    config = read_json(directory / 'evaluation_config.json')
    require(config['method'] == METHOD and config['ridge_sources'] == ridge_sources(), 'Ridge implementation differs')
    if config['partition'] == 'test':
        gate = directory.parent / 'val'
        verify_result(gate)
        require(config['validation_gate_sha256'] == digest(gate / 'manifest.json') and
                config['fit_sha256'] == digest(gate / 'ridge_model.npz'), 'Test fit or validation gate differs')
    return result


def run(data_dir, root, feature_path, seed, partition, protocol):
    require_output_root(root, data_dir)
    require(seed in protocol['split_seeds'] and partition in ('val', 'test'), 'Invalid split or partition')
    directory = output_directory(root, 'main', seed, VARIANT, partition)
    gate = directory.parent / 'val'
    fit_path = gate / 'ridge_model.npz'
    prior_sha = digest(feature_path)
    if directory.exists():
        verify_run(directory)
        config = read_json(directory / 'evaluation_config.json')
        require(config['depmap_sha256'] == prior_sha and config['data_directory'] == str(data_dir) and
                config['evaluation_protocol'] == protocol, 'Existing ridge evaluation uses a different input')
        return read_json(directory / 'summary.json')

    validated = None
    if partition == 'test':
        verify_run(gate)
        validated = read_json(gate / 'evaluation_config.json')

    data = EvaluationData(data_dir, 'main', seed, partition)
    try:
        require(set(data.lines.tolist()) == {0, 1}, 'Joint holdout requires both lines')
        prior = align_features(load_features(feature_path), data.perturbations)
        matched = prior.mask[data.target_nodes]
        features = prior.values[data.target_nodes].astype(np.float64)
        config = dict(method=METHOD, variant=VARIANT, protocol=data.protocol, split_seed=seed,
                      partition=partition, identity=data.identity, evaluation_protocol=protocol,
                      data_directory=str(data_dir), source_sha256=source_hashes(), ridge_sources=ridge_sources(),
                      depmap_sha256=prior_sha, depmap_aligned_sha256=prior.metadata['aligned_sha256'],
                      alpha_candidates=list(ALPHAS), validation_selection='equal_line_mean_mse_de',
                      missing_prior='equal_target_mean_training_response_by_line')
        if validated is not None:
            for key in ('depmap_sha256', 'depmap_aligned_sha256', 'evaluation_protocol', 'ridge_sources', 'data_directory'):
                require(config[key] == validated[key], f'Test ridge {key} differs from validation')
            require(config['identity']['data'] == validated['identity']['data'], 'Test frozen data differs from validation')
            config['validation_gate_sha256'] = digest(gate / 'manifest.json')
            config['fit_sha256'] = digest(fit_path)

        directory.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory.parent, prefix='building-') as temporary:
            stage = Path(temporary) / 'evaluation'
            stage.mkdir()
            write_json(stage / 'evaluation_config.json', config)
            if partition == 'val':
                training_ids, responses = training_responses(data)
                arrays, target_hash = targets(data, root, protocol)
                model, selection = select_model(features, matched, training_ids, responses, data, arrays)
                np.savez_compressed(stage / 'ridge_model.npz', **model)
                write_rows(stage / 'validation_selection.csv', selection)
            else:
                model = load_arrays(fit_path)
                live_training_ids = np.unique(data.train['target_ids'][data.train['target_ids'] >= 0])
                require(np.array_equal(live_training_ids, model['training_ids']) and
                        not np.intersect1d(model['training_ids'], data.target_ids).size,
                        'Stored ridge fit overlaps a scored target or differs from frozen fit targets')
                selection = None
            # Lock the prediction from the validation artifact before decoding test outcomes.
            prediction, references = predict(model, features, matched, data.lines, data.target_ids,
                                              data.control_statistics()[0])
            if partition == 'test':
                arrays, target_hash = targets(data, root, protocol)

            arrays.update(prediction=prediction, input_means=references)
            scores, conditions, similarity = score(arrays)
            if selection is not None:
                require(np.isclose(scores['metrics']['mse_de'], min(row['mse_de'] for row in selection),
                                   rtol=1e-12, atol=1e-14), 'Selected ridge prediction does not reproduce validation score')
            coverage = {str(target): bool(has_prior) for target, has_prior in zip(data.targets, matched[data.target_ids])}
            write_rows(stage / 'target_coverage.csv', [dict(target=target, depmap_exact_match=coverage[target])
                                                        for target in sorted(coverage)])
            np.savez_compressed(stage / 'scoring_inputs.npz', **arrays)
            write_rows(stage / 'per_condition_metrics.csv', conditions)
            write_rows(stage / 'per_target_similarity.csv', similarity)
            summary = dict(status='complete', protocol=data.protocol, split_seed=seed, variant=VARIANT,
                           partition=partition, scores=scores, target_manifest_sha256=target_hash,
                           alpha=float(model['alpha']), training_targets=len(model['training_ids']),
                           matched_training_targets=len(model['covered_training_ids']), matched_scored_targets=sum(coverage.values()),
                           scored_targets=len(coverage), test_evaluated=partition == 'test')
            write_json(stage / 'summary.json', summary)
            seal(stage)
            verify_result(stage)
            require(digest(feature_path) == prior_sha, 'DepMap bundle changed during evaluation')
            stage.rename(directory)
        verify_run(directory)
        return summary
    finally:
        data.close()
