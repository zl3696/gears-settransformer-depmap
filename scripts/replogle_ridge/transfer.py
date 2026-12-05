"""Predict destination responses from source measurements and a DepMap ridge adjustment."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.linear_model import Ridge

from gears.depmap import align_features, load_features
from replogle_data.io import digest, require, write_json
from replogle_data.workflow import REPOSITORY
from replogle_evaluation.artifacts import load_arrays, read_json, seal, source_hashes, verify_result, write_rows
from replogle_evaluation.dataset import EvaluationData
from replogle_evaluation.metrics import LINES, score
from replogle_evaluation.workflow import output_directory, require_output_root, targets
from .study import ALPHAS, VARIANT


DIRECTIONS = {'k562_to_rpe1': 1, 'rpe1_to_k562': 0}
METHOD = 'replogle_depmap_ridge_transfer_v1'


def fit_sources():
    return {name: digest(REPOSITORY / name) for name in (
        'scripts/replogle_ridge/transfer.py', 'scripts/replogle_ridge/study.py')}


def fit_target_ids(data, destination):
    train = data.train
    ids = np.unique(train['target_ids'][(train['cell_line_ids'] == destination) & (train['target_ids'] >= 0)])
    require(ids.size > 0 and not np.intersect1d(ids, data.target_ids).size,
            'Destination fit and evaluation targets must be disjoint')
    return ids


def training_adjustments(data, destination, target_ids):
    """Average paired training cells, then subtract their control-relative responses."""
    train = data.train
    take = np.isin(train['target_ids'], target_ids)
    rows = train['rows'][take]
    groups = train['cell_line_ids'][take] * len(target_ids) + np.searchsorted(target_ids, train['target_ids'][take])
    totals = np.zeros((2 * len(target_ids), len(data.genes)))
    counts = np.bincount(groups, minlength=len(totals))
    require(np.all(counts > 0), 'Each destination fit target requires both training responses')
    for start in range(0, len(rows), 1024):
        batch = slice(start, start + 1024)
        values = data.training_expression.read(rows[batch]).toarray().astype(np.float64)
        np.add.at(totals, groups[batch], values)
    means = (totals / counts[:, None]).reshape(2, len(target_ids), -1)
    responses = means - data.control_statistics()[0][:, None, :]
    return responses[destination] - responses[1 - destination]


def predict(model, features, available, copied):
    prediction = copied + model['fallback']
    standardized = (features[available] - model['center']) / model['scale']
    prediction[available] = copied[available] + standardized @ model['weights'] + model['intercept']
    return prediction


def select_model(features, matched, fit_ids, adjustment, scoring_ids, copied, validation):
    covered = matched[fit_ids]
    require(covered.sum() >= 2, 'Ridge requires at least two matched training targets')
    fit = features[fit_ids[covered]]
    center, scale = fit.mean(0), fit.std(0)
    scale[scale == 0.] = 1.
    fit = (fit - center) / scale
    fallback = adjustment.mean(0)
    indices = validation['de_indices']
    measured = np.take_along_axis(validation['truth'], indices, axis=1)
    candidates, best, best_loss = [], None, np.inf
    for alpha in ALPHAS:
        ridge = Ridge(alpha=alpha, solver='cholesky').fit(fit, adjustment[covered])
        model = dict(alpha=np.asarray(alpha), center=center, scale=scale, weights=ridge.coef_.T,
                     intercept=ridge.intercept_, fallback=fallback, training_ids=fit_ids,
                     covered_training_ids=fit_ids[covered])
        prediction = predict(model, features[scoring_ids], matched[scoring_ids], copied)
        residual = np.take_along_axis(prediction, indices, axis=1) - measured
        loss = float(np.mean(residual ** 2))
        candidates.append(dict(alpha=alpha, mse_de=loss))
        if loss < best_loss:
            best, best_loss = model, loss
    require(best is not None, 'No finite validation DE MSE')
    return best, candidates


def verify_run(directory):
    result = verify_result(directory)
    config = read_json(directory / 'evaluation_config.json')
    require(config['method'] == METHOD and config['fit_sources'] == fit_sources(), 'Transfer estimator version differs')
    if config['partition'] == 'test':
        gate = directory.parent / 'val'
        verify_run(gate)
        require(config['validation_gate_sha256'] == digest(gate / 'manifest.json') and
                config['fit_sha256'] == digest(gate / 'ridge_model.npz'), 'Validation fit or gate differs')
    return result


def run(data_dir, root, prior_path, task, seed, partition, protocol):
    require_output_root(root, data_dir)
    directory = output_directory(root, task, seed, VARIANT, partition)
    gate = directory.parent / 'val'
    prior_sha = digest(prior_path)
    if directory.exists():
        verify_run(directory)
        config = read_json(directory / 'evaluation_config.json')
        require(config['depmap_sha256'] == prior_sha and config['data_directory'] == str(data_dir)
                and config['evaluation_protocol'] == protocol, 'Existing transfer uses a different input')
        return read_json(directory / 'summary.json')

    data = EvaluationData(data_dir, task, seed, partition)
    try:
        destination = DIRECTIONS[task]
        require(np.all(data.lines == destination), 'Transfer evaluation must contain the destination line only')
        prior = align_features(load_features(prior_path), data.perturbations)
        features = prior.values[data.target_nodes].astype(np.float64)
        matched = prior.mask[data.target_nodes]
        fit_ids = fit_target_ids(data, destination)
        config = dict(method=METHOD, variant=VARIANT, protocol=task, split_seed=seed, partition=partition,
                      source_line=LINES[1 - destination], destination_line=LINES[destination], identity=data.identity,
                      data_directory=str(data_dir), evaluation_protocol=protocol, source_sha256=source_hashes(),
                      fit_sources=fit_sources(), depmap_sha256=prior_sha, alpha_candidates=list(ALPHAS),
                      fallback='mean_training_destination_minus_source_response')
        if partition == 'test':
            verify_run(gate)
            validation_config = read_json(gate / 'evaluation_config.json')
            fit_contract = {**config, 'partition': 'val', 'identity': validation_config['identity']}
            require(fit_contract == validation_config and config['identity']['data'] == validation_config['identity']['data'],
                    'Test inputs differ from the validation fit')
            config.update(validation_gate_sha256=digest(gate / 'manifest.json'), fit_sha256=digest(gate / 'ridge_model.npz'))

        directory.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory.parent, prefix='building-') as temporary:
            stage = Path(temporary) / 'evaluation'
            stage.mkdir()
            write_json(stage / 'evaluation_config.json', config)
            copied, references = data.copy_effect()
            if partition == 'val':
                adjustment = training_adjustments(data, destination, fit_ids)
                arrays, target_hash = targets(data, root, protocol)
                model, candidates = select_model(features, matched, fit_ids, adjustment, data.target_ids, copied, arrays)
                np.savez_compressed(stage / 'ridge_model.npz', **model)
                write_rows(stage / 'validation_selection.csv', candidates)
            else:
                model = load_arrays(gate / 'ridge_model.npz')
                require(np.array_equal(model['training_ids'], fit_ids), 'Saved fit target membership differs')

            prediction = predict(model, features[data.target_ids], matched[data.target_ids], copied)
            if partition == 'test':
                arrays, target_hash = targets(data, root, protocol)
            arrays.update(prediction=prediction, input_means=references, copy_prediction=copied,
                          depmap_exact_match=matched[data.target_ids])
            scores, conditions, similarity = score(arrays)
            if partition == 'val':
                require(np.isclose(scores['metrics']['mse_de'], min(row['mse_de'] for row in candidates),
                                   rtol=1e-12, atol=1e-14), 'Selected model does not reproduce validation DE MSE')
            write_rows(stage / 'per_condition_metrics.csv', conditions)
            write_rows(stage / 'per_target_similarity.csv', similarity)
            np.savez_compressed(stage / 'scoring_inputs.npz', **arrays)
            summary = dict(status='complete', protocol=task, split_seed=seed, variant=VARIANT, partition=partition,
                           scores=scores, target_manifest_sha256=target_hash, alpha=float(model['alpha']),
                           training_targets=len(fit_ids), matched_training_targets=len(model['covered_training_ids']),
                           scored_targets=len(conditions), matched_scored_targets=int(matched[data.target_ids].sum()),
                           test_evaluated=partition == 'test')
            write_json(stage / 'summary.json', summary)
            require(digest(prior_path) == prior_sha, 'DepMap bundle changed during evaluation')
            seal(stage)
            verify_result(stage)
            stage.rename(directory)
        verify_run(directory)
        return summary
    finally:
        data.close()
