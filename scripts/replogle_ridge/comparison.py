"""Compare sealed ridge results with the pinned, published GEARS test export."""

from collections import defaultdict
from pathlib import Path
import tempfile

import numpy as np

from replogle_data.io import digest, require, write_json
from replogle_evaluation.artifacts import check_seal, load_arrays, read_json, read_rows, seal, source_hashes, write_rows
from replogle_evaluation.metrics import statistics
from replogle_evaluation.workflow import output_directory
from .study import VARIANT, verify_run


GEARS_COMMIT = '8f1467476227252e49f9964bfb5b1d597af51bc3'
GEARS_MANIFEST = 'e1510c897d1c266a91597f21da1946ac6bbad308eb71957d0ee810612f2207ad'
GEARS_DATA = '8f27751a4ae187f40b45b19fbf92b8f9ea980a70582e3fdbf5048befb42f7028'
GEARS_PRIOR = '9223da67cae34929ff6780aa40e07052b4e92dde684c2c76fb633a87fd648507'
MODELS = ('A', 'B', 'C', VARIANT)
METRICS = (('K562', 'response_pearson', 'K562 Pearson delta'),
           ('RPE1', 'response_pearson', 'RPE1 Pearson delta'),
           ('cross_line', 'response_difference_mse', 'K562 − RPE1 response MSE'),
           ('cross_line', 'similarity_mae', 'Cross-line similarity MAE'))


def published_files(directory, seeds):
    manifest_path = directory / 'manifest.json'
    require(digest(manifest_path) == GEARS_MANIFEST, 'GEARS publication manifest differs from the pinned commit')
    files = ['configuration.json', 'split_metrics.csv', *(f'similarity_split{seed}.csv' for seed in seeds)]
    manifest = read_json(manifest_path)['files']
    for name in files:
        require(digest(directory / name) == manifest[name], f'Published GEARS file differs: {name}')
    config = read_json(directory / 'configuration.json')
    require(config['protocol'] == 'joint_unseen' and config['partition'] == 'test' and config['seeds'] == seeds
            and config['variants'] == list(MODELS[:3]) and config['complete_five_split'], 'GEARS split protocol differs')
    require(config['source_sha256'] == source_hashes(), 'Published GEARS scoring source differs from ridge scorer')
    return {name: manifest[name] for name in files}


def number(value):
    return float(value) if value != '' else None


def average(values):
    valid = [value for value in values if value is not None]
    return float(np.mean(valid)) if valid else None


def cross_value(row, metric):
    key = 'similarity_absolute_error' if metric == 'similarity_mae' else metric
    return number(row[key])


def cross_checks(published, ridge):
    """Check test targets, cell counts and outcome fingerprints across bundles."""
    require(set(published) == set(ridge) and set(ridge), 'Published GEARS targets differ from ridge test targets')
    similarity_error = []
    for target, row in ridge.items():
        source = published[target]
        for key in ('k562_cells', 'rpe1_cells'):
            require(source[key] == row[key], f'Published test cell count differs for {target}')
        a, b = (number(item['measured_similarity']) for item in (row, source))
        if a is None or b is None:
            require(a is None and b is None, f'Measured similarity validity differs for {target}')
        else:
            require(np.isclose(a, b, rtol=1e-8, atol=1e-8), f'Measured similarity differs for {target}')
            similarity_error.append(abs(a - b))
    return max(similarity_error, default=0.)


def summarize(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row['value'])
    return [dict(zip(keys, group), **statistics(values)) for group, values in groups.items()]


def render_report(path, metrics, differences, counts, bundles):
    point = {(row['population'], row['model'], row['scope'], row['metric']): row for row in metrics}
    deltas = {(row['model'], row['reference'], row['scope'], row['metric']): row
              for row in differences if row['population'] == 'all targets'}

    def format_cell(row):
        if row is None or row['mean'] is None:
            return '—'
        sd = row['sample_sd']
        return f"{row['mean']:.5f} ± {sd:.5f}" if sd is not None else f"{row['mean']:.5f}"

    lines = ['# Replogle joint-unseen test comparison', '',
             'Five held-out splits. Values are mean ± sample SD across split scores.',
             'Higher Pearson delta is better. Lower response MSE and similarity MAE are better.', '',
             '| Model | ' + ' | '.join(label for _, _, label in METRICS) + ' |',
             '|---|---:|---:|---:|---:|']
    for model in MODELS:
        cells = [format_cell(point.get(('all targets', model, scope, metric))) for scope, metric, _ in METRICS]
        lines.append(f'| {model if model == VARIANT else "GEARS " + model} | ' + ' | '.join(cells) + ' |')
    lines += ['', '## Paired split differences', '',
              '| Model minus reference | ' + ' | '.join(label for _, _, label in METRICS) + ' |',
              '|---|---:|---:|---:|---:|']
    for model, reference in (('C', VARIANT), ('C', 'B'), ('B', 'A')):
        cells = [format_cell(deltas.get((model, reference, scope, metric))) for scope, metric, _ in METRICS]
        lines.append(f'| {model} − {reference} | ' + ' | '.join(cells) + ' |')
    lines += ['', '## Targets with an exact DepMap match', '',
              'Matched test targets across splits 1–5: ' + ', '.join(map(str, counts)) + '.',
              'The published GEARS export supplies split-level Pearson delta and per-target cross-line scores.', '',
              '| Model | ' + ' | '.join(label for _, _, label in METRICS) + ' |',
              '|---|---:|---:|---:|---:|']
    for model in MODELS:
        cells = [format_cell(point.get(('DepMap matched', model, scope, metric))) for scope, metric, _ in METRICS]
        lines.append(f'| {model if model == VARIANT else "GEARS " + model} | ' + ' | '.join(cells) + ' |')
    lines += ['', '## Provenance', '',
              f'GEARS scores come from the [published test export](https://github.com/zl3696/gears-settransformer-depmap/blob/{GEARS_COMMIT}/results/replogle/joint-unseen/README.md).',
              'The DepMap prior and evaluation code match the published run. The dataset archive hashes differ.',
              'The audit checks every split’s target IDs, both cell counts, measured response similarities, and measured contrast magnitudes.',
              f'Local data bundle SHA256: `{bundles["local"]}`.', f'Published GEARS data bundle SHA256: `{bundles["published"]}`.',
              'The five splits overlap, so the split SDs describe variability rather than independent biological replication.']
    path.write_text('\n'.join(lines) + '\n')


def compare(root, published, seeds):
    publication = published_files(published, seeds)
    published_metrics = {(int(row['split_seed']), row['variant'], row['scope'], row['metric']): number(row['value'])
                         for row in read_rows(published / 'split_metrics.csv')}
    split_rows, paired, audits, coverage_counts, fit_manifests = [], [], [], [], {}
    local_bundle = None
    for seed in seeds:
        directory = output_directory(root, 'main', seed, VARIANT, 'test')
        verify_run(directory)
        config = read_json(directory / 'evaluation_config.json')
        require(config['depmap_sha256'] == GEARS_PRIOR, 'Ridge and published GEARS did not use the same DepMap prior')
        bundle = config['identity']['data']['bundle_sha256']
        require(local_bundle in (None, bundle), 'Ridge test bundles differ across splits')
        local_bundle = bundle
        fit_manifests[str(seed)] = digest(directory / 'manifest.json')
        arrays = read_json(directory / 'summary.json')['scores']
        ridge_conditions = read_rows(directory / 'per_condition_metrics.csv')
        ridge_targets = {row['target']: row for row in read_rows(directory / 'per_target_similarity.csv')}
        coverage = {row['target']: row['depmap_exact_match'] == 'True' for row in read_rows(directory / 'target_coverage.csv')}
        require(set(coverage) == set(ridge_targets), 'Ridge coverage and scored target sets differ')
        coverage_counts.append(sum(coverage.values()))
        published_targets = read_rows(published / f'similarity_split{seed}.csv')
        cross = {model: {row['target']: row for row in published_targets if row['variant'] == model} for model in MODELS[:3]}
        cross[VARIANT] = ridge_targets
        similarity_error = max(cross_checks(cross[model], ridge_targets) for model in MODELS[:3])

        # Variant A predicts a shared response, up to float32 inference roundoff.
        # Compare contrast RMS in expression units against that null prediction.
        saved = load_arrays(directory / 'scoring_inputs.npz')
        truth = saved['truth'] - saved['control_means'][saved['lines']]
        left, right = saved['lines'] == 0, saved['lines'] == 1
        require(np.array_equal(saved['targets'][left], saved['targets'][right]), 'Saved paired target order differs')
        observed_mse = np.mean((truth[left] - truth[right]) ** 2, axis=1)
        a_errors = np.array([number(cross['A'][target]['response_difference_mse']) for target in saved['targets'][left]])
        require(np.allclose([number(row['predicted_similarity']) for row in cross['A'].values()], 1.,
                            rtol=0., atol=1e-8), 'Published GEARS A predictions differ across cell lines')
        rms_error = float(np.max(np.abs(np.sqrt(observed_mse) - np.sqrt(a_errors))))
        require(rms_error <= 1e-6, 'Measured response contrast differs from published GEARS A reference')
        audits.append(dict(split_seed=seed, matched_targets=sum(coverage.values()), targets=len(coverage),
                           max_measured_similarity_difference=similarity_error,
                           max_measured_contrast_rms_difference=rms_error,
                           max_measured_contrast_mse_difference=float(np.max(np.abs(observed_mse - a_errors)))))

        for population, targets in [('all targets', set(coverage)), ('DepMap matched', {key for key, value in coverage.items() if value})]:
            by_model = {}
            for model in MODELS:
                metrics = {}
                for scope, name, _ in METRICS:
                    if scope == 'cross_line':
                        value = average(cross_value(cross[model][target], name) for target in sorted(targets))
                        if model != VARIANT and population == 'all targets':
                            require(np.isclose(value, published_metrics[seed, model, scope, name], atol=1e-12),
                                    'Published cross-line split mean disagrees with its per-target rows')
                    elif model == VARIANT:
                        value = average(number(row[name]) for row in ridge_conditions
                                        if row['cell_line'] == scope and row['target'] in targets)
                        if population == 'all targets':
                            require(np.isclose(value, arrays['by_cell_line'][scope][name], atol=1e-12),
                                    'Ridge split mean disagrees with its per-condition rows')
                    elif population == 'all targets':
                        value = published_metrics[seed, model, scope, name]
                    else:
                        continue
                    metrics[scope, name] = value
                    split_rows.append(dict(split_seed=seed, population=population, model=model, scope=scope,
                                           metric=name, value=value, targets=len(targets)))
                by_model[model] = metrics
            for model, reference in (('C', VARIANT), ('C', 'B'), ('B', 'A')):
                for scope, name, _ in METRICS:
                    key = (scope, name)
                    if key not in by_model[model] or key not in by_model[reference]:
                        continue
                    if scope == 'cross_line':
                        valid_deltas = []
                        for target in sorted(targets):
                            a, b = (cross_value(cross[side][target], name) for side in (model, reference))
                            if a is not None and b is not None:
                                valid_deltas.append(a - b)
                        value = average(valid_deltas)
                    else:
                        a, b = by_model[model][key], by_model[reference][key]
                        value = a - b if a is not None and b is not None else None
                    paired.append(dict(split_seed=seed, population=population, model=model, reference=reference,
                                       scope=scope, metric=name, value=value))

    metrics = summarize(split_rows, ('population', 'model', 'scope', 'metric'))
    differences = summarize(paired, ('population', 'model', 'reference', 'scope', 'metric'))
    destination = Path(root) / 'comparison'
    bundles = dict(local=local_bundle, published=GEARS_DATA)
    with tempfile.TemporaryDirectory(dir=root, prefix='building-comparison-') as temporary:
        stage = Path(temporary) / 'comparison'
        stage.mkdir()
        write_rows(stage / 'split_metrics.csv', split_rows)
        write_rows(stage / 'metric_summary.csv', metrics)
        write_rows(stage / 'paired_split_differences.csv', paired)
        write_rows(stage / 'paired_difference_summary.csv', differences)
        write_json(stage / 'provenance.json', dict(gears_commit=GEARS_COMMIT, gears_source_sha256=publication,
                   ridge_test_manifest_sha256=fit_manifests, depmap_sha256=GEARS_PRIOR, bundles=bundles, audits=audits))
        render_report(stage / 'report.md', metrics, differences, coverage_counts, bundles)
        seal(stage)
        if destination.exists():
            require(check_seal(stage) == check_seal(destination), 'Stored comparison differs from regenerated results')
        else:
            stage.rename(destination)
    return dict(report=str(destination / 'report.md'), audited_splits=audits)
