"""Audit the published transfer panels and compare them with DepMap ridge."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from replogle_data.io import digest, require, write_json
from replogle_evaluation.artifacts import check_seal, load_arrays, read_json, read_rows, seal, source_hashes, write_rows
from replogle_evaluation.metrics import LINES, score
from replogle_evaluation.workflow import output_directory
from .comparison import GEARS_DATA, GEARS_PRIOR, summarize
from .transfer import DIRECTIONS, VARIANT, verify_run


COMMIT = 'ce8c6af5a73f269a0525b4e139097b29038a2520'
COPY_EFFECT = 'Copy-effect'
MODEL_LABELS = {
    'A': 'GEARS',
    'B': 'GEARS + cell line',
    'C': 'GEARS + cell line + DepMap',
    COPY_EFFECT: COPY_EFFECT,
    VARIANT: VARIANT,
}
MANIFESTS = {
    'k562_to_rpe1': 'c0f44d3d306662ba32df045ad7687a7e72f7407409567d892928c4d56e2b6acc',
    'rpe1_to_k562': 'a2e9f83a092dd803cdfc2eead7e4447263efed5b6cbba4e065d0432048a45050',
}
METRICS = {'mse': 'MSE ↓', 'mse_de': 'DE MSE ↓', 'pearson': 'Pearson ↑',
           'pearson_de': 'DE Pearson ↑', 'response_pearson': 'Response Pearson ↑'}


def published_panel(root, task, seeds):
    folder = root / task.replace('_', '-')
    manifest = folder / 'manifest.json'
    require(digest(manifest) == MANIFESTS[task], 'Transfer manifest differs from the pinned publication')
    files = read_json(manifest)['files']
    needed = ('configuration.json', 'split_metrics.csv', 'paired_per_target_differences.csv')
    for name in needed:
        require(digest(folder / name) == files[name], f'Published transfer file differs: {name}')
    config = read_json(folder / 'configuration.json')
    require(config['protocol'] == task and config['partition'] == 'test' and config['seeds'] == seeds
            and config['complete_five_split'] and config['source_sha256'] == source_hashes(),
            'Published transfer study differs from the local split or scorer contract')
    metrics = {(int(row['split_seed']), row['variant'], row['metric']): float(row['value'])
               for row in read_rows(folder / 'split_metrics.csv') if row['scope'] == 'overall'}
    pairs = read_rows(folder / 'paired_per_target_differences.csv')
    return metrics, pairs, {name: files[name] for name in needed}


def audit_panel(arrays, local, published, pairs, seed, destination):
    """Use the exact published Copy-effect anchor to audit panel correspondence."""
    ids = {row['condition'] for row in local}
    for model, reference in [('B', 'A'), ('C', 'B'), ('B', COPY_EFFECT), ('C', COPY_EFFECT)]:
        compared = [row for row in pairs if int(row['split_seed']) == seed
                    and row['model'] == model and row['reference'] == reference]
        require(len(compared) == len(ids) and {row['condition'] for row in compared} == ids
                and all(row['cell_line'] == destination for row in compared), 'Published transfer target panel differs')
    copied, _, _ = score({**arrays, 'prediction': arrays['copy_prediction']})
    errors = {metric: abs(copied['metrics'][metric] - published[seed, COPY_EFFECT, metric]) for metric in METRICS}
    require(max(errors.values()) <= 1e-10, 'Recomputed Copy-effect scores differ from the publication')
    return errors


def render_report(path, metrics, provenance):
    point = {(row['direction'], row['model'], row['metric']): row for row in metrics}
    lines = ['# Replogle DepMap ridge transfer comparison', '',
             'Five held-out destination splits per direction. Values are mean ± sample SD across splits.',
             'Copy-effect uses the measured source response and adds the destination control mean.',
             'DepMap ridge adds a learned destination-minus-source response adjustment to the measured source response.', '']
    for task, destination in DIRECTIONS.items():
        lines += [f'## {LINES[1 - destination]} → {LINES[destination]}', '',
                  '| Model | ' + ' | '.join(METRICS.values()) + ' |', '|---|---:|---:|---:|---:|---:|']
        best = {m: (min if m.startswith('mse') else max)(point[task, model, m]['mean'] for model in MODEL_LABELS)
                for m in METRICS}
        for model, label in MODEL_LABELS.items():
            cells = []
            for metric in METRICS:
                value = point[task, model, metric]
                field = f"{value['mean']:.4f} ± {value['sample_sd']:.4f}"
                cells.append(f'**{field}**' if value['mean'] == best[metric] else field)
            lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
        lines.append('')
    lines += ['## Provenance', '',
              f'The A/B/C and Copy-effect scores come from the [published transfer study](https://github.com/zl3696/gears-settransformer-depmap/tree/{COMMIT}/results/replogle/transfer).',
              'The local and published dataset archive hashes differ. The audit confirms destination target IDs for every split and reproduces the published Copy-effect scores on all five metrics.',
              f'Maximum absolute Copy-effect score discrepancy was {provenance["max_copy_effect_difference"]:.3g}.',
              'Split SD describes variability across overlapping splits.']
    path.write_text('\n'.join(lines) + '\n')


def compare(root, published_root, seeds):
    records, paired, audits = [], [], []
    publication, bundles = {}, set()
    for task, destination in DIRECTIONS.items():
        published, pairs, publication[task] = published_panel(published_root, task, seeds)
        for seed in seeds:
            directory = output_directory(root, task, seed, VARIANT, 'test')
            verify_run(directory)
            config = read_json(directory / 'evaluation_config.json')
            require(config['depmap_sha256'] == GEARS_PRIOR, 'Published GEARS C used a different DepMap prior')
            bundles.add(config['identity']['data']['bundle_sha256'])
            summary = read_json(directory / 'summary.json')
            arrays = load_arrays(directory / 'scoring_inputs.npz')
            conditions = read_rows(directory / 'per_condition_metrics.csv')
            errors = audit_panel(arrays, conditions, published, pairs, seed, LINES[destination])
            audits.append(dict(direction=task, split_seed=seed, alpha=summary['alpha'],
                               targets=len(conditions), matched_targets=summary['matched_scored_targets'],
                               test_manifest_sha256=digest(directory / 'manifest.json'), copy_effect_absolute_error=errors))
            for metric in METRICS:
                ridge = summary['scores']['metrics'][metric]
                for model in MODEL_LABELS:
                    value = ridge if model == VARIANT else published[seed, model, metric]
                    records.append(dict(direction=task, split_seed=seed, model=model, metric=metric, value=value))
                    if model != VARIANT:
                        paired.append(dict(direction=task, split_seed=seed, model=VARIANT, reference=model,
                                           metric=metric, value=ridge - value))

    require(len(bundles) == 1, 'Ridge directions used different dataset bundles')
    means = summarize(records, ('direction', 'model', 'metric'))
    differences = summarize(paired, ('direction', 'model', 'reference', 'metric'))
    provenance = dict(gears_commit=COMMIT, published_manifests_sha256=MANIFESTS, published_files_sha256=publication,
                      depmap_sha256=GEARS_PRIOR, local_dataset_sha256=bundles.pop(), published_dataset_sha256=GEARS_DATA,
                      max_copy_effect_difference=max(max(r['copy_effect_absolute_error'].values()) for r in audits),
                      split_audits=audits)
    destination = Path(root) / 'comparison'
    with TemporaryDirectory(dir=root, prefix='building-comparison-') as temporary:
        stage = Path(temporary) / 'comparison'
        stage.mkdir()
        write_rows(stage / 'split_metrics.csv', records)
        write_rows(stage / 'metric_summary.csv', means)
        write_rows(stage / 'paired_split_differences.csv', paired)
        write_rows(stage / 'paired_difference_summary.csv', differences)
        write_json(stage / 'provenance.json', provenance)
        render_report(stage / 'report.md', means, provenance)
        seal(stage)
        if destination.exists():
            require(check_seal(stage) == check_seal(destination), 'Stored transfer comparison differs from regenerated results')
        else:
            stage.rename(destination)
    return dict(report=str(destination / 'report.md'), audited_splits=len(audits),
                max_copy_effect_difference=provenance['max_copy_effect_difference'])
