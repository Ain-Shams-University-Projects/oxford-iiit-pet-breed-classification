"""Persist frozen handcrafted features. Never overwrite an existing run directory."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import sys
import time
import numpy as np
from src.common.data_io import load_split, load_rgb
from src.preprocessing.pipeline import load_experiments, preprocess_image
from src.method1_handcrafted.colour_features import colour_features
from src.method1_handcrafted.lbp_features import lbp_features
from src.method1_handcrafted.glcm_features import glcm_features
from src.method1_handcrafted.hog_features import hog_blocks, pool_hog_blocks
from src.method1_handcrafted.handcrafted_dictionary import handcrafted_feature_dictionary

SPLITS = ('train', 'val', 'test')
TIMES = ('io_s', 'preprocessing_s', 'colour_s', 'lbp_s', 'glcm_s', 'hog_s', 'pooled_incremental_s')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def provenance(root):
    paths = list((root / 'src').rglob('*.py')) + list((root / 'splits').glob('*'))
    paths += [root / 'configs/preprocessing.json', root / 'results/data_audit.json']
    paths += [p for p in root.glob('requirements-s9*.txt')]
    return {p.relative_to(root).as_posix(): sha256(p) for p in sorted(paths) if p.is_file()}


def prepare(root, output, config_name):
    root, output = Path(root).resolve(), Path(output).resolve()
    configs = load_experiments(root / 'configs/preprocessing.json')
    selected = [c for c in configs if c['name'] == config_name]
    if len(selected) != 1:
        raise ValueError(f'Unknown configuration: {config_name}')
    records = {split: load_split(root, split) for split in SPLITS}
    ids = [row['image_id'] for rows in records.values() for row in rows]
    if len(ids) != len(set(ids)) or any(not rows for rows in records.values()):
        raise ValueError('Empty split or duplicate/overlapping image IDs')
    frozen = json.loads((root / 'splits/split_manifest.json').read_text(encoding='utf-8'))
    dataset = Path(frozen['dataset_root']).resolve()
    if output == dataset or output.is_relative_to(dataset):
        raise ValueError('Output must be outside the dataset')
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    for rows in records.values():
        for row in rows:
            if not row['image_path'].is_file():
                raise FileNotFoundError(row['image_path'])
    dictionary = handcrafted_feature_dictionary(selected[0])
    needed = len(ids) * dictionary['feature_count'] * 8
    existing = output.parent
    while not existing.exists():
        existing = existing.parent
    if shutil.disk_usage(existing).free < needed + 32 * 1024 * 1024:
        raise OSError('Insufficient free space for float64 matrices and metadata')
    return root, output, selected[0], records, dictionary


def extract_cache(project_root, output_dir, config_name='baseline_128', check_only=False):
    root, output, config, records, dictionary = prepare(project_root, output_dir, config_name)
    width = dictionary['feature_count']
    plan = {s: [len(records[s]), width] for s in SPLITS}
    if check_only:
        return {'status': 'preflight_passed', 'configuration': config, 'shapes': plan,
                'matrix_bytes_without_headers': sum(n * d * 8 for n, d in plan.values())}
    inputs = provenance(root)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        'schema_version': 1, 'status': 'incomplete', 'feature_set': 'all_handcrafted',
        'started_utc': datetime.now(timezone.utc).isoformat(), 'project_root': str(root),
        'configuration': config, 'dtype': 'float64', 'shapes': plan,
        'input_files_sha256': inputs,
        'component_column_ranges': dictionary['component_column_ranges'],
        'fit_policy': 'No learned fitting or selection. TEST is used only for deterministic extraction.',
        'environment': {'python': sys.version, 'executable': sys.executable,
                        'platform': platform.platform(), 'processor': platform.processor(),
                        'packages': {p: importlib.metadata.version(p) for p in
                                     ('numpy', 'scipy', 'Pillow', 'opencv-python', 'scikit-learn', 'matplotlib', 'pytest')}},
        'timing_policy': 'Serial image loop, CPU, perf_counter seconds, no explicit warmup; libraries may thread. I/O and preprocessing separate. Component times exclude hashing and saving. Pooled aggregation reuses HOG blocks; standalone pooled time = hog_s + pooled_incremental_s.',
    }
    write_json(output / 'manifest.json', manifest)
    try:
        write_json(output / 'dictionary.json', dictionary)
        shutil.copyfile(root / 'splits/split_manifest.json', output / 'frozen_split_manifest.json')
        shutil.copyfile(root / 'configs/preprocessing.json', output / 'preprocessing_configurations.json')
        statistics = []
        with (output / 'timings.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=['split', 'row', 'image_id', 'image_sha256', *TIMES])
            writer.writeheader()
            for split in SPLITS:
                rows = records[split]
                matrix = np.lib.format.open_memmap(output / f'{split}_handcrafted.npy', mode='w+',
                                                  dtype='float64', shape=(len(rows), width))
                measurements = []
                for index, row in enumerate(rows):
                    entry = {'split': split, 'row': index, 'image_id': row['image_id'],
                             'image_sha256': sha256(row['image_path'])}
                    started = time.perf_counter()
                    image = load_rgb(row['image_path'])
                    entry['io_s'] = time.perf_counter() - started
                    started = time.perf_counter()
                    image = preprocess_image(image, config)
                    entry['preprocessing_s'] = time.perf_counter() - started
                    parts = []
                    for name, extractor in [('colour', colour_features), ('lbp', lbp_features),
                                            ('glcm', glcm_features), ('hog', hog_blocks)]:
                        started = time.perf_counter()
                        value = extractor(image)
                        entry[name + '_s'] = time.perf_counter() - started
                        parts.append(value.ravel())
                    started = time.perf_counter()
                    parts.append(pool_hog_blocks(value))
                    entry['pooled_incremental_s'] = time.perf_counter() - started
                    for (name, (a, b)), part in zip(dictionary['component_column_ranges'].items(), parts):
                        if part.shape != (b-a,) or not np.isfinite(part).all():
                            raise ValueError(f'Invalid {name} features: {row["image_id"]}')
                    matrix[index] = np.concatenate(parts)
                    writer.writerow(entry)
                    measurements.append([entry[key] for key in TIMES])
                    if (index + 1) % 250 == 0 or index + 1 == len(rows):
                        stream.flush()
                        print(f'{split}: {index + 1}/{len(rows)}', flush=True)
                matrix.flush()
                del matrix
                for suffix in ('ids.json', 'labels.npy', 'indices.npy'):
                    shutil.copyfile(root / 'splits' / f'{split}_{suffix}', output / f'{split}_{suffix}')
                measures = np.asarray(measurements)
                for j, name in enumerate(TIMES):
                    values = measures[:, j]
                    statistics.append({'split': split, 'component': name, 'images': len(rows),
                                       'mean_seconds_per_image': float(values.mean()),
                                       'median_seconds_per_image': float(np.median(values)),
                                       'total_seconds': float(values.sum())})
                values = measures[:, TIMES.index('hog_s')] + measures[:, TIMES.index('pooled_incremental_s')]
                statistics.append({'split': split, 'component': 'pooled_standalone_s', 'images': len(rows),
                                   'mean_seconds_per_image': float(values.mean()),
                                   'median_seconds_per_image': float(np.median(values)),
                                   'total_seconds': float(values.sum())})
        if provenance(root) != inputs:
            raise ValueError('Source, configuration, audit, or split files changed during extraction')
        with (output / 'cost_summary.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(statistics[0]))
            writer.writeheader()
            writer.writerows(statistics)
        manifest['artifact_sha256'] = {p.name: sha256(p) for p in sorted(output.iterdir()) if p.name != 'manifest.json'}
        manifest['status'] = 'complete'
        manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(output / 'manifest.json', manifest)
        return manifest
    except Exception as exc:
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        write_json(output / 'manifest.json', manifest)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', default='.')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--config', default='baseline_128')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    result = extract_cache(args.project_root, args.output_dir, args.config, args.check_only)
    print(json.dumps({key: result[key] for key in ('status', 'shapes')}, indent=2))
