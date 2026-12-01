"""Reopen a completed cache and verify provenance, identities, values and samples."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from src.method1_handcrafted.cache_handcrafted import SPLITS, TIMES, provenance, sha256, write_json
from src.common.data_io import load_split, load_rgb
from src.method1_handcrafted.handcrafted_dictionary import handcrafted_feature_dictionary
from src.method1_handcrafted.handcrafted_features import handcrafted_features
from src.preprocessing.pipeline import preprocess_image


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_cache(project_root, cache_dir, report_path=None):
    root, cache = Path(project_root).resolve(), Path(cache_dir).resolve()
    manifest = json.loads((cache / 'manifest.json').read_text(encoding='utf-8'))
    require(manifest['status'] == 'complete', 'Cache is incomplete')
    require(provenance(root) == manifest['input_files_sha256'], 'Input source/configuration/split provenance changed')
    expected_artifacts = {'dictionary.json', 'timings.csv', 'cost_summary.csv',
                          'frozen_split_manifest.json', 'preprocessing_configurations.json'}
    for split in SPLITS:
        expected_artifacts.update(f'{split}_{suffix}' for suffix in
                                  ('handcrafted.npy', 'ids.json', 'labels.npy', 'indices.npy'))
    require(set(manifest['artifact_sha256']) == expected_artifacts, 'Artifact inventory differs')
    for name, digest in manifest['artifact_sha256'].items():
        require(sha256(cache / name) == digest, f'Artifact changed: {name}')
    config = manifest['configuration']
    dictionary = json.loads((cache / 'dictionary.json').read_text(encoding='utf-8'))
    expected = json.loads(json.dumps(handcrafted_feature_dictionary(config)))
    require(dictionary == expected, 'Dictionary differs from current extractor definitions')
    require(manifest['component_column_ranges'] == dictionary['component_column_ranges'], 'Column ranges differ')
    require(sha256(cache / 'frozen_split_manifest.json') == sha256(root / 'splits/split_manifest.json'), 'Frozen manifest differs')
    require(sha256(cache / 'preprocessing_configurations.json') == sha256(root / 'configs/preprocessing.json'), 'Saved configuration differs')
    report = {'status': 'passed', 'scope': 'Full integrity/identity/input-image checks; first/middle/last feature rows recomputed per split',
              'cache_manifest_sha256': sha256(cache / 'manifest.json'), 'splits': {}}
    seen = set()
    with (cache / 'timings.csv').open(newline='', encoding='utf-8') as stream:
        timings = csv.DictReader(stream)
        for split in SPLITS:
            records = load_split(root, split)
            ids = json.loads((cache / f'{split}_ids.json').read_text(encoding='utf-8'))
            require(ids == [r['image_id'] for r in records], f'{split}: row IDs differ')
            require(len(ids) == len(set(ids)) and not seen.intersection(ids), 'Duplicate or overlapping IDs')
            seen.update(ids)
            for suffix, field in [('labels', 'label'), ('indices', 'official_index')]:
                path = cache / f'{split}_{suffix}.npy'
                values = np.load(path, allow_pickle=False)
                require(values.dtype == np.int64 and values.shape == (len(records),), f'{split}: invalid {suffix}')
                np.testing.assert_array_equal(values, [r[field] for r in records])
            for suffix in ('ids.json', 'labels.npy', 'indices.npy'):
                require(sha256(cache / f'{split}_{suffix}') == sha256(root / 'splits' / f'{split}_{suffix}'), 'Identity artifact byte hash differs')
            values = np.load(cache / f'{split}_handcrafted.npy', mmap_mode='r', allow_pickle=False)
            shape = [len(records), dictionary['feature_count']]
            require(list(values.shape) == shape == manifest['shapes'][split], f'{split}: shape differs')
            require(values.dtype == np.float64, f'{split}: dtype differs')
            for start in range(0, len(records), 128):
                require(np.isfinite(values[start:start+128]).all(), f'{split}: nonfinite values')
            for i, record in enumerate(records):
                timing = next(timings, None)
                require(timing is not None, 'Timing row missing')
                require((timing['split'], int(timing['row']), timing['image_id']) ==
                        (split, i, record['image_id']), 'Timing row order differs')
                require(sha256(record['image_path']) == timing['image_sha256'], 'Input image changed')
                require(all(np.isfinite(float(timing[key])) and float(timing[key]) >= 0 for key in TIMES), 'Invalid extraction time')
            selected = sorted({0, len(records)//2, len(records)-1})
            for index in selected:
                image = preprocess_image(load_rgb(records[index]['image_path']), config)
                direct = handcrafted_features(image)
                np.testing.assert_allclose(values[index], direct, rtol=1e-12, atol=1e-12)
            report['splits'][split] = {'shape': shape, 'dtype': str(values.dtype), 'all_finite': True,
                                      'frozen_identities_match': True, 'all_image_hashes_match': True,
                                      'recomputed_rows': selected, 'rtol': 1e-12, 'atol': 1e-12}
            del values
        require(next(timings, None) is None, 'Unexpected extra timing rows')
    if report_path is not None:
        report_path = Path(report_path).resolve()
        require(not report_path.is_relative_to(cache), 'Keep validation reports outside the hashed cache directory')
        report_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(report_path, report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', default='.')
    parser.add_argument('--cache-dir', required=True)
    parser.add_argument('--report')
    args = parser.parse_args()
    print(json.dumps(validate_cache(args.project_root, args.cache_dir, args.report), indent=2))
