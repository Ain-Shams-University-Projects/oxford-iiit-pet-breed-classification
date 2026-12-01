"""Merge tested component dictionaries without discarding their definitions."""
from src.method1_handcrafted.colour_dictionary import colour_feature_dictionary
from src.method1_handcrafted.glcm_dictionary import glcm_feature_dictionary
from src.method1_handcrafted.lbp_dictionary import lbp_feature_dictionary
from src.method1_handcrafted.hog_dictionary import hog_feature_dictionary
from src.method1_handcrafted.handcrafted_features import handcrafted_feature_names, handcrafted_feature_slices
from src.preprocessing.pipeline import validate_config


def handcrafted_feature_dictionary(config):
    config = validate_config(config)
    components = [colour_feature_dictionary(config), lbp_feature_dictionary(config),
                  glcm_feature_dictionary(config), hog_feature_dictionary(config),
                  hog_feature_dictionary(config, pooled=True)]
    columns, metadata, ranges = [], {}, {}
    for component in components:
        subgroup = component['feature_set']
        start = len(columns)
        for column in component['columns']:
            columns.append({**column, 'component_index': column['index'], 'index': len(columns)})
        ranges[subgroup] = [start, len(columns)]
        metadata[subgroup] = {key: value for key, value in component.items() if key != 'columns'}
    names = handcrafted_feature_names(config['size'])
    if (ranges != handcrafted_feature_slices(config['size'])
            or [c['name'] for c in columns] != names
            or len(set(names)) != len(columns)
            or [c['index'] for c in columns] != list(range(len(columns)))):
        raise ValueError('Combined dictionary does not match extractor order')
    return {
        'schema_version': 1, 'feature_set': 'all_handcrafted', 'feature_count': len(columns),
        'status': 'Provisional configuration; no VAL accuracy selection',
        'feature_order': list(ranges), 'component_column_ranges': ranges,
        'range_convention': 'Zero-based half-open [start, stop)',
        'vector_normalization': 'None beyond the existing component algorithms',
        'components': metadata, 'columns': columns,
    }
