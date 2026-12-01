import json
import numpy as np
import pytest
from src.method1_handcrafted.handcrafted_dictionary import handcrafted_feature_dictionary
from src.method1_handcrafted.handcrafted_features import handcrafted_features, handcrafted_feature_names, handcrafted_feature_slices
from src.method1_handcrafted.colour_dictionary import colour_feature_dictionary
from src.method1_handcrafted.lbp_dictionary import lbp_feature_dictionary
from src.method1_handcrafted.glcm_dictionary import glcm_feature_dictionary
from src.method1_handcrafted.hog_dictionary import hog_feature_dictionary


@pytest.mark.parametrize('size, dimension', [(64,2640), (96,5232), (128,8976)])
def test_combined_dictionary_preserves_every_component(size, dimension):
    config = dict(name=f'baseline_{size}', size=size, filter='none', contrast='none', normalize=False)
    d = handcrafted_feature_dictionary(config)
    assert d['feature_count'] == dimension
    assert d['component_column_ranges'] == handcrafted_feature_slices(size)
    assert [c['name'] for c in d['columns']] == handcrafted_feature_names(size)
    assert [c['index'] for c in d['columns']] == list(range(dimension))
    assert len({c['name'] for c in d['columns']}) == dimension
    components = [colour_feature_dictionary(config), lbp_feature_dictionary(config),
                  glcm_feature_dictionary(config), hog_feature_dictionary(config),
                  hog_feature_dictionary(config, pooled=True)]
    for component in components:
        a, b = d['component_column_ranges'][component['feature_set']]
        actual = d['columns'][a:b]
        for saved, original in zip(actual, component['columns']):
            assert saved['component_index'] == original['index']
            assert {k:v for k,v in saved.items() if k not in ('index','component_index')} == {k:v for k,v in original.items() if k != 'index'}
    image = np.random.default_rng(480).uniform(0,255,(size,size,3))
    assert handcrafted_features(image).size == len(d['columns'])
    assert json.loads(json.dumps(d)) == d
