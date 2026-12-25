import json
from pathlib import Path
import shutil
import numpy as np
from PIL import Image
import pytest
from src.method1_handcrafted.cache_handcrafted import extract_cache, sha256, write_json
from src.method1_handcrafted.validate_handcrafted_cache import validate_cache


@pytest.fixture
def tiny_project(tmp_path, monkeypatch):
    monkeypatch.delenv("OXFORD_PET_DATA_ROOT", raising=False)
    root = tmp_path / 'project'
    for folder in ('src','configs','splits','results','data/images','data/annotations'):
        (root / folder).mkdir(parents=True)
    # Match the imported code bytes in the fixture provenance chain.
    source_root = Path(__file__).resolve().parents[1] / 'src'
    for source in source_root.rglob('*.py'):
        relative = source.relative_to(source_root)
        target = root / 'src' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    config = dict(name='baseline_64', size=64, filter='none', contrast='none', normalize=False)
    write_json(root / 'configs/preprocessing.json', [config])
    write_json(root / 'results/data_audit.json', {'fixture': True})
    annotations = root / 'data/annotations'
    ids = ['Abyssinian_1','Abyssinian_2','Abyssinian_3']
    lines = [f'{name} 1 1 1\n' for name in ids]
    (annotations / 'trainval.txt').write_text(''.join(lines[:2]), encoding='utf-8')
    (annotations / 'test.txt').write_text(lines[2], encoding='utf-8')
    (annotations / 'list.txt').write_text(''.join(lines), encoding='utf-8')
    manifest = {'dataset_root': 'historical-only', 'audit_sha256': sha256(root / 'results/data_audit.json'),
                'annotation_sha256': {p.name: sha256(p) for p in annotations.iterdir()}, 'artifact_sha256': {}, 'splits': {}}
    for i, split in enumerate(('train','val','test')):
        image = np.random.default_rng(i).integers(0,256,(29,35,3),dtype=np.uint8)
        Image.fromarray(image).save(root / 'data/images' / f'{ids[i]}.jpg')
        write_json(root / 'splits' / f'{split}_ids.json', [ids[i]])
        for suffix, value in [('labels',0), ('indices', 1 if split == 'val' else 0)]:
            np.save(root / 'splits' / f'{split}_{suffix}.npy', np.array([value], dtype=np.int64), allow_pickle=False)
        manifest['splits'][split] = {'count':1}
        for suffix in ('ids.json','labels.npy','indices.npy'):
            path = root / 'splits' / f'{split}_{suffix}'
            manifest['artifact_sha256'][path.name] = sha256(path)
    write_json(root / 'splits/split_manifest.json', manifest)
    return root, tmp_path / 'cache'


def test_roundtrip_preflight_and_overwrite_refusal(tiny_project):
    root, output = tiny_project
    before = {p.name:sha256(p) for p in (root/'splits').iterdir()}
    assert extract_cache(root, output, 'baseline_64', check_only=True)['status'] == 'preflight_passed'
    assert not output.exists()
    manifest = extract_cache(root, output, 'baseline_64')
    assert manifest['status'] == 'complete'
    report = validate_cache(root, output, root / 'results/validation.json')
    assert report['splits']['train']['shape'] == [1,2640]
    assert {p.name:sha256(p) for p in (root/'splits').iterdir()} == before
    with pytest.raises(FileExistsError):
        extract_cache(root, output, 'baseline_64')


@pytest.mark.parametrize('changed', ['matrix','image','source','incomplete'])
def test_corruption_is_detected(tiny_project, changed):
    root, output = tiny_project
    extract_cache(root, output, 'baseline_64')
    if changed == 'matrix':
        values = np.load(output/'train_handcrafted.npy')
        values[0,0] += 1
        np.save(output/'train_handcrafted.npy', values)
    elif changed == 'image':
        with (root/'data/images/Abyssinian_1.jpg').open('ab') as stream:
            stream.write(b'changed')
    elif changed == 'source':
        with (root/'src/method1_handcrafted/hog_features.py').open('a') as stream:
            stream.write('\n# changed\n')
    else:
        manifest = json.loads((output/'manifest.json').read_text())
        manifest['status'] = 'incomplete'
        write_json(output/'manifest.json', manifest)
    with pytest.raises(ValueError):
        validate_cache(root, output)


def test_missing_image_rejected_before_output(tiny_project):
    root, output = tiny_project
    (root/'data/images/Abyssinian_3.jpg').unlink()
    with pytest.raises(FileNotFoundError):
        extract_cache(root, output, 'baseline_64')
    assert not output.exists()


def test_failure_keeps_manifest_incomplete(tiny_project, monkeypatch):
    from src.method1_handcrafted import cache_handcrafted

    root, output = tiny_project

    def fail(image):
        raise RuntimeError("Deliberate fixture failure")

    monkeypatch.setattr(
        cache_handcrafted,
        "colour_features",
        fail,
    )

    with pytest.raises(RuntimeError):
        extract_cache(root, output, "baseline_64")

    manifest = json.loads(
        (output / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    assert manifest["status"] == "incomplete"
