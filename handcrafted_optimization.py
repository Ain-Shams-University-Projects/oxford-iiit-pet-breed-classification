"""Extra Milestone 1 experiments. Run from the project root; TRAIN/VAL only."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from src.common.data_io import load_rgb, load_split
from src.common.metrics import macro_f1_score
from src.common.nearest_neighbors import (fit_standardizer, apply_standardizer,
    predict_1nn_euclidean, predict_knn)
from src.method1_handcrafted.handcrafted_features import (
    handcrafted_features, handcrafted_feature_slices)
from src.preprocessing.pipeline import preprocess_image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'handcrafted_optimization'
CACHE = ROOT / 'features' / 'handcrafted_optimization'
BASE = ROOT / 'features' / 'handcrafted_final_64'
FAMILIES = ('colour', 'lbp', 'glcm', 'hog', 'pooled_hog')
WEIGHTS = {'original': None, 'equal_families': (1,1,1,1,1),
           'colour_texture': (2,2,2,1,1), 'colour_focus': (3,1,1,1,1),
           'texture_focus': (1,2,2,1,1), 'gradient_focus': (1,1,1,2,2),
           'pooled_focus': (1,1,1,0.5,2)}


def config(size, filt='none', contrast='none', normalize=False):
    return dict(name=f'r{size}_{filt}_{contrast}_n{int(normalize)}', size=size,
                filter=filt, contrast=contrast, normalize=normalize)


def configurations(scope):
    configs = [config(s) for s in (64,96,128)]
    for s in ((64,) if scope == 'quick' else (64,96,128)):
        configs += [config(s,filt=f) for f in ('mean','gaussian','median')]
        configs += [config(s,contrast=c) for c in ('stretch','equalize')]
        configs += [config(s,normalize=True)]
    return configs


def read_json(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def validate_pair(directory, cfg, records):
    mats=[]; labs=[]
    d=handcrafted_feature_slices(cfg['size'])['pooled_hog'][1]
    for split in ('train','val'):
        x=np.load(directory/f'{split}_handcrafted.npy',allow_pickle=False)
        y=np.load(directory/f'{split}_labels.npy',allow_pickle=False)
        ids=read_json(directory/f'{split}_ids.json')
        r=records[split]
        if ids != [a['image_id'] for a in r] or not np.array_equal(y,[a['label'] for a in r]):
            raise ValueError(f'Frozen split alignment mismatch: {directory} / {split}')
        if x.shape != (len(r),d) or not np.isfinite(x).all():
            raise ValueError(f'Invalid feature matrix: {directory} / {split}')
        mats.append(x); labs.append(y)
    return (*mats,*labs)


def get_pair(cfg, records):
    if cfg == config(64):
        manifest=read_json(BASE/'manifest.json')
        old=manifest['configuration']
        if manifest['status']!='complete' or any(old[k]!=cfg[k] for k in ('size','filter','contrast','normalize')):
            raise ValueError('Existing baseline cache is not the expected baseline_64')
        return validate_pair(BASE,cfg,records),None,'existing baseline cache'
    directory=CACHE/cfg['name']; meta=directory/'complete.json'
    if meta.exists():
        saved=read_json(meta)
        if saved['configuration'] != cfg: raise ValueError('Cache configuration mismatch')
        return validate_pair(directory,cfg,records),saved['extraction_seconds'],'optimization cache'
    directory.mkdir(parents=True,exist_ok=True)
    start=perf_counter()
    d=handcrafted_feature_slices(cfg['size'])['pooled_hog'][1]
    for split, r in records.items():
        x=np.empty((len(r),d),dtype=np.float64)
        for i,item in enumerate(r):
            x[i]=handcrafted_features(preprocess_image(load_rgb(item['image_path']),cfg))
            if (i+1)%200==0 or i+1==len(r):
                print(f"  {cfg['name']} {split}: {i+1}/{len(r)}",flush=True)
        np.save(directory/f'{split}_handcrafted.npy',x,allow_pickle=False)
        np.save(directory/f'{split}_labels.npy',np.array([a['label'] for a in r],dtype=np.int64),allow_pickle=False)
        (directory/f'{split}_ids.json').write_text(json.dumps([a['image_id'] for a in r]),encoding='utf-8')
        del x
    elapsed=perf_counter()-start
    meta.write_text(json.dumps({'configuration':cfg,'extraction_seconds':elapsed},indent=2),encoding='utf-8')
    return validate_pair(directory,cfg,records),elapsed,'new extraction'


def standardize(pair):
    x,v,y,z=pair
    mu,sd=fit_standardizer(x)
    return apply_standardizer(x,mu,sd),apply_standardizer(v,mu,sd),y,z


def weighted(x,v,size,name):
    if name=='original': return x,v
    w=np.ones(x.shape[1]); slices=handcrafted_feature_slices(size)
    for family,a in zip(FAMILIES,WEIGHTS[name]):
        lo,hi=slices[family]; w[lo:hi]=a/np.sqrt(hi-lo)
    return x*w,v*w


def score(cfg, pair, weight, k, distance):
    x,v,y,z=pair; x,v=weighted(x,v,cfg['size'],weight)
    t=perf_counter()
    pred=(predict_1nn_euclidean(x,y,v) if k==1 else predict_knn(x,y,v,k,distance))
    return {**cfg,'weighting':weight,'k':k,'distance':distance,'feature_count':x.shape[1],
            'val_accuracy':float(np.mean(pred==z)),'val_macro_f1':macro_f1_score(z,pred),
            'prediction_seconds':perf_counter()-t}


def write_rows(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope',choices=['quick','full'],default='quick')
    parser.add_argument('--phase',choices=['weights','preprocess','all'],default='all')
    parser.add_argument('--top',type=int,default=2,help='Number of top preprocessing configs for weighted grid, plus baseline')
    args=parser.parse_args()
    if args.top<1: parser.error('--top must be positive')
    OUT.mkdir(parents=True,exist_ok=True)
    records={s:load_split(ROOT,s) for s in ('train','val')}
    cfgs=[config(64)] if args.phase=='weights' else configurations(args.scope)
    ablation=[]; grid=[]
    for cfg in cfgs:
        print('\nPreprocessing:',cfg,flush=True)
        raw,elapsed,source=get_pair(cfg,records)
        pair=standardize(raw); del raw
        r=score(cfg,pair,'original',1,'euclidean')
        r.update(extraction_seconds=elapsed,cache_source=source)
        ablation.append(r); write_rows(OUT/f'{args.scope}_{args.phase}_preprocessing.csv',ablation)
        print(f"  1-NN VAL: {r['val_accuracy']:.4%}",flush=True)
        del pair
    if args.phase!='preprocess':
        ranked=sorted(ablation,key=lambda r:(-r['val_accuracy'],-r['val_macro_f1'],r['name']))
        wanted={r['name'] for r in ranked[:args.top]}|{config(64)['name']}
        for cfg in cfgs:
            if cfg['name'] not in wanted:continue
            raw,_,_=get_pair(cfg,records); pair=standardize(raw); del raw
            for weight in WEIGHTS:
                for k,distance in [(1,'euclidean')]+[(k,d) for d in ('euclidean','cosine') for k in (3,5,9,15)]:
                    r=score(cfg,pair,weight,k,distance); grid.append(r)
                    print(f"  {cfg['name']} {weight} K={k} {distance}: {r['val_accuracy']:.4%}",flush=True)
                write_rows(OUT/f'{args.scope}_{args.phase}_grid.csv',grid)
            del pair
        ranked=sorted(grid,key=lambda r:(-r['val_accuracy'],-r['val_macro_f1'],r['name'],r['weighting'],r['k'],r['distance']))
        write_rows(OUT/f'{args.scope}_{args.phase}_ranked.csv',ranked)
        best=ranked[0]
        baseline=max((r for r in grid if r['name']==config(64)['name'] and r['weighting']=='original' and r['k']!=1),key=lambda r:r['val_accuracy'])
        summary={'selection_split':'VAL only','test_evaluated':False,'baseline_knn':baseline,'best':best,'gain_percentage_points':100*(best['val_accuracy']-baseline['val_accuracy'])}
        (OUT/f'{args.scope}_{args.phase}_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        print(json.dumps(summary,indent=2))
    print('Results:',OUT)


if __name__=='__main__': main()
