"""Stage 2: cached preprocessing x family weights, TRAIN fit / VAL selection only.
Place next to handcrafted_optimization.py in the project root.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import handcrafted_optimization as base

OUT = base.ROOT / 'results' / 'handcrafted_optimization_stage2'
SETTINGS = [(1, 'euclidean')] + [(k,d) for d in ('euclidean','cosine') for k in (3,5,9,15)]

def rank(rows):
    return sorted(rows, key=lambda r: (-r['val_accuracy'], -r['val_macro_f1'], r['name'], r['weighting'], r['k'], r['distance']))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scope', choices=['quick','full'], default='full')
    p.add_argument('--trials', type=int, default=24, help='Extra candidate weight vectors per shortlisted preprocessing configuration')
    p.add_argument('--top', type=int, default=3)
    p.add_argument('--seed', type=int, default=480)
    a=p.parse_args()
    if a.trials<0 or a.top<1: p.error('Invalid trials/top')
    OUT.mkdir(parents=True,exist_ok=True)
    records={s:base.load_split(base.ROOT,s) for s in ('train','val')}
    cfgs=base.configurations(a.scope)
    original=dict(base.WEIGHTS)
    rows=[]
    def run(cfg,pair,name,weights,phase,settings=SETTINGS):
        base.WEIGHTS[name]=weights
        local=[]
        for k,d in settings:
            r=base.score(cfg,pair,name,k,d)
            r.update(phase=phase,weights_json=json.dumps(weights))
            rows.append(r); local.append(r)
        best=rank(local)[0]
        print(f"{cfg['name']} | {name}: {best['val_accuracy']:.4%} | K={best['k']} {best['distance']}",flush=True)
    def checkpoint():
        base.write_rows(OUT/'grid.csv',rows)
        base.write_rows(OUT/'ranked.csv',rank(rows))
    try:
        for cfg in cfgs:
            print('\nScreening:',cfg['name'],flush=True)
            raw,_,_=base.get_pair(cfg,records)
            pair=base.standardize(raw); del raw
            for name,w in original.items(): run(cfg,pair,name,w,'screen')
            checkpoint(); del pair
        screen=rank(rows)
        chosen=list(dict.fromkeys(r['name'] for r in screen))[:a.top]
        rng=np.random.default_rng(a.seed)
        # Common scale is irrelevant to both distance metrics; fix HOG weight at 1.
        candidates=[(2,2,2,1,1),(3,2,2,1,1),(2,3,2,1,1),(2,2,3,1,1),
                    (3,3,3,1,1),(2,2,2,1,.5),(2,2,2,1,2),(2,2,2,1,0),
                    (2,2,2,0,1),(1,1,1,0,0),(3,3,1,1,1),(3,1,3,1,1)]
        while len(candidates)<a.trials:
            w=tuple(float(x) for x in np.exp(rng.uniform(np.log(.25),np.log(4),4)))
            candidates.append((round(w[0],3),round(w[1],3),round(w[2],3),1,round(w[3],3)))
        for cfg in cfgs:
            if cfg['name'] not in chosen: continue
            print('\nRefining:',cfg['name'],flush=True)
            raw,_,_=base.get_pair(cfg,records); pair=base.standardize(raw); del raw
            for i,w in enumerate(candidates[:a.trials]):
                run(cfg,pair,f'fine_{i:03d}',w,'refine')
                checkpoint()
            del pair
        ranked=rank(rows)
        baseline=rank([r for r in rows if r['name']==base.config(64)['name'] and r['weighting']=='original' and r['k']!=1])[0]
        prior=rank([r for r in rows if r['name']==base.config(64)['name'] and r['weighting']=='colour_texture' and r['k']!=1])[0]
        best=ranked[0]
        summary=dict(selection_split='VAL only',test_evaluated=False,scope=a.scope,seed=a.seed,configurations=len(cfgs),refined_configs=chosen,classification_trials=len(rows),baseline=baseline,previous_best=prior,best=best,gain_vs_original_pp=100*(best['val_accuracy']-baseline['val_accuracy']),gain_vs_previous_pp=100*(best['val_accuracy']-prior['val_accuracy']))
        (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        print(json.dumps(summary,indent=2)); print('Results:',OUT)
    finally:
        base.WEIGHTS.clear(); base.WEIGHTS.update(original)

if __name__=='__main__': main()
