"""Stage 06: predeclared winner-only independent random search."""
import csv, gc, hashlib, json, random, traceback
from src.common.paths import repository_artifact, require_checkpoint
from pathlib import Path
from time import perf_counter
import torch
from .convnext import build_model
from ..common.data import PROJECT_ROOT as ROOT, make_loader
from ..common.engine import seed_everything, evaluate
from ..common.training import fit

OUT = ROOT / 'results/milestone2/stage06'
def save(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    temp.replace(path)
def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    decision = json.loads((ROOT/'results/milestone2/stage05/frozen_val_decision.json').read_bytes())
    assert decision['winner'] == 'convnext_tiny'
    assert digest(ROOT/'splits/split_manifest.json') == decision['manifest_sha256']
    candidate = decision['candidates']['convnext_tiny']
    assert digest(ROOT/candidate['checkpoint']) == candidate['checkpoint_sha256']
    torch.set_num_threads(2)
    torch.hub.set_dir(str(ROOT/'checkpoints/milestone2/pretrained'))
    planpath = OUT/'search_plan.json'
    if not planpath.exists():
        rng = random.Random(48006)
        configs = [dict(trial=i+1, seed=480060+i, learning_rate=10**rng.uniform(-5,-3.3),
            weight_decay=10**rng.uniform(-5,-1), batch_size=rng.choice([4,8,16]),
            label_smoothing=rng.choice([0.,.05,.1,.15]), frozen_stages=rng.choice([0,1,2,3]),
            epochs=20, patience=5) for i in range(8)]
        save(planpath, dict(architecture='convnext_tiny', distributions=dict(learning_rate='log-uniform[1e-5,10^-3.3]',
            weight_decay='log-uniform[1e-5,1e-1]',batch_size=[4,8,16],label_smoothing=[0,.05,.1,.15],frozen_stages=[0,1,2,3]),
            frozen_stage_definition='Freeze first 2*d feature modules (stem/stage, then downsample/stage pairs).',
            selection='highest VAL macro-F1, then accuracy, then earliest trial; first maximum epoch',
            initialization='fresh ImageNet pretrained model for every independent trial',
            manifest_sha256=decision['manifest_sha256'],estimated_hours_typical=13,estimated_hours_cap=36, configs=configs))
    plan=json.loads(planpath.read_bytes())
    # Training-only smoothing; evaluation remains ordinary cross entropy.
    from ..common import engine
    original=engine.nn.CrossEntropyLoss
    for config in plan['configs']:
        if config['trial'] > 5: continue
        directory=OUT/f"trial_{config['trial']:02d}"
        directory.mkdir(exist_ok=True)
        if (directory/'result.json').exists(): continue
        save(directory/'config.json',config)
        ck=ROOT/'checkpoints/milestone2/stage06'/directory.name
        start=perf_counter()
        try:
            seed_everything(config['seed'])
            model=build_model()
            for module in list(model.features)[:2*config['frozen_stages']]:
                module.requires_grad_(False)
            optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=config['learning_rate'],weight_decay=config['weight_decay'])
            train=make_loader('train',batch_size=config['batch_size'],seed=config['seed'])
            val=make_loader('val',batch_size=config['batch_size'],seed=config['seed'])
            def criterion(*a, **kw):
                # _epoch constructs its criterion after model.train(training).
                return original(*a,label_smoothing=config['label_smoothing'] if model.training else 0.,**kw)
            engine.nn.CrossEntropyLoss=criterion
            result=fit(model,optimizer,train,val,ck,epochs=20,patience=5,device='cpu',resume=(ck/'last.pt').exists())
            engine.nn.CrossEntropyLoss=original
            history=result['history']
            best=max(history,key=lambda r:r['val_macro_f1'])
            save(directory/'result.json',dict(status='complete',config=config,best_epoch=best['epoch'],
                val_macro_f1=best['val_macro_f1'],val_accuracy=best['val_accuracy'],epochs=len(history),
                duration_seconds=sum(r['train_seconds']+r['val_seconds'] for r in history),
                checkpoint=str(result['best_checkpoint'].relative_to(ROOT)),checkpoint_sha256=digest(result['best_checkpoint'])))
            print(directory.name, best,flush=True)
        except Exception as error:
            engine.nn.CrossEntropyLoss=original
            save(directory/'failure.json',dict(error=str(error),traceback=traceback.format_exc(),oom='memory' in str(error).lower(),duration_seconds=perf_counter()-start,resumable=(ck/'last.pt').exists()))
            raise
        finally:
            engine.nn.CrossEntropyLoss=original
            gc.collect()
    results=[json.loads(p.read_bytes()) for p in sorted(OUT.glob('trial_*/result.json'))]
    winner=min(results,key=lambda r:(-r['val_macro_f1'],-r['val_accuracy'],r['config']['trial']))
    if not (OUT/'selected.json').exists(): save(OUT/'selected.json',winner)
    assert json.loads((OUT/'selected.json').read_bytes())==winner
    if not (OUT/'test_metrics.json').exists():
        if (OUT/'test_started.json').exists(): raise RuntimeError('TEST previously started; inspect before any repeat')
        model=build_model(pretrained=False)
        model.load_state_dict(torch.load(require_checkpoint(repository_artifact(ROOT, winner['checkpoint'])),weights_only=True)['model'])
        test=make_loader('test',batch_size=winner['config']['batch_size'],seed=winner['config']['seed'])
        save(OUT/'test_started.json',dict(checkpoint=winner['checkpoint'],sha256=winner['checkpoint_sha256']))
        from dataclasses import asdict
        save(OUT/'test_metrics.json',asdict(evaluate(model,test,'cpu')))
    test=json.loads((OUT/'test_metrics.json').read_bytes())
    rows=[dict(**r['config'],val_macro_f1=r['val_macro_f1'],val_accuracy=r['val_accuracy'],best_epoch=r['best_epoch'],epochs_completed=r['epochs'],duration_seconds=r['duration_seconds'],checkpoint=r['checkpoint'],selected=r==winner,test_accuracy=test['accuracy'] if r==winner else '',test_macro_f1=test['macro_f1'] if r==winner else '') for r in results]
    with (OUT/'table_2_4.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,5,figsize=(18,4))
    for ax,key in zip(axes,['learning_rate','weight_decay','batch_size','label_smoothing','frozen_stages']):
        ax.scatter([r['config'][key] for r in results],[r['val_macro_f1'] for r in results])
        ax.set(xlabel=key,ylabel='Best VAL macro-F1')
        if key in ['learning_rate','weight_decay']: ax.set_xscale('log')
    fig.tight_layout();fig.savefig(OUT/'hyperparameters.png',dpi=180);plt.close(fig)
    save(OUT/'status.json',dict(status='complete',trials=len(results),selected=winner['config']['trial'],test_evaluations=1))
if __name__=='__main__': main()

