"""Stage 09: own training loops, official COCO AP, VAL-only selection."""
import contextlib, csv, io, json, os, time, random, importlib.metadata
from src.common.paths import require_checkpoint
from pathlib import Path
os.environ['TORCH_HOME']=str(Path('milestone2/torch_cache').resolve())
import numpy as np
import torch
from torch.utils.data import DataLoader
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as mu
from src.milestone2.detection.pipeline import Pets, build_model, detection_collate
OUT=Path('milestone2/stage09'); OUT.mkdir(parents=True,exist_ok=True)
CFG=dict(seed=480,learning_rates=[0.001,0.005],epochs=3,batch_size=2,min_size=256,max_size=384,optimizer='SGD',momentum=.9,weight_decay=.0005,selection='max VAL mask AP50:95, then box AP50:95, then earlier epoch, then earlier trial',mask_threshold=.5,score_threshold=.05,evaluator='pycocotools',evaluator_version=importlib.metadata.version('pycocotools'),torch=torch.__version__,device='cpu')
def save(p,x):
    p=Path(p); tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(x,indent=2),encoding='utf-8'); tmp.replace(p)
def rle(m):
    x=mu.encode(np.asfortranarray(m.astype(np.uint8))); x['counts']=x['counts'].decode(); return x

def evaluate(model,split,tag):
    ds=Pets(split); images=[]; anns=[]; boxes=[]; masks=[]; elapsed=0.; start=time.perf_counter()
    for i in range(len(ds)):
        x,t=ds[i]; iid=int(t['image_id'].item()); h,w=x.shape[-2:]; images.append(dict(id=iid,height=h,width=w))
        for j,b in enumerate(t['boxes'].tolist()):
            b=[b[0],b[1],b[2]-b[0],b[3]-b[1]]; m=rle(t['masks'][j].numpy())
            anns.append(dict(id=len(anns)+1,image_id=iid,category_id=1,bbox=b,segmentation=m,area=float(mu.area(m)),iscrowd=0))
        st=time.perf_counter()
        with torch.inference_mode(): p=model([x])[0]
        elapsed+=time.perf_counter()-st
        for j,s in enumerate(p['scores'].tolist()):
            b=p['boxes'][j].tolist(); base=dict(image_id=iid,category_id=1,score=s)
            boxes.append(dict(**base,bbox=[b[0],b[1],b[2]-b[0],b[3]-b[1]]))
            masks.append(dict(**base,segmentation=rle(p['masks'][j,0].numpy()>=.5)))
        if i<6:
            from torchvision.utils import draw_bounding_boxes,draw_segmentation_masks
            from torchvision.transforms.functional import to_pil_image
            keep=p['scores']>=.5; canvas=(x*255).byte()
            if keep.any():
                canvas=draw_segmentation_masks(canvas,p['masks'][keep,0]>=.5,alpha=.4)
                canvas=draw_bounding_boxes(canvas,p['boxes'][keep],colors='red',width=2)
            to_pil_image(canvas).save(OUT/f'{tag}_overlay_{i}.png')
        if (i+1)%100==0: print(f'{tag}: {i+1}/{len(ds)}',flush=True)
    save(OUT/f'{tag}_boxes.json',boxes); save(OUT/f'{tag}_masks.json',masks)
    gt=COCO(); gt.dataset=dict(images=images,annotations=anns,categories=[dict(id=1,name='pet')],info={}); gt.createIndex()
    metrics={}
    for kind,pred in [('bbox',boxes),('segm',masks)]:
        if pred: dt=gt.loadRes(pred)
        else:
            dt=COCO(); dt.dataset=dict(images=images,annotations=[],categories=gt.dataset['categories']); dt.createIndex()
        ev=COCOeval(gt,dt,kind); ev.evaluate(); ev.accumulate(); ev.summarize()
        metrics[kind+'_AP50:95']=float(ev.stats[0]); metrics[kind+'_AP50']=float(ev.stats[1])
    metrics.update(inference_seconds=elapsed,inference_ms_per_image=elapsed/len(ds)*1000,total_seconds=time.perf_counter()-start,images=len(ds))
    save(OUT/f'{tag}_metrics.json',metrics); return metrics

def main():
    torch.set_num_threads(4); save(OUT/'config.json',CFG)
    checks=json.loads(Path('milestone2/stage08/checks.json').read_text()); assert not checks['failures'] and checks['forward_backward_passed'] and checks['empty_forward_backward_passed'] and checks['inference_passed']
    rows=json.loads((OUT/'trials.json').read_text()) if (OUT/'trials.json').exists() else []
    best=None; overall=time.perf_counter()
    for r in rows:
        key=(r['segm_AP50:95'],r['bbox_AP50:95'],-r['epoch'],-r['trial'])
        if best is None or key>best[0]: best=(key,str(OUT/f"trial{r['trial']}_epoch{r['epoch']}.pt"),r)
    for trial,lr in enumerate(CFG['learning_rates']):
        done=[r for r in rows if r['trial']==trial]
        if len(done)==CFG['epochs']:
            print(f'Skipping completed trial {trial}',flush=True); continue
        random.seed(480); np.random.seed(480); torch.manual_seed(480)
        model=build_model(min_size=256,max_size=384)
        opt=torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=lr,momentum=.9,weight_decay=.0005)
        if done:
            last=max(done,key=lambda r:r['epoch'])
            state=torch.load(require_checkpoint(OUT/f"trial{trial}_epoch{last['epoch']}.pt"),weights_only=False)
            model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
        for epoch in range(1,CFG['epochs']+1):
            if any(r['epoch']==epoch for r in done): continue
            random.seed(480+epoch); np.random.seed(480+epoch); torch.manual_seed(480+epoch)
            order=torch.randperm(len(Pets('train')),generator=torch.Generator().manual_seed(480+epoch)).tolist()
            recovery=OUT/f'recovery_trial{trial}_epoch{epoch}.pt'
            model.train(); st=time.perf_counter(); totals={}; count=0; start_step=0; previous_seconds=0
            if recovery.exists():
                state=torch.load(require_checkpoint(recovery),weights_only=False)
                model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
                start_step=state['next_step']; totals=state['totals']; count=state['count']; previous_seconds=state['seconds']
                torch.set_rng_state(state['rng']); random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng'])
                print(f'Resuming trial {trial} epoch {epoch} batch {start_step}',flush=True)
            loader=DataLoader(torch.utils.data.Subset(Pets('train',augment=True),order[start_step*2:]),batch_size=2,collate_fn=detection_collate,generator=torch.Generator().manual_seed(480))
            lossfile=OUT/f'loss_trial{trial}_epoch{epoch}.jsonl'
            if lossfile.exists():
                if start_step==0:
                    lossfile.rename(lossfile.with_name(lossfile.name+f'.interrupted_{int(time.time())}'))
                else:
                    records=[json.loads(x) for x in lossfile.read_text().splitlines()]
                    lossfile.write_text(''.join(json.dumps(r)+'\n' for r in records if r['step']<start_step))
            with lossfile.open('a') as log:
                for step,(xs,ts) in enumerate(loader,start=start_step):
                    opt.zero_grad(); losses=model(xs,ts); total=sum(losses.values())
                    if not torch.isfinite(total): raise RuntimeError('Nonfinite training loss')
                    total.backward(); opt.step(); row={k:float(v.detach()) for k,v in losses.items()}; row.update(total=float(total.detach()),step=step)
                    log.write(json.dumps(row)+'\n'); log.flush()
                    for k,v in losses.items(): totals[k]=totals.get(k,0)+float(v.detach())*len(xs)
                    count+=len(xs)
                    if (step+1)%25==0:
                        tmp=recovery.with_suffix('.tmp')
                        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),next_step=step+1,totals=totals,count=count,seconds=previous_seconds+time.perf_counter()-st,rng=torch.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state()),tmp)
                        tmp.replace(recovery)
                    if step%25==0: print(f'trial {trial} lr {lr} epoch {epoch} step {step}/{len(loader)} loss {float(total.detach()):.4f}',flush=True)
            train_seconds=previous_seconds+time.perf_counter()-st; model.eval(); tag=f'trial{trial}_epoch{epoch}_val'; metrics=evaluate(model,'val',tag)
            ck=OUT/f'trial{trial}_epoch{epoch}.pt'; torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),config=CFG,lr=lr,epoch=epoch),ck)
            row=dict(trial=trial,lr=lr,epoch=epoch,train_seconds=train_seconds,losses={k:v/count for k,v in totals.items()},**metrics); rows.append(row); save(OUT/'trials.json',rows)
            key=(metrics['segm_AP50:95'],metrics['bbox_AP50:95'],-epoch,-trial)
            if best is None or key>best[0]: best=(key,str(ck),row); save(OUT/'selection.json',dict(checkpoint=str(ck),criterion=CFG['selection'],row=row))
    model.load_state_dict(torch.load(require_checkpoint(best[1]),weights_only=False)['model']); model.eval()
    test=evaluate(model,'test','selected_test'); val={k:v for k,v in best[2].items() if k.startswith(('bbox','segm','inference'))}
    with (OUT/'table_2_3.csv').open('w',newline='') as f:
        fields=['split','bbox_AP50','bbox_AP50:95','segm_AP50','segm_AP50:95','inference_ms_per_image']; w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows([dict(split='VAL',**val),dict(split='TEST',**test)])
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for trial in range(len(CFG['learning_rates'])):
        rr=[r for r in rows if r['trial']==trial]
        for k in rr[0]['losses']: axes[0].plot([r['epoch'] for r in rr],[r['losses'][k] for r in rr],label=f'{trial} {k}')
        axes[1].plot([r['epoch'] for r in rr],[r['segm_AP50:95'] for r in rr],label=f'lr {CFG["learning_rates"][trial]}')
    for a in axes: a.set_xlabel('epoch'); a.legend(fontsize=6)
    axes[0].set_ylabel('TRAIN loss'); axes[1].set_ylabel('VAL mask AP50:95'); fig.tight_layout(); fig.savefig(OUT/'curves.png'); plt.close(fig)
    save(OUT/'completed.json',dict(seconds=time.perf_counter()-overall,selected=best[1],test=test))
if __name__=='__main__': main()
