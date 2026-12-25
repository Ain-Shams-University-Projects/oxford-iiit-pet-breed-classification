"""Stage 10: paired binary masks; thresholds selected on VAL only."""
import json, csv, hashlib
from src.common.paths import repository_artifact, require_checkpoint
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large
from pycocotools import mask as mu
from src.milestone2.common.data import FrozenDataset, PROJECT_ROOT
from src.milestone2.segmentation.run import paired_transform
from src.common.data_io import load_trimap

OUT=PROJECT_ROOT/'milestone2/stage10'
GRID=[.1,.25,.5,.75,.9]
def dump(name,obj): (OUT/name).write_text(json.dumps(obj,indent=2),encoding='utf-8')
def counts(p,g): return int((p&g).sum()),int((p|g).sum())
def rle(p):
    a=mu.encode(np.asfortranarray(p.astype('uint8'))); a['counts']=a['counts'].decode(); return a
def main():
    torch.set_num_threads(4); OUT.mkdir(exist_ok=True)
    assert (PROJECT_ROOT/'milestone2/stage09/completed.json').exists()
    model=deeplabv3_mobilenet_v3_large(weights=None,weights_backbone=None,num_classes=3)
    state=torch.load(require_checkpoint(PROJECT_ROOT/'milestone2/stage07/best.pt'),map_location='cpu',weights_only=False)['model']
    # Training's pretrained backbone enables the auxiliary head.
    if any(k.startswith('aux_classifier.') for k in state):
        model=deeplabv3_mobilenet_v3_large(weights=None,weights_backbone=None,num_classes=3,aux_loss=True)
    model.load_state_dict(state); model.eval()
    selection=json.loads((PROJECT_ROOT/'milestone2/stage09/selection.json').read_text())
    stem=repository_artifact(PROJECT_ROOT, selection['checkpoint']).stem
    protocol=dict(reference='raw trimap IDs 1 OR 3; ID 2 background',coordinates='original image H,W; semantic probabilities bilinear resized with align_corners=False before thresholding; instance RLE already original coordinates',semantic='sum softmax pet and border probabilities',instance='union ALL category 1 masks above selected score; saved mask cutoff 0.5 fixed before TEST',grid=GRID,selection='maximize aggregate VAL intersection/union; first (lowest) threshold wins ties',empty='empty prediction on positive reference is a miss; zero union IoU=1; no IDs dropped',extras='all retained detections unioned, including extras; count detections beyond one separately',separation='binary aggregate pet IoU is not three-class mean IoU or AP',selected_instance_checkpoint=selection['checkpoint'])
    dump('protocol.json',protocol)
    thresholds=None
    for split,tag,offset in [('val',stem+'_val',10000),('test','selected_test',20000)]:
        if split=='test': thresholds=json.loads((OUT/'thresholds.json').read_text())['selected']
        records=FrozenDataset(split).records
        grouped={}
        for d in json.loads((PROJECT_ROOT/f'milestone2/stage09/{tag}_masks.json').read_text()):
            assert offset<=d['image_id']<offset+len(records)
            assert d['category_id']==1
            grouped.setdefault(d['image_id'],[]).append(d)
        totals={m:{str(t):[0,0] for t in GRID} for m in ['semantic','instance']}
        rows=[]; predictions=[]
        for i,rec in enumerate(records):
            raw=load_trimap(rec['trimap_path']); gt=np.isin(raw,[1,3]); h,w=gt.shape
            with Image.open(rec['image_path']) as im: x,_=paired_transform(im,raw)
            with torch.inference_mode():
                prob=model(x[None])['out'].softmax(1)[:,[0,2]].sum(1,keepdim=True)
                prob=F.interpolate(prob,size=(h,w),mode='bilinear',align_corners=False)[0,0].numpy()
            detections=grouped.get(offset+i,[])
            decoded=[(d['score'],mu.decode(d['segmentation']).astype(bool)) for d in detections]
            assert all(m.shape==gt.shape for _,m in decoded)
            result={}
            for method in totals:
                for t in (GRID if split=='val' else [thresholds[method]]):
                    kept=[m for s,m in decoded if s>=t]
                    p=prob>=t if method=='semantic' else (np.logical_or.reduce(kept) if kept else np.zeros_like(gt))
                    inter,union=counts(p,gt)
                    if split=='val':
                        a=totals[method][str(t)]; a[0]+=inter; a[1]+=union
                    else:
                        result[method]=p
                        rows.append(dict(index=i,image_id=offset+i,image_path=str(rec['image_path']),method=method,intersection=inter,union=union,iou=inter/union if union else 1.,miss=int(gt.any() and not p.any()),no_overlap=int(gt.any() and inter==0),detections=len(kept) if method=='instance' else '',extra_detections=max(0,len(kept)-1) if method=='instance' else ''))
                        predictions.append(dict(image_id=offset+i,method=method,segmentation=rle(p)))
            if split=='test' and i%200==0:
                print(split,i,len(records),flush=True)
            elif split=='val' and i%200==0: print(split,i,len(records),flush=True)
        if split=='val':
            selected={m:max(GRID,key=lambda t:totals[m][str(t)][0]/max(1,totals[m][str(t)][1])) for m in totals}
            dump('thresholds.json',dict(selected=selected,validation_counts=totals))
            print('LOCKED',selected,flush=True)
        else:
            with (OUT/'per_image.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            dump('predictions.json',predictions)
            metrics={}
            for m in totals:
                rr=[r for r in rows if r['method']==m]; a=sum(r['intersection'] for r in rr); b=sum(r['union'] for r in rr)
                metrics[m]=dict(images=len(rr),intersection=a,union=b,aggregate_pet_iou=a/b,mean_image_iou=float(np.mean([r['iou'] for r in rr])),misses=sum(r['miss'] for r in rr),no_overlap=sum(r['no_overlap'] for r in rr))
                if m=='instance': metrics[m].update(no_detections=sum(r['detections']==0 for r in rr),multiple_detections=sum(r['detections']>1 for r in rr),extra_detections=sum(r['extra_detections'] for r in rr))
            dump('metrics.json',metrics)
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            sem=[r for r in rows if r['method']=='semantic']; ins=[r for r in rows if r['method']=='instance']
            choices=[('both_success',max(range(len(records)),key=lambda j:min(sem[j]['iou'],ins[j]['iou']))),('semantic_failure',min(range(len(records)),key=lambda j:sem[j]['iou'])),('instance_failure',min(range(len(records)),key=lambda j:ins[j]['iou'])),('largest_disagreement',max(range(len(records)),key=lambda j:abs(sem[j]['iou']-ins[j]['iou'])))]
            examples=[]
            for label,j in choices:
                rec=records[j]; gt=np.isin(load_trimap(rec['trimap_path']),[1,3])
                masks=[mu.decode(predictions[2*j+k]['segmentation']) for k in range(2)]
                fig,ax=plt.subplots(1,4,figsize=(14,4))
                with Image.open(rec['image_path']) as im: ax[0].imshow(im)
                for a,p,title in zip(ax[1:],[gt,*masks],['Reference',f"Semantic IoU {sem[j]['iou']:.3f}",f"Instance IoU {ins[j]['iou']:.3f}"]): a.imshow(p,vmin=0,vmax=1,cmap='gray'); a.set_title(title)
                for a in ax: a.axis('off')
                fig.tight_layout(); fig.savefig(OUT/f'{label}.png',dpi=140); plt.close(fig)
                examples.append(dict(rule=label,index=j,semantic=sem[j],instance=ins[j]))
            dump('examples.json',examples)
            text=f"# Stage 10 comparison\n\n{json.dumps(metrics,indent=2)}\n\nThresholds were fixed on VAL before TEST. All TEST IDs are retained in frozen order, both masks use original coordinates. Representative figures are deterministic extrema (selection rules in examples.json), not estimates of typical performance. Binary foreground includes border, unlike stage 07 pet-only class IoU. Models retain their trained input preprocessing; this compares delivered systems, not identical architectures or input resolution. Saved instance masks use the predeclared 0.5 pixel cutoff; only score threshold is tuned on VAL.\n\nببساطة: IoU بتقيس قد إيه الماسك المتوقع متداخل مع الماسك الحقيقي: مساحة التقاطع مقسومة على مساحة الاتحاد. هنا بنجمع التقاطع والاتحاد لكل الصور، والصورة اللي الموديل فوّتها بتتحسب برضه. أما AP فبتقيّم اكتشاف كل حيوان لوحده وترتيب التوقعات حسب الثقة، وبتتأثر بالاكتشافات الزيادة والحيوانات اللي الموديل ما اكتشفهاش. عشان كده AP وIoU مش نفس المقياس، ومينفعش نقارن أرقامهم مباشرة. ومتوسط IoU لثلاث فئات مقياس منفصل عن IoU للحيوان كقناع ثنائي.\n"
            (OUT/'README.md').write_text(text,encoding='utf-8')
            dump('completed.json',dict(images=len(records),thresholds=thresholds))
            print(metrics,flush=True)
if __name__=='__main__': main()
