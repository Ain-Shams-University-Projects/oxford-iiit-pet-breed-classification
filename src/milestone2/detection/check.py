"""Stage 08 validation only. No optimizer or training loop."""
import json
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from src.milestone2.common.data import PROJECT_ROOT
from src.milestone2.detection.pipeline import Pets, detection_collate, build_model

def main():
    torch.set_num_threads(4); torch.manual_seed(480)
    torch.hub.set_dir(str(PROJECT_ROOT/'milestone2/torch_cache/hub'))
    out=PROJECT_ROOT/'milestone2/stage08'; out.mkdir(exist_ok=True)
    report={'border_policy':'1 and 3 foreground; 2 background','area':'bounding box area','full_training':False}
    datasets={s:Pets(s) for s in ('train','val','test')}
    sets=[{r['image_id'] for r in d.records} for d in datasets.values()]
    assert all(not sets[i]&sets[j] for i,j in [(0,1),(0,2),(1,2)])
    report['validated']={}
    failures=[]
    empty=[]
    for s,d in datasets.items():
        count=0
        for i in range(len(d)):
            try:
                _,target=d[i]; count+=1
                if len(target['boxes']) == 0:
                    empty.append(dict(split=s,index=i,image_id=d.records[i]['image_id']))
            except ValueError as error:
                failures.append(dict(split=s,index=i,image_id=d.records[i]['image_id'],error=str(error)))
        report['validated'][s]=count
    report['failures']=failures
    report['empty_targets']=empty
    (out/'targets.json').write_text(json.dumps(report,indent=2))
    print('All targets validated',report['validated'],flush=True)
    preview_indices=list(range(4))+[e['index'] for e in empty if e['split']=='train']
    for i in preview_indices:
        x,t=datasets['train'][i]
        im=Image.fromarray((x.permute(1,2,0).numpy()*255).astype('uint8'))
        overlay=Image.new('RGB',im.size,'lime')
        if len(t['boxes']):
            mask=Image.fromarray(t['masks'][0].numpy()*100)
            im=Image.composite(overlay,im,mask)
            ImageDraw.Draw(im).rectangle(t['boxes'][0].tolist(),outline='red',width=3)
        else:
            ImageDraw.Draw(im).text((8,8),'Empty ground truth',fill='red')
        im.save(out/f'target_{i}.png')
        with Image.open(out/f'target_{i}.png') as saved:
            assert saved.size == (x.shape[2],x.shape[1])
    if failures:
        raise RuntimeError(f'{len(failures)} invalid targets; see targets.json. Forward checks blocked.')
    smoke(datasets,out,report)

def smoke(datasets,out,report):
    empty=report['empty_targets']
    loader=DataLoader(datasets['train'],batch_size=2,collate_fn=detection_collate)
    images,targets=next(iter(loader))
    empty_index=next(e['index'] for e in empty if e['split']=='train')
    images[1],targets[1]=datasets['train'][empty_index]
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=build_model(min_size=128,max_size=192,rpn_pre_nms_top_n_train=100,rpn_post_nms_top_n_train=50,
                      rpn_pre_nms_top_n_test=100,rpn_post_nms_top_n_test=50,box_detections_per_img=10).to(device)
    images=[x.to(device) for x in images]; targets=[{k:v.to(device) for k,v in t.items()} for t in targets]
    model.train()
    losses=model(images,targets)
    assert all(torch.isfinite(v) for v in losses.values())
    sum(losses.values()).backward()
    assert model.roi_heads.mask_predictor.mask_fcn_logits.weight.grad is not None
    model.zero_grad(set_to_none=True)
    empty_losses=model([images[1]],[targets[1]])
    assert all(torch.isfinite(v) for v in empty_losses.values())
    sum(empty_losses.values()).backward()
    model.zero_grad(set_to_none=True); model.eval()
    with torch.no_grad(): predictions=model(images)
    assert len(predictions)==2
    for p,x in zip(predictions,images):
        assert p['masks'].shape[1:]==(1,*x.shape[-2:])
        assert torch.isfinite(p['scores']).all()
        assert (p['labels']==1).all()
    report.update(pretrained='COCO_V1',device=str(device),losses={k:v.item() for k,v in losses.items()},
                  empty_forward_backward_passed=True, forward_backward_passed=True,inference_passed=True,smoke_resize=[128,192])
    (out/'checks.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__': main()
