"""Three-class Oxford Pets segmentation, with explicit loops and frozen splits."""
import argparse
from src.common.paths import require_checkpoint
import csv
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as F
from torchvision.models import MobileNet_V3_Large_Weights
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large
from src.common.data_io import load_trimap
from src.common.paths import require_file
from src.milestone2.common.data import FrozenDataset, PROJECT_ROOT
from src.milestone2.common.engine import seed_everything

CLASSES = ['pet', 'background', 'border']

def paired_transform(image, raw, flip=False):
    raw = np.asarray(raw)
    if raw.ndim != 2 or not np.isin(raw, [1, 2, 3]).all():
        raise ValueError('Expected raw trimap IDs 1/2/3')
    if image.size != (raw.shape[1], raw.shape[0]):
        raise ValueError('Image/mask dimensions differ')
    mask = Image.fromarray(raw.astype(np.uint8)).resize((256, 256), Image.Resampling.NEAREST)
    image = image.convert('RGB').resize((256, 256), Image.Resampling.BILINEAR)
    if flip:
        image = F.hflip(image)
        mask = F.hflip(mask)
    return F.normalize(F.to_tensor(image), [.485,.456,.406], [.229,.224,.225]), torch.from_numpy(np.array(mask).astype(np.int64)-1)

class Pets(Dataset):
    def __init__(self, split, *, project_root=PROJECT_ROOT, dataset_root=None):
        self.records = FrozenDataset(split, project_root, dataset_root=dataset_root).records
        self.split = split
    def __len__(self): return len(self.records)
    def __getitem__(self, index):
        r = self.records[index]
        with Image.open(require_file(r['image_path'], 'dataset image', 'Restore the original images archive')) as image:
            return paired_transform(image, load_trimap(r['trimap_path']), self.split == 'train' and torch.rand(()).item() < .5)

def scores(confusion):
    c = torch.as_tensor(confusion, dtype=torch.float64)
    if c.shape != (3,3) or (c < 0).any() or c.sum() == 0:
        raise ValueError('Expected nonempty nonnegative 3x3 confusion counts')
    union = c.sum(0)+c.sum(1)-c.diag()
    valid = union > 0
    iou = c.diag()/union.clamp_min(1)
    return dict(mean_iou=iou[valid].mean().item(), class_ious={k: (iou[i].item() if valid[i] else None) for i,k in enumerate(CLASSES)}, pixel_accuracy=(c.diag().sum()/c.sum()).item(), confusion_counts=c.to(torch.int64).tolist())

def epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    # Freeze batch statistics: safe even for a final batch of one image.
    if optimizer is not None:
        for m in model.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm): m.eval()
    confusion = torch.zeros(3,3,dtype=torch.int64,device=device)
    loss_sum = pixels = 0
    start = perf_counter()
    with torch.set_grad_enabled(optimizer is not None):
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            if optimizer is not None: optimizer.zero_grad(set_to_none=True)
            logits=model(x)['out']
            loss=torch.nn.functional.cross_entropy(logits,y)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            confusion += torch.bincount((y*3+logits.argmax(1)).flatten(),minlength=9).reshape(3,3)
            loss_sum += loss.item()*y.numel()
            pixels += y.numel()
    if device.type == 'cuda': torch.cuda.synchronize()
    return dict(scores(confusion.cpu()), loss=loss_sum/pixels, seconds=perf_counter()-start)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--threads',type=int,default=4)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    seed_everything(480)
    out=PROJECT_ROOT/'milestone2/stage07'; out.mkdir(exist_ok=True)
    if (out/'test_started.json').exists(): raise RuntimeError('TEST already started; refusing repeated evaluation')
    datasets={s:Pets(s) for s in ('train','val','test')}
    audit={}
    for s,d in datasets.items():
        counts=np.zeros(3,dtype=np.int64)
        for r in d.records:
            raw=load_trimap(r['trimap_path'])
            counts += np.bincount(raw.flatten(),minlength=4)[1:4]
        audit[s]={'images':len(d),'raw_pixel_counts':counts.tolist()}
    (out/'trimap_audit.json').write_text(json.dumps(audit,indent=2))
    loaders={s:DataLoader(d,batch_size=args.batch_size,shuffle=s=='train',num_workers=0,generator=torch.Generator().manual_seed(480)) for s,d in datasets.items()}
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=deeplabv3_mobilenet_v3_large(weights=None,weights_backbone=MobileNet_V3_Large_Weights.DEFAULT,num_classes=3).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
    history=[]; best=-1
    (out/'config.json').write_text(json.dumps(dict(vars(args),device=str(device),seed=480,classes=CLASSES,selection='VAL aggregate mean IoU; earliest tie',absent_class='excluded only when union is zero'),indent=2))
    for e in range(args.epochs):
        train=epoch(model,loaders['train'],device,optimizer)
        val=epoch(model,loaders['val'],device)
        history.append(dict(epoch=e+1,train=train,val=val))
        state=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=e+1,val=val)
        torch.save(state,out/'last.pt')
        if val['mean_iou']>best:
            best=val['mean_iou']; torch.save(state,out/'best.pt')
        (out/'history.json').write_text(json.dumps(history,indent=2))
        print(e+1,train['loss'],val['mean_iou'],flush=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for split in ('train','val'):
        ax[0].plot([h[split]['loss'] for h in history],label=split)
        ax[1].plot([h[split]['mean_iou'] for h in history],label=split)
    ax[0].set_title('Pixel cross-entropy'); ax[1].set_title('Aggregate mean IoU')
    for a in ax: a.set_xlabel('Epoch (zero based)'); a.legend()
    fig.savefig(out/'curves.png'); plt.close(fig)
    model.load_state_dict(torch.load(require_checkpoint(out/'best.pt'),map_location=device,weights_only=False)['model'])
    (out/'test_started.json').write_text(json.dumps({'selected_val_mean_iou':best}))
    result=epoch(model,loaders['test'],device)
    (out/'test_metrics.json').write_text(json.dumps(result,indent=2))
    with (out/'table_2_2.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['model','mean_iou',*CLASSES,'pixel_accuracy','test_seconds'])
        w.writerow(['DeepLabV3-MobileNetV3',result['mean_iou'],*result['class_ious'].values(),result['pixel_accuracy'],result['seconds']])
    model.eval()
    with torch.no_grad():
        for i in range(6):
            x,y=datasets['test'][i]; pred=model(x[None].to(device))['out'].argmax(1)[0].cpu()
            fig,ax=plt.subplots(1,3)
            ax[0].imshow((x.permute(1,2,0)*torch.tensor([.229,.224,.225])+torch.tensor([.485,.456,.406])).clamp(0,1))
            for a,m,title in zip(ax[1:],[y,pred],['Ground truth','Prediction']): a.imshow(m,vmin=0,vmax=2,cmap='viridis'); a.set_title(title)
            for a in ax: a.axis('off')
            fig.savefig(out/f'example_{i}.png'); plt.close(fig)

if __name__=='__main__': main()
