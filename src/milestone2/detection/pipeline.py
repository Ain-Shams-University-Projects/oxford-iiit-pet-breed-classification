"""One pet instance: trimap 1 and border 3 are foreground; 2 is background.

Disconnected foreground regions remain one instance. Boxes use exclusive maxima.
Images stay RGB float32 [0,1]; torchvision owns normalization and resizing.
"""
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from src.common.data_io import load_trimap
from src.common.paths import require_file
from src.milestone2.common.data import FrozenDataset, PROJECT_ROOT


def prepare(image, raw, image_id, flip=False):
    raw = np.asarray(raw)
    if raw.ndim != 2 or not np.isin(raw, [1, 2, 3]).all():
        raise ValueError('Expected raw trimap IDs 1/2/3')
    if image.size != (raw.shape[1], raw.shape[0]):
        raise ValueError('Image and trimap dimensions differ')
    mask = torch.from_numpy(np.isin(raw, [1, 3]).astype(np.uint8))
    x = to_tensor(image.convert('RGB'))
    if flip:
        x, mask = x.flip(-1), mask.flip(-1)
    ys, xs = torch.where(mask != 0)
    n = int(len(xs) > 0)
    box = (torch.tensor([[xs.min(), ys.min(), xs.max()+1, ys.max()+1]], dtype=torch.float32)
           if n else torch.empty((0,4), dtype=torch.float32))
    target = dict(boxes=box, labels=torch.ones(n, dtype=torch.int64),
                  masks=mask[None] if n else torch.empty((0,*mask.shape), dtype=torch.uint8), image_id=torch.tensor([image_id], dtype=torch.int64),
                  area=((box[:,2]-box[:,0])*(box[:,3]-box[:,1])),
                  iscrowd=torch.zeros(n, dtype=torch.int64))
    validate(x, target)
    return x, target


def validate(x, t):
    def require(ok, message):
        if not bool(ok): raise ValueError(message)
    require(x.ndim == 3 and x.shape[0] == 3 and x.dtype == torch.float32, 'Invalid image shape/dtype')
    require(torch.isfinite(x).all() and (x >= 0).all() and (x <= 1).all(), 'Image must be finite [0,1]')
    h,w = x.shape[-2:]
    require('boxes' in t and t['boxes'].ndim == 2 and len(t['boxes']) in (0,1), 'Expected zero or one instance')
    n=len(t['boxes'])
    for key, shape, dtype in [('boxes',(n,4),torch.float32), ('labels',(n,),torch.int64),
                              ('masks',(n,h,w),torch.uint8), ('image_id',(1,),torch.int64),
                              ('area',(n,),torch.float32), ('iscrowd',(n,),torch.int64)]:
        require(key in t and t[key].shape == shape and t[key].dtype == dtype, f'Invalid {key}')
        require(torch.isfinite(t[key]).all(), f'Nonfinite {key}')
    require((t['labels'] == 1).all() and (t['iscrowd'] == 0).all() and (t['image_id'] >= 0).all(), 'Invalid metadata')
    if n == 0: return
    m=t['masks'][0]
    require(((m == 0) | (m == 1)).all() and m.any(), 'Invalid binary mask')
    y,z=torch.where(m != 0)
    expected=torch.stack([z.min(),y.min(),z.max()+1,y.max()+1]).to(t['boxes'])
    require(torch.equal(t['boxes'][0],expected), 'Box must tightly bound mask')
    a,b,c,d=t['boxes'][0]
    require(0 <= a < c <= w and 0 <= b < d <= h, 'Box out of bounds')
    require(torch.equal(t['area'], ((c-a)*(d-b)).reshape(1)), 'Invalid box area')


class Pets(Dataset):
    def __init__(self, split, augment=False, *, project_root=PROJECT_ROOT, dataset_root=None):
        self.records=FrozenDataset(split, project_root, dataset_root=dataset_root).records
        self.offset={'train':0,'val':10000,'test':20000}[split]
        self.augment=augment and split == 'train'
    def __len__(self): return len(self.records)
    def __getitem__(self,index):
        r=self.records[index]
        with Image.open(require_file(r['image_path'], 'dataset image', 'Restore the original images archive')) as image:
            return prepare(image,load_trimap(r['trimap_path']),self.offset+index,
                           self.augment and torch.rand(()).item() < .5)


def detection_collate(batch):
    images,targets=zip(*batch)
    return list(images),list(targets)


def build_model(pretrained=True, **kwargs):
    model=maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None,
                              weights_backbone=None, **kwargs)
    model.roi_heads.box_predictor=FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features,2)
    model.roi_heads.mask_predictor=MaskRCNNPredictor(model.roi_heads.mask_predictor.conv5_mask.in_channels,256,2)
    return model
