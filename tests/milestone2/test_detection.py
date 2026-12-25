import numpy as np
import pytest
import torch
from PIL import Image
from src.milestone2.detection.pipeline import prepare, validate, detection_collate, build_model

def test_border_single_pixel_and_flip():
    raw=np.full((4,7),2,dtype=np.uint8); raw[1,2]=3
    x,t=prepare(Image.new('RGB',(7,4),'white'),raw,8)
    assert t['boxes'].tolist()==[[2,1,3,2]] and t['area'].item()==1
    assert x.min()==1 and t['labels'].tolist()==[1]
    xf,tf=prepare(Image.new('RGB',(7,4),'white'),raw,8,True)
    assert tf['boxes'].tolist()==[[4,1,5,2]]
    assert torch.equal(t['masks'].flip(-1),tf['masks'])
    images,targets=detection_collate([(x,t),(xf,tf)])
    assert isinstance(images,list) and len(targets)==2

def test_disconnected_edges_and_corruption():
    raw=np.full((4,7),2,dtype=np.uint8); raw[0,0]=1; raw[-1,-1]=3
    x,t=prepare(Image.new('RGB',(7,4)),raw,0)
    assert t['boxes'].tolist()==[[0,0,7,4]] and t['masks'].sum()==2
    t['boxes'][0,2]=6
    with pytest.raises(ValueError): validate(x,t)

@pytest.mark.parametrize('raw',[np.zeros((4,7)),np.full((4,7),255),np.ones((7,4))])
def test_invalid(raw):
    with pytest.raises(ValueError): prepare(Image.new('RGB',(7,4)),raw,0)

def test_heads():
    model=build_model(False)
    assert model.roi_heads.box_predictor.cls_score.out_features==2
    assert model.roi_heads.mask_predictor.mask_fcn_logits.out_channels==2


def test_empty_targets_and_mixed_collate():
    x,t=prepare(Image.new('RGB',(7,4)),np.full((4,7),2),1,True)
    assert t['boxes'].shape==(0,4) and t['masks'].shape==(0,4,7)
    assert all(t[k].shape==(0,) for k in ('labels','area','iscrowd'))
    assert t['image_id'].tolist()==[1]
    raw=np.full((4,7),2); raw[0,0]=1
    images,targets=detection_collate([(x,t),prepare(Image.new('RGB',(7,4)),raw,2)])
    assert [len(t['boxes']) for t in targets]==[0,1]
    targets[0]['masks']=torch.empty((1,4,7),dtype=torch.uint8)
    with pytest.raises(ValueError): validate(images[0],targets[0])


def test_exact_raw_mapping_and_target_schema():
    raw=np.array([[1,2,3],[2,3,1]],dtype=np.uint8)
    x,t=prepare(Image.new('RGB',(3,2)),raw,42)
    assert torch.equal(t['masks'],torch.tensor([[[1,0,1],[0,1,1]]],dtype=torch.uint8))
    assert t['boxes'].tolist()==[[0,0,3,2]]
    assert t['labels'].tolist()==[1] and t['iscrowd'].tolist()==[0]
    assert t['image_id'].tolist()==[42]
    assert x.dtype==torch.float32 and t['boxes'].dtype==t['area'].dtype==torch.float32
    assert all(t[k].dtype==torch.int64 for k in ('labels','iscrowd','image_id'))
