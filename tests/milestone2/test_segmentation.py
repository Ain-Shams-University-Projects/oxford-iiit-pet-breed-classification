import numpy as np
import pytest
import torch
from PIL import Image
from src.milestone2.segmentation.run import paired_transform, scores

def test_mapping_resize_flip():
    raw=np.array([[1,2,3],[3,2,1]],dtype=np.uint8)
    image=Image.fromarray(np.repeat((raw*60)[:,:,None],3,axis=2))
    x,y=paired_transform(image,raw)
    xf,yf=paired_transform(image,raw,True)
    assert x.shape==(3,256,256) and y.shape==(256,256)
    assert y.dtype==torch.int64 and set(y.unique().tolist())=={0,1,2}
    assert y[0,0]==0 and y[0,-1]==2
    assert torch.equal(y.flip(-1),yf)
    assert torch.equal(x.flip(-1),xf)

@pytest.mark.parametrize('value',[0,4,255])
def test_invalid(value):
    with pytest.raises(ValueError): paired_transform(Image.new('RGB',(1,1)),np.array([[value]]))

def test_metrics():
    r=scores([[2,1,0],[0,3,1],[1,0,2]])
    assert r['mean_iou']==pytest.approx((2/4+3/5+2/4)/3)
    assert r['pixel_accuracy']==pytest.approx(.7)
    assert sum(map(sum,r['confusion_counts']))==10
    assert scores([[3,0,0],[0,0,0],[0,0,0]])['mean_iou']==1
    with pytest.raises(ValueError): scores(torch.zeros(3,3))

def test_aggregate_not_batch_average():
    a=torch.diag(torch.tensor([100,100,100])); b=torch.tensor([[0,1,0],[0,0,0],[0,0,0]])
    assert scores(a+b)['mean_iou'] != pytest.approx((scores(a)['mean_iou']+scores(b)['mean_iou'])/2)

def test_loop_updates_and_counts_pixels():
    from src.milestone2.segmentation.run import epoch
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.conv=torch.nn.Conv2d(3,3,1)
        def forward(self,x): return {'out':self.conv(x)}
    torch.manual_seed(1)
    model=Tiny(); before=model.conv.weight.detach().clone()
    loader=[(torch.randn(2,3,4,4),torch.zeros(2,4,4,dtype=torch.long))]
    r=epoch(model,loader,torch.device('cpu'),torch.optim.SGD(model.parameters(),lr=.1))
    assert sum(map(sum,r['confusion_counts']))==32
    assert not torch.equal(before,model.conv.weight)
    before=model.conv.weight.detach().clone()
    epoch(model,loader,torch.device('cpu'))
    assert torch.equal(before,model.conv.weight)
