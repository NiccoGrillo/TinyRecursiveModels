"""Forward contract checks. All optimizer updates and campaign gradients run on Isambard."""
import torch

from experiments.decision_stability.model import load_model,smoke_config
from .model import WorkspaceWrite,batch,inject,other_mean


@torch.no_grad()
def test_no_self_input_and_local_swap():
    x = torch.tensor([[[1.],[2.],[3.]]])
    assert other_mean(x,torch.tensor([[True,False,True]])).squeeze().tolist()==[3.,2.,1.]
    torch.manual_seed(319)
    model = load_model({**smoke_config(),"H_cycles":3,"L_cycles":6})
    board = torch.ones(3,81,dtype=torch.long)
    board[:,:4] = 4
    b = batch(board)
    h = torch.randn(3,3,82,32)
    l = torch.randn_like(h)
    d = dict(x=board,h=h,l=l,c8=torch.rand(3,3))
    writer = WorkspaceWrite(32,"bound")
    st,zero = writer(d)
    current,z,dose = inject(model,st,b,zero)
    natural,reference = model.step(st,b)
    assert not dose and torch.equal(z,reference)
    assert torch.equal(natural.z_H,current.z_H) and torch.equal(natural.z_L,current.z_L)
    writer.decode[-1].weight.normal_(std=.03)
    st,delta = writer(d)
    assert (delta.abs()<=.20).all() and not delta[:,:5].any()
    assert torch.equal(st.z_H,h[:,0]) and torch.equal(st.z_L,l[:,0])
    swapped = dict(d,h=h[:,[0,2,1]],l=l[:,[0,2,1]])
    assert torch.equal(writer(swapped)[1],delta)
    assert not torch.equal(writer(d,"cross")[1],delta)
    flip = torch.cat((torch.tensor([False]),writer.half_mask))[None,None,:,None]
    crossed = dict(d,h=torch.where(flip,swapped["h"],h),l=torch.where(flip,swapped["l"],l))
    assert torch.equal(writer(crossed)[1],writer(d,"cross")[1])
    writer.arm = "unordered"
    assert torch.equal(writer(d)[1],writer(crossed)[1])
