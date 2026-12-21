import torch
from .c4_model import Writer
from .test_controller import setup_inputs
from .utility import UtilityRouter


def test_c4_contract():
    _, data = setup_inputs()
    net = Writer(16,6,(7,8))
    actions = torch.tensor([[0,1,3,5],[2,4,1,0]])
    for arm in ("linked","single","endpoint","private"):
        y = net(*data,actions,arm)
        assert y.dtype == torch.float32 and y.shape == data[2].shape
        assert not y[actions==0].any()
        rms = y.square().mean(-1).sqrt()
        assert ((rms>0).sum(-1)<=5).all()
        assert (rms<=1.5*data[0].square().mean(-1).sqrt()[:,None]+1.e-6).all()
        perm = torch.tensor([2,0,3,1])
        changed = torch.where(actions>=2,2+perm.argsort()[(actions-2).clamp_min(0)],actions)
        other = (*data[:4],data[4][:,perm],perm.argsort()[data[5]],data[6])
        torch.testing.assert_close(y,net(*other,changed,arm))
    y = net(*data,actions)
    y.square().sum().backward()
    for p in net.parameters():
        assert p.grad is not None and p.grad.abs().sum()>0
    actions[:,1] = 4
    torch.testing.assert_close(y[:,[0,2,3]],net(*data,actions)[:,[0,2,3]])
    worker,banks = net.summaries(*data)
    assert worker.shape==(2,4,net.worker_dim) and banks.shape==(2,4,6,net.bank_dim)
    field,chosen = net.deploy(UtilityRouter(net.worker_dim,net.bank_dim),*data)
    torch.testing.assert_close(field,net(*data,chosen))


def test_evidence_isolation():
    _,data = setup_inputs()
    net = Writer(16,6,(7,8))
    records = data[4].clone()
    records[...,0,:] += 3
    changed = (*data[:4],records,*data[5:])
    for arm in ("endpoint","private"):
        torch.testing.assert_close(net.summaries(*data,arm)[1],net.summaries(*changed,arm)[1])
    banks = net.summaries(*data,"linked")[1]
    other = net.summaries(*changed,"linked")[1]
    torch.testing.assert_close(banks[:,:,:2],other[:,:,:2])
    assert not torch.equal(banks[:,:,2:],other[:,:,2:])


def test_single_site_contrast_with_pooled_path_disabled():
    _, data = setup_inputs()
    net = Writer(16,6,(7,8))
    # Isolate the direct aligned path by making the pooled values constant.
    with torch.no_grad():
        net.kv.weight.zero_()
    actions = torch.full((2,4),2)
    before = net(*data,actions)
    site = before[0,0].norm(dim=-1).argmax().item()
    donor = data[4].clone()
    donor[0,0,site,0] = torch.nn.functional.one_hot(torch.tensor(3),6).to(donor)
    changed = (*data[:4], donor, *data[5:])
    after = net(*changed,actions)
    assert (after[0,0,site]-before[0,0,site]).abs().max()>0
    torch.testing.assert_close(after[1],before[1])
    assert not net(*changed,actions*0).any()
    banks = net.summaries(*changed)[1]
    reference = .5*(donor[0,0].float()-data[3][0,0].float()).abs().sum(-1)
    torch.testing.assert_close(banks[0,0,2,-6:-3],reference.mean(0))
    torch.testing.assert_close(banks[0,0,2,-3:],reference.amax(0))
    for arm in ("private","single"):
        options = net.summaries(*data,arm)[1][:,:,2:]
        torch.testing.assert_close(options[..., -6:],options[:,:,:1,-6:].expand_as(options[...,-6:]))
        assert (options[:,:,0,:-6]-options[:,:,1,:-6]).abs().max()>0
