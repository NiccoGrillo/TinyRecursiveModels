"""Only arithmetic with synthetic tensors and archived metadata."""
import numpy as np
import torch
from .affinity import affinity, position_maps, observe, frequency_rule
from .test_inputs import fixture


def test_frequency_and_permutation():
    v = np.random.default_rng(42).integers(0,9,size=(97,81))
    v[:,1] = v[:,0]
    f,m = affinity(v)
    renamed = np.random.default_rng(3).permutation(9)[v]
    assert np.array_equal(m,affinity(renamed)[1])
    assert np.allclose(f[0,1],(97+1/9)/98)
    assert np.array_equal(f,f.T)
    assert np.allclose(np.diagonal(m,axis1=-2,axis2=-1),0)
    wrong = position_maps(m,"misaligned")
    assert not np.array_equal(m,wrong)
    assert np.array_equal(np.sort(m.flatten()),np.sort(wrong.flatten()))


def test_prior_comparator_and_removal():
    obs,_,_ = fixture()
    x = observe(obs,"local_parent")
    assert torch.equal(x["hist"][:,3],x["hist"][:,1])
    assert torch.equal(x["hist"][:,4],x["hist"][:,1])
    assert not torch.equal(obs["hist"],x["hist"])
    # All queried candidates have equal mass. A match in a copy is downweighted.
    obs["hist"].fill_(.25)
    f = torch.full((81,81),.01)
    assert frequency_rule(obs,f).sign()[0].tolist()==[0,1,0,0,0,0]
