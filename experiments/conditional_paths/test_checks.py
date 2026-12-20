"""Archive verification fixtures. Use no checkpoints or problems."""
import numpy as np
import pytest

from .checks import validate


def sample(m=6,n=4,k=8):
    shape = (m,4,n,k)
    a = dict(energy=np.ones(shape,np.float32), grid=np.ones(shape+(900,),np.uint8),
             winner=np.zeros(shape[:-1],np.int64), first=np.zeros(shape,np.int16),
             **{s:np.ones(shape,bool) for s in ("exact","strict","shortest")})
    p = shape[:-1]+(k//2,)
    a.update(logit=np.full(p,-.1,np.float32), take=np.zeros(p,bool),
             strength=np.zeros(p,np.float32),changed=np.zeros(p,bool))
    a["take"][3:5] = True
    return a


def test_replay_matched_and_protected():
    a=sample()
    validate(a,8,6,4)
    validate(a,8,6,4,raw=True)
    a["grid"][1,1,1,0,20] = 3
    with pytest.raises(ValueError,match="protected predictions"):
        validate(a,8,6,4,raw=True)


def test_an_earlier_action_can_explain_a_later_change():
    a=sample()
    a["grid"][1,3,2,1,30] = 2
    with pytest.raises(ValueError,match="unedited B"):
        validate(a,8,6,4,raw=True)
    a["logit"][1,1,2,0]=.6
    with pytest.raises(ValueError,match="threshold"):
        validate(a,8,6,4,raw=True)
    a["take"][1,1,2,0]=True
    assert validate(a,8,6,4,raw=True)[1,3,2,0]
    a["grid"][1,0,2,1,25] = 3
    with pytest.raises(ValueError,match="unedited B"):
        validate(a,8,6,4,raw=True)


def test_unchanged_energy_and_ties():
    a=sample(3,4,32)
    a["winner"][2,2,1]=1
    with pytest.raises(ValueError,match="tie resolution"):
        validate(a,32,3,4)
    a["winner"].fill(0)
    a["energy"][2,0,1,1]=2
    with pytest.raises(ValueError,match="unchanged B"):
        validate(a,32,3,4)


def test_no_misgraded_duplicates():
    a=sample()
    a["strict"][1,0,0,1]=False
    with pytest.raises(ValueError,match="duplicate outcomes"):
        validate(a,8,6,4)
