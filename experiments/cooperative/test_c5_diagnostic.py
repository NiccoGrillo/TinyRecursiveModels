import numpy as np
import pytest
from .c5_diagnostic import diagnose
from .c5_score import METHODS


def test_redundant_wins_and_hidden_recovery():
    team=np.zeros((5,7),bool)
    team[:2,0]=True
    out=np.zeros((5,len(METHODS),4),bool)
    keep=np.ones((5,len(METHODS),8),bool)
    out[[0,1,2],METHODS.index("full"),2]=True
    out[[3,4],METHODS.index("release"),2]=True
    out[3,METHODS.index("hide"),2]=True
    keep[3,METHODS.index("full"),7]=False
    d=diagnose(team,out,keep)["methods"]["full"]
    assert d["already_covered"]["net"]==2
    assert d["need_rescue"]["gains"]==1 and d["need_rescue"]["losses"]==2
    assert d["losses_from_release"]["hidden_valid_and_copied"]==1
    assert d["gains_over_release"]["hidden_valid"]==0
    keep[2,METHODS.index("full"),7]=False
    with pytest.raises(ValueError):
        diagnose(team,out,keep)
