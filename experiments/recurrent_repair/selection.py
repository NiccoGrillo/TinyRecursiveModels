"""Apply the predeclared rule to the calibration pilot only."""
from pathlib import Path
import json
from .proposals import OPTIONS

HERE = Path(__file__).parent


def selected():
    raw = json.loads((HERE/"evidence/pilot-0.json").read_text())
    assert len(raw["waves"])==16
    def solves(key):
        return sum(sum(w["answers"][key]) for w in raw["waves"])
    current = solves("current")
    assert current==425
    rows = {k:{arm:solves(arm+"/"+k) for arm in ("pooled","mean","parent")} for k in OPTIONS}
    option = max(OPTIONS,key=lambda k:rows[k]["pooled"])
    return dict(rows=rows,option=option,baseline=current,advance=rows[option]["pooled"]>=current+20)


if __name__=="__main__":
    print(json.dumps(selected(),indent=2))
