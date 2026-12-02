"""Replay grouped-target fits; replace only the endpoint decoder by its fit-optimal version."""
import sys
import numpy as np
import torch
from . import signature
from .run import OUT


def main():
    import json
    original=signature.score
    records=[]
    @torch.no_grad()
    def inspect(model,data,*args):
        x,v,o,y,parent,ab,op,_=data
        codes=[]
        for i in range(0,len(y),512):
            _,read,_=model(x[i:i+512],v[i:i+512],o[i:i+512])
            codes.extend(read.argmax(-1).numpy())
        codes=np.asarray(codes)
        joint=op*16+codes[:,0]*4+codes[:,1]
        fit=parent<400
        test=parent>=480
        hist=np.bincount(4*joint[fit]+y[fit].numpy(),minlength=128).reshape(32,4)
        best=hist.argmax(1)
        perm=np.array(list(__import__("itertools").permutations(range(4))))
        match=[[float((perm[:,codes[test,r]]==ab[test,k]).mean(1).max()) for k in range(2)] for r in range(2)]
        records.append(dict(oracle_fit=int(hist.max(1).sum()),optimal_decoder_test=int((best[joint[test]]==y[test].numpy()).sum()),
                            symbol_to_operand_best_test_accuracy=match))
        return original(model,data,*args)
    signature.score=inspect
    split=int(sys.argv[sys.argv.index("--split")+1])
    assert sys.argv[sys.argv.index("--arm")+1]=="grouped"
    archived=(OUT/f"signature-{split}-grouped.json").read_bytes()
    signature.main()
    assert archived==(OUT/f"signature-{split}-grouped.json").read_bytes()
    (OUT/f"diagnosis-{split}.json").write_text(json.dumps(records,indent=2)+"\n")


if __name__=="__main__":
    main()
