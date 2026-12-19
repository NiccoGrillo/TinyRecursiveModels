"""Label-free selection, separate timing runs and delayed CPU grading."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from backbone import TRAIN, WEIGHTS, checked, encode, energy, fresh, rows, step
from capture import CARRY, CLOCK, SERIAL, dump, solver_for, start, timer
from predict import SCORER, digest
from test_trace import column, TEST, B, DRAWS, N
from train_reader import MODES, SEEDS, STEPS, Ranker, Reader

READERS = ('time','last','blind','shuffle')
ORDINARY = ('nine','mixed','serial','release')


def learners(run, jobs, code):
    if len(jobs)!=8 or len(set(jobs))!=8 or any(not j.isdecimal() for j in jobs):
        raise ValueError('Expected eight different fits')
    parts, meta, schedules = {}, {}, {}
    for j in jobs:
        path = run.parent/j
        cfg, done = (json.loads((path/f).read_text()) for f in ('config.json','done.json'))
        mode, seed = cfg['mode'],cfg['seed']
        if (mode,seed) in parts or mode not in MODES or seed not in SEEDS:
            raise ValueError(j)
        if cfg['train_sha']!=TRAIN or done['steps']!=STEPS or cfg['job']!=j:
            raise ValueError('Unexpected training inputs')
        if any(code[k]!=v for k,v in cfg['code'].items()):
            raise ValueError('Training source mismatch')
        state = torch.load(checked(path/'ema.pt',done['ema_sha']),map_location='cpu',weights_only=True)
        if state['cfg']!=cfg or state['step']!=STEPS or not (
                state['schedule_sha']==done['schedule_sha']==schedules.setdefault(seed,done['schedule_sha'])):
            raise ValueError('Mismatch in training provenance')
        model = Ranker() if mode=='rank' else Reader()
        model.load_state_dict(state['model'],strict=True)
        parts[mode,seed] = model.eval().cuda()
        meta[j] = dict(mode=mode,seed=seed,ema_sha=done['ema_sha'],schedule_sha=done['schedule_sha'])
    return parts,meta


def synth(x,p,v,model,mode):
    if mode=='shuffle':
        p = torch.stack([p[:,i].roll(i-7,1) for i in range(8)],dim=1)
        v = torch.stack([v[:,i].roll(i-7,1) for i in range(8)],dim=1)
        mode = 'time'
    final = model(x,p,v,mode)[:,-1]
    if not torch.isfinite(final).all():
        raise FloatingPointError('Nonfinite reader prediction')
    return final.argmax(-1)


@torch.no_grad()
def decide(x, block, nets):
    # Identical shared candidate order for every policy and both seeds.
    hard = block['votes'].long()
    serial,release = hard[:,:10,-1],hard[:,10:,-1]
    mixed = torch.cat((serial[:,:5],release[:,:5]),1)
    nine = mixed[:,:9]
    policies = dict(nine=nine,mixed=mixed,serial=serial,release=release)
    idx = [0,1,2,3,4,10,11,12,13]
    v = hard[:,idx].transpose(1,2)
    p = block['probs'][:,idx].transpose(1,2).float()
    if not torch.equal(v[:,-1],nine):
        raise ValueError('Wrong reader inputs')
    result = {k: [] for k in (*ORDINARY,*READERS)}
    extras = {k: [] for k in READERS}
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for seed in SEEDS:
            judge = nets['rank',seed]
            for k,items in policies.items():
                result[k].append(judge(x,items)[0])
            for mode in READERS:
                model = nets['time' if mode=='shuffle' else mode,seed]
                proposal = synth(x,p,v,model,mode)
                extras[mode].append(proposal.byte())
                items = torch.cat((nine,proposal[:,None]),1)
                result[mode].append(judge(x,items)[0])
    scores = {k+'_scores':torch.stack(a) for k,a in result.items()}
    predictions = {k:torch.stack(a) for k,a in extras.items()}
    return scores,predictions


@torch.no_grad()
def bench(solvers, nets, boards):
    """Complete independent calls on fixed train-file questions, never scored.

    Shared test cache is an evaluation convenience. Recompute just the required
    attempts in each timed policy, omit intermediates it cannot use and include
    decode, reader, learned judgment or energies, argmax and final gather.
    """
    def solve(base, x, n, seed, record=False, include_energy=False):
        torch.cuda.manual_seed(seed)
        emb = base.input_embeddings(x.repeat_interleave(n,0))
        z = fresh(base,emb)
        ps,vs = [],[]
        for t in range(1,169):
            z = step(base,z,emb)
            if t==168 or (record=='all' and t in CLOCK):
                logits = base.decode(z).float()
                vs.append(logits.argmax(-1).unflatten(0,(B,n)))
                if record:
                    from descent import log_stablemax
                    ps.append(log_stablemax(logits,-1).exp().half().unflatten(0,(B,n)))
        cost = energy(base,z,emb).view(B,n) if include_energy else None
        return torch.stack(vs,1),torch.stack(ps,1) if record else None,cost

    def execute(name,x,r):
        primary = 1 if name.startswith('release') else 0
        judge = nets['rank',SEEDS[r%2]]
        seed = 891+300*r
        if name in ('mixed','time','last','blind'):
            reader = name!='mixed'
            record = 'all' if name=='time' else name=='last'
            a,ap,_ = solve(solvers[0],x,5,seed,record)
            b,bp,_ = solve(solvers[1],x,4 if reader else 5,seed+20,record)
            v = torch.cat([a,b],2)
            candidates = v[:,-1]
            if reader:
                if name=='blind':
                    p = torch.zeros((B,8,9,900,6),device=x.device)
                    v = v.expand(-1,8,-1,-1)
                else:
                    p = torch.cat([ap,bp],2).float()
                    if name=='last':
                        p = p.expand(-1,8,-1,-1,-1)
                        v = v.expand(-1,8,-1,-1)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    added = synth(x,p,v,nets[name,SEEDS[r%2]],name)
                candidates = torch.cat([candidates,added[:,None]],1)
        else:
            e = 'energy' in name
            v,_,eng = solve(solvers[primary],x,5 if name.endswith('5') else 10,seed,False,e)
            candidates = v[:,-1]
            if e:
                return candidates[torch.arange(B,device=x.device),eng.argmin(-1)]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            score,_ = judge(x,candidates)
        return candidates[torch.arange(B,device=x.device),score.argmax(-1)]

    tasks = ('time','mixed','last','blind','serial','release',
             'serial_energy','release_energy','serial_energy5','release_energy5')
    records = {k:[] for k in tasks}
    for r in range(5):
        for name in (tasks if r%2==0 else tasks[::-1]):
            x = boards[r*B:(r+1)*B]
            torch.cuda.reset_peak_memory_stats()
            t = timer()
            picked = execute(name,x,r)
            seconds = timer()-t
            if picked.shape!=(B,900):
                raise ValueError('Policy shape')
            if r:
                records[name].append([seconds,torch.cuda.max_memory_allocated()])
        print('timing',r,flush=True)
    return dict(batch=B,repeats=4,warmup_rounds=1,seconds_and_peak_bytes=records)


def grade(raw, boards, truth, evaluator):
    # The independent verifier first sees labels after all candidates and all
    # learned scores have been fixed. Cache only within one problem.
    flags = {}
    groups = dict(frozen=raw['frozen'])
    groups.update({k:raw[k].transpose(1,0,2) for k in READERS})
    for k,data in groups.items():
        name = '' if k=='frozen' else k+'_'
        exact = (data==truth[:,None]).all(-1)
        flags[name+'exact'] = exact.astype(np.uint8)
        flags[name+'shortest'] = np.zeros_like(exact,np.uint8)
        flags[name+'strict'] = np.zeros_like(exact,np.uint8)
    for i,(x,y) in enumerate(zip(boards,truth)):
        cache = {}
        for k,data in groups.items():
            name = '' if k=='frozen' else k+'_'
            for j,candidate in enumerate(data[i]):
                key = candidate.tobytes()
                if key not in cache:
                    shortest = bool(evaluator.score_maze(x,candidate,y)['shortest_path'])
                    unchanged = ((candidate==x) | ((x==evaluator.EMPTY) & (candidate==evaluator.PATH))).all()
                    cache[key] = shortest, shortest and unchanged
                flags[name+'shortest'][i,j],flags[name+'strict'][i,j] = cache[key]
    return {k:(v.T if '_' in k else v) for k,v in flags.items()}


@torch.no_grad()
def main(data,run,test_job,fit_jobs):
    path = run.parent/test_job
    meta = json.loads((path/'test.json').read_text())
    draw = meta['draw']
    if (draw not in DRAWS or meta['test_sha']!=TEST or meta['train_sha']!=TRAIN
            or meta['job']!=test_job or meta['teacher_sha']!=[CARRY,WEIGHTS]
            or tuple(meta['clock'])!=CLOCK or meta['rows']!=N):
        raise ValueError('Wrong test bank')
    code = start(data,run,draw,True)
    if any(code[k]!=v for k,v in meta['code'].items()):
        raise ValueError('Trace package changed')
    nets,fits = learners(run,fit_jobs,code)
    solver = [solver_for(data,run,k)[0].base for k in (SERIAL,'released')]
    warm = encode(rows(checked(data/'maze/train.csv',TRAIN))[:5*B],'question')
    timing = bench(solver,nets,warm)
    del solver, warm
    boards = column(data,'question')
    data_out = {}
    answers = {'frozen':np.empty((N,20,900),np.uint8)}
    answers.update({k:np.empty((2,N,900),np.uint8) for k in READERS})
    data_out['energy'] = np.empty((N,20),np.float32)
    for k in (*ORDINARY,*READERS):
        data_out[k+'_scores'] = np.empty((2,N,9 if k=='nine' else 10),np.float32)
    begin = timer()
    for i in range(0,N,100):
        name = f'part_{i}.pt'
        part = slice(i,i+100)
        block = torch.load(checked(path/name,meta['hashes'][name]),map_location='cpu',weights_only=True)
        data_out['energy'][part] = block['energy'].numpy()
        answers['frozen'][part] = block['votes'][:,:,-1].numpy()
        for j in range(0,100,B):
            feed = {k:a[j:j+B].cuda() for k,a in block.items() if k!='energy'}
            batch = slice(i+j,i+j+B)
            scores,readouts = decide(boards[batch],feed,nets)
            for dst,source in ((data_out,scores),(answers,readouts)):
                for key,a in source.items():
                    dst[key][:,batch] = a.cpu().numpy()
        if i%500 == 0:
            print('read',i+100,timer()-begin,flush=True)
    elapsed = timer()-begin
    if not all(np.isfinite(s).all() for s in data_out.values()):
        raise FloatingPointError('Nonfinite scores')
    from evaluators import maze_path
    checked(Path(maze_path.__file__),SCORER)
    truth = column(data,'answer').cpu().numpy()
    flags = grade(answers,boards.cpu().numpy(),truth,maze_path)
    out = run/'groups.npz'
    np.savez_compressed(out,**flags,**data_out)
    dump(run,'score.json',dict(job=run.name,draw=draw,test_job=test_job,seeds=SEEDS,rows=N,
        groups_sha=digest(out),test_sha=TEST,train_sha=TRAIN,scorer_sha=SCORER,code=code,
        fits=fits,timing=timing,scoring_seconds=elapsed,test_meta_sha=digest(path/'test.json')))
    print('complete',draw,flush=True)


if __name__ == '__main__':
    data,run,trace,*fits = sys.argv[1:]
    main(Path(data),Path(run),trace,fits)
