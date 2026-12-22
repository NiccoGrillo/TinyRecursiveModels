"""Shared C7 correction. Only the recipient's own prefix reaches the writer."""
import torch

if __package__:
    from . import mix_roll, roles_model
else:
    import mix_roll, roles_model


def pulse(z, delta):
    if delta.shape != z.shape or delta.device != z.device or delta.dtype != torch.float32:
        raise ValueError("latent write must match the recipient")
    return (z.float()+delta).to(z.dtype)


def probabilities(base, z):
    from models.losses import log_stablemax
    return log_stablemax(base.decode(z).double(),-1).float().exp()


@torch.no_grad()
def corrected(ops,base,tokens,draw,writer,lift,gain):
    """Four trajectories. Preserve MIX1's noise draws and 30+12 packing."""
    if base.training or writer.training:
        raise ValueError("expected evaluation weights")
    a=mix_roll.a
    state=mix_roll.begin(ops,base,tokens,draw,1)
    x,z=state.x,state.z
    a.reset(z.device,draw+1)
    history=[]
    for t in range(1,31):
        z=ops.step(base,z,x,mix_roll.noise(z,2,1))
        if t in roles_model.READS:
            history.append(probabilities(base,z))
        if t==roles_model.WRITES[0]:
            field=writer(tokens.repeat(4,1),torch.stack(history,-2))
            delta=gain*(field.float() @ lift)
            z=pulse(z,delta)
    left,right=z.chunk(2)
    dx,dy=delta.chunk(2)
    xx=x[:len(left)]
    for t in range(31,43):
        el,er=mix_roll.noise(left,1,1),mix_roll.noise(right,1,1)
        left=ops.step(base,left,xx,el)
        right=ops.step(base,right,xx,er)
        if t==roles_model.WRITES[1]:
            left,right=pulse(left,dx),pulse(right,dy)
    return a.observe(ops,base,a.State(x,torch.cat((left,right)),4,draw))
