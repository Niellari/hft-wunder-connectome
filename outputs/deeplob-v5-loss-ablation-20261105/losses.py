import torch

def objective(pred, target, variant):
    mse = (pred-target).square().mean()
    if variant == 'mse':
        return mse
    y = target.clamp(-2,2)
    w = y.abs()
    weight = w.sum(0).clamp_min(1e-8)
    if variant == 'weighted_mse':
        return ((w*(pred-target).square()).sum(0)/weight).mean()
    p = pred.clamp(-2,2)
    yc = y-(w*y).sum(0)/weight
    pc = p-(w*p).sum(0)/weight
    vy = (w*yc.square()).sum(0)/weight
    vp = (w*pc.square()).sum(0)/weight
    cov = (w*yc*pc).sum(0)/weight
    rho = (cov/(vy*vp).clamp_min(1e-8).sqrt()).clamp(-1,1)
    strength = {'mse_corr_0_1':0.1, 'mse_corr_0_5':0.5}[variant]
    return mse + strength*(1-rho).mean()

def selftest():
    p = torch.tensor([[0.,2.],[2.,0.]],requires_grad=True)
    y = torch.tensor([[1.,-1.],[-1.,1.]])
    assert torch.equal(objective(p,y,'mse'), (p-y).square().mean())
    assert torch.equal(objective(p,y,'weighted_mse'), objective(p,y,'mse'))
    q=torch.tensor([[0.,0.],[0.,0.]])
    z=torch.tensor([[1.,1.],[2.,2.]])
    assert torch.allclose(objective(q,z,'weighted_mse'),torch.tensor(3.))
    for variant in ['mse','weighted_mse','mse_corr_0_1','mse_corr_0_5']:
        for target in [y, torch.zeros_like(y), torch.ones_like(y)]:
            for source in [p.detach(),torch.zeros_like(y)]:
                source=source.clone().requires_grad_()
                loss=objective(source,target,variant)
                loss.backward()
                assert torch.isfinite(loss) and torch.isfinite(source.grad).all(), variant
    print('loss self-tests passed',flush=True)
