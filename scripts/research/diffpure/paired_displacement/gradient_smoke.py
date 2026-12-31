"""One real backward pass per model. This does not evaluate adaptive robustness."""
from observe import (ds, model, torch, seed_everything, evaluation_arithmetic,
                     sdpa_kernel, SDPBackend, atomic_json)


def check(dataset,level,device):
    cfg,make,reader,_ = ds.prepare(dataset,device)
    net = model.PairedDDIM(make(level))
    a = ds.development(dataset,cfg)[1][:1].to(device).requires_grad_()
    z = torch.randn_like(a)
    out = net(a,z)
    grad, = torch.autograd.grad(reader(out).square().mean(),a)
    assert grad.isfinite().all() and grad.norm()>0
    with torch.no_grad():
        _,p = model.trace(net.purifier,a,z)
        _,n = model.trace(net.purifier,a,-z)
        replay = model.combine(a,p,n,z,net.sigma)
        torch.testing.assert_close(out,replay,atol=2.e-5,rtol=1.e-4)
    return dict(level=level,grad_norm=float(grad.norm()),replay_max=float((out.detach()-replay).abs().max()))


if __name__=="__main__":
    torch.set_num_threads(3)
    seed_everything(1240)
    with evaluation_arithmetic("strict_fp32"),sdpa_kernel(SDPBackend.MATH):
        results = {k:check(k,l,ds.cp.only_device()) for k,l in [("mstar",180),("cifar10",70)]}
        print(results)
        atomic_json(ds.DOC/"gradient_smoke.json",results)
