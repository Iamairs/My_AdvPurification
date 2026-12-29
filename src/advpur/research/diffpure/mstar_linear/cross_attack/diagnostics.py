"""Post-hoc diagnostics. Only the global transfer approximations use clean training observations."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .. import first_geometry as fg
from . import response as r


def scale_models(train,labels):
    """Three matched ridge heads. Limit the influence of nearly inactive coordinates."""
    x=train.double()
    if x.ndim!=2 or x.shape[0]!=len(labels) or not x.isfinite().all():
        raise ValueError("Invalid training matrix")
    mean=x.mean(0)
    sigma=x.std(0,unbiased=False)
    pooled=sigma.square().mean().sqrt()
    if pooled<=0:
        raise ValueError("Constant features")
    unit=sigma.clamp_min(1.e-5)
    floored=unit.clamp_min(.05*pooled)
    y=torch.nn.functional.one_hot(labels,10).double()
    y0=y-y.mean(0)
    heads={}
    for name,scale in (("channel",unit),("floor5",floored),("isotropic",pooled.expand_as(unit))):
        divisor=scale*x.size(1)**.5
        z=(x-mean)/divisor
        gram=z@z.T
        gram.diagonal().add_(fg.PENALTY)
        w=(z.T@torch.linalg.solve(gram,y0))/divisor[:,None]
        heads[name]=(w,y.mean(0)-mean@w)
    w,b=heads["channel"]
    rare=unit<floored
    retained=w.masked_fill(rare[:,None],0.)
    heads["suppress_rare"]=(retained,b+mean@(w-retained))
    return dict(heads=heads,rare=int(rare.sum()),width=x.size(1),typical=float(pooled))


def class_contrast(a,b,labels):
    """Mean cross-inner-product of distinct same-class IDs minus that for different classes.

    Excludes *all* paired self-products and cancels any constant feature shift. No supervised fit.
    """
    if (a.ndim!=2 or a.shape!=b.shape or len(a)!=len(labels) or labels.min()<0 or labels.max()>9
            or not torch.isfinite(a).all() or not torch.isfinite(b).all()):
        raise ValueError("Unmatched descriptor pairs")
    counts=labels.bincount(minlength=10)
    if len(counts)!=10 or counts.min()<2 or counts.max()!=counts.min():
        raise ValueError("Need balanced ten-class examples")
    n,m=len(a),int(counts[0])
    x,y=a.double(),b.double()
    x=x-x.mean(0)
    y=y-y.mean(0)
    group=torch.nn.functional.one_hot(labels,10).double().T
    within=((group@x)*(group@y)).sum()
    diagonal=(x*y).sum()
    across=x.sum(0)@y.sum(0)-within
    return float((within-diagonal)/(n*(m-1))-across/(n*(n-m)))


def alignment(features,y):
    if "clean" not in features:
        raise ValueError("Missing clean reference")
    signals={k:class_contrast(v,v,y) for k,v in features.items()}
    cc=signals["clean"]
    if cc<=0:
        raise ValueError("No clean class separation")
    for i,u in enumerate(features):
        for v in list(features)[i:]:
            between=class_contrast(features[u],features[v],y)
            yield dict(left=u,right=v,clean_signal=cc,left_signal=signals[u],right_signal=signals[v],
                       alignment=between,relative=between/cc)


@dataclass
class Approximation:
    """Global affine and shift-equivariant affine predictors fitted to *pre-clip* clean outputs."""
    mean_x:torch.Tensor
    mean_y:torch.Tensor
    scalar:torch.Tensor
    frequency:torch.Tensor

    @classmethod
    def fit(cls,x,y):
        if (x.shape!=y.shape or x.ndim!=4 or x.size(1)!=1 or len(x)<2 or not x.isfinite().all()
                or not y.isfinite().all()):
            raise ValueError("Invalid training images")
        x,y=x.double(),y.double()
        u,v=x.mean(),y.mean()
        a,b=x-u,y-v
        if a.square().sum()<=0:
            raise ValueError("No input variance")
        af,bf=[torch.fft.rfft2(t,norm="ortho") for t in (a,b)]
        coefficient=(af.conj()*bf).sum(0)/af.abs().square().sum(0).clamp_min(1.e-20)
        return cls(u,v,(a*b).sum()/a.square().sum(),coefficient)

    def change(self,delta):
        transformed=torch.fft.rfft2(delta.double(),norm="ortho")*self.frequency
        return torch.fft.irfft2(transformed,s=delta.shape[-2:],norm="ortho").to(delta)

    def predict(self,x):
        a=x.double()-self.mean_x
        return dict(affine=(self.scalar*a+self.mean_y).to(x),
                    stationary=(self.change(a)+self.mean_y).to(x))


def bands(n):
    if n<16:
        raise ValueError("Frequency study requires at least 16 pixels")
    f=torch.fft.fftfreq(n,dtype=torch.double)
    radius=(f[:,None].square()+f[None,:].square()).sqrt()
    edges=[0.,1/16,1/8,1/4,1.]
    return [(lo,hi,(radius>=lo)&(radius<hi)) for lo,hi in zip(edges[:-1],edges[1:],strict=True)]


def spectral(delta,response):
    """Energy-weighted signed finite differences per band, including both Fourier half-planes."""
    if (delta.ndim!=4 or delta.size(1)!=1 or delta.shape!=response.shape
            or delta.size(-1)!=delta.size(-2)):
        raise ValueError("Unpaired square grayscale inputs")
    x,y=[torch.fft.fft2(t[:,0].double(),norm="ortho") for t in (delta,response)]
    signal=x.abs().square().sum(0)
    cross=(x.conj()*y).real.sum(0)
    residual=y.abs().square().sum(0)
    torch.testing.assert_close(cross.sum(),(delta.double()*response).sum(),rtol=1.e-10,atol=1.e-8)
    for low,high,mask in bands(delta.size(-1)):
        energy=signal[mask].sum()
        if energy<=0:
            continue
        yield dict(lower=low,upper=high,share=float(energy/signal.sum()),
                   gain=float(cross[mask].sum()/energy),length_ratio=float((residual[mask].sum()/energy).sqrt()))


def length_match(base,options):
    """Convex contractions on already clipped endpoints preserve the box and all directions."""
    if any(t.shape!=base.shape or t.min()<0 or t.max()>1 for t in (base,*options.values())):
        raise ValueError("Use clipped paired views")
    shifts={name:t.double()-base for name,t in options.items()}
    lengths={name:r.norm(v) for name,v in shifts.items()}
    target=torch.stack(list(lengths.values())).amin(0)
    result={}
    for tag,v in shifts.items():
        image=(base+r.component(v,target/lengths[tag].clamp_min(1.e-15))).to(base).clamp(0,1)
        torch.testing.assert_close(r.norm(image-base),target,rtol=4.e-6,atol=1.e-6)
        result[tag]=image
    return result


def substitute(delta,clean_pre,affected_pre,filtered):
    """Oracle residuals on a *fixed* transformed clean chip. None is a deployable purifier."""
    if not (delta.shape==clean_pre.shape==affected_pre.shape==filtered.shape):
        raise ValueError("Unpaired response")
    observed=affected_pre-clean_pre
    base=clean_pre.clamp(0,1)
    projected=r.component(delta,r.norm(observed)/r.norm(delta).clamp_min(1.e-15))
    swaps={"swap_same":observed.roll(10,0),"swap_different":observed.roll(1,0)}
    result={k:(clean_pre+v).clamp(0,1) for k,v in
            dict(freeze=delta,linear=filtered,positive=projected,negative=-projected,**swaps).items()}
    matched=length_match(base,dict(real=affected_pre.clamp(0,1),positive=result["positive"],
                                   negative=result["negative"],linear=result["linear"]))
    result.update({"equal_"+k:v for k,v in matched.items()})
    return result


def clean_estimate(pur,x,z,actual):
    """Same network time and subtraction strength, varying only the observation SNR."""
    if actual not in (0,60,140,180):
        raise ValueError("Unsupported diagnostic condition")
    high=fg.sigma(pur.process,180)
    low=fg.sigma(pur.process,actual) if actual else 0.
    time=torch.full((len(x),),179,dtype=torch.long,device=x.device)
    state=pur.process.q_sample(2*x-1,time,noise=z*(low/high))
    raw=[]
    def capture(pred):
        raw.append((pred+1)*.5)
        return pred
    pred=pur.process.p_mean_variance(pur.noise_model,state,time,clip_denoised=True,denoised_fn=capture)
    pre,=raw
    torch.testing.assert_close(pre.clamp(0,1),((pred["pred_xstart"]+1)*.5).clamp(0,1),rtol=0,atol=0)
    return pre
