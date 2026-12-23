"""Full-field layer statistics and DDIM estimates. No spatial bins or view labels."""
import torch
from torch.nn import functional as F


def moments(h):
    """The descriptors are invariant to permutations of the spatial sites of this map."""
    v = h.flatten(2)
    mean = v.mean(2)
    std = ((v-mean[:,:,None]).square().mean(2)+1e-8).sqrt()
    return torch.cat([mean,std],1)


def responses(base,x):
    m = base.backbone
    h = m.maxpool(m.relu(m.bn1(m.conv1(base.normalize(x)))))
    levels = []
    for layer in (m.layer1,m.layer2,m.layer3,m.layer4):
        h = layer(h)
        levels.append(moments(h))
    return torch.cat(levels,1),m.avgpool(h).flatten(1)


def trajectory(pur,x,noise):
    """Observe predicted clean images without altering the reverse trajectory."""
    if (pur.noise_steps,pur.steps,pur.sampler)!=(180,20,"ddim") or pur.sampling.get("ddim_eta",0)!=0:
        raise ValueError("Expected the pinned DDIM-20 protocol")
    estimates = []
    def observe(pred):
        if len(estimates) in (0,9):
            estimates.append(((pred+1)*.5).clamp(0,1))
        else:
            estimates.append(None)
        return pred
    t = torch.full((len(x),),179,device=x.device,dtype=torch.long)
    noisy = pur.process.q_sample(2*x-1,t,noise=noise)
    z = ((pur._reverse(noisy,denoised_fn=observe)+1)*.5).clamp(0,1)
    if len(estimates)!=20:
        raise ValueError("Missed predicted-clean callbacks")
    return estimates[0],estimates[9],z


def blocks(summary):
    return summary.split((128,256,512,1024),dim=-1)


def vector(summary,indices):
    return torch.cat([F.normalize(blocks(summary)[j],dim=-1) for j in indices],dim=-1)
