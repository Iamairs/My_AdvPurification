"""Single-draw deployed readouts sharing one differentiable DDIM endpoint."""
import torch
from torch import nn

from .aspect_discrimination.chain import ddim
from .guidance_response import blend


class Pipeline(nn.Module):
    def __init__(self, response, purifier, controller, calibrated, name):
        super().__init__()
        self.response = response
        self.purifier = purifier
        self.controller = controller
        self.calibrated = calibrated
        self.name = name

    def outputs(self,x,z,names):
        result = {}
        m = self.response
        if "raw" in names:
            result["raw"] = m.base(x)
        if "bank" in names:
            result["bank"] = m.bank(x)
        if "ddim" in names or "calibrated" in names or "hard" in names:
            result["ddim"] = m.base(z)
        if "calibrated" in names or "hard" in names:
            _, scores, _, prior = m.reference(x)
            q = (result["ddim"]/2).softmax(1)
            p = (scores/self.calibrated["temp"]).softmax(1)
            result["calibrated"] = torch.lerp(q,p,self.calibrated["gain"])
            result["hard"] = torch.where((prior>=.5)[:,None],scores,result["ddim"])
        if set(names) & {"continuous","shrink","learned","fusion"}:
            out = m.direction(x,z)
            if "continuous" in names:
                result["continuous"] = m.base(out)
            if "shrink" in names:
                w = m.reference(x)[-1]
                result["shrink"] = m.base(blend(z,out,w))
            if set(names) & {"learned","fusion"}:
                features, logits, scores = m.observe(x,z,out)
                gain = self.controller.gain(features)
                if "learned" in names:
                    result["learned"] = m.base(blend(z,out,gain))
                if "fusion" in names:
                    result["fusion"] = torch.lerp((logits/2).softmax(1),(scores/.075).softmax(1),
                                                  gain[:,None])
        return {k:result[k] for k in names}

    def forward(self,x):
        if self.name=="bank":
            return self.response.bank(x)
        z = ddim(self.purifier,x,torch.randn_like(x))
        return self.outputs(x,z,[self.name])[self.name]
