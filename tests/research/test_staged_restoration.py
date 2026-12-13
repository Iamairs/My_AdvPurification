import torch
from torch import nn

from advpur.research.sar_structure.observation_constraints import certified_bounds
from advpur.research.sar_structure.staged_restoration import (
    ConditionalUNet, MeanCorrectionHead, StagedRestorer, conditions, cosine_alpha_bar,
    decompose, generate_context, make_network_input, masked_noise_loss, masks,
    mixed_pairs, reconstruct, sample_stage,
)


def test_local_decomposition_round_trip_and_channel_contract():
    image=torch.rand(3,1,128,128,dtype=torch.float64)
    mean,details=decompose(image)
    assert mean.shape==(3,1,64,64) and details.shape==(3,3,64,64)
    torch.testing.assert_close(reconstruct(mean,details),image,rtol=0,atol=1e-15)


def test_certified_masks_partition_all_coefficients_and_reverse_groups():
    observed=torch.rand(2,1,16,16)
    cond=conditions(observed,8/255,decompose(observed)[0])
    uncertain,known=masks(cond,'uncertain_then_certain')
    reverse_a,reverse_b=masks(cond,'certain_then_uncertain')
    assert torch.all(uncertain+known==1)
    assert torch.equal(uncertain,reverse_b) and torch.equal(known,reverse_a)
    assert torch.equal(known.bool(),((cond['lower']>0)|(cond['upper']<0)))


def test_magnitude_group_matches_known_count_per_detail_channel():
    observed=torch.rand(2,1,12,12)
    cond=conditions(observed,8/255,decompose(observed)[0])
    known=cond['known']>0
    first,second=masks(cond,'magnitude')
    assert torch.equal(first+second,torch.ones_like(first))
    assert torch.equal(second.flatten(2).sum(-1),known.flatten(2).sum(-1))


def test_masked_diffusion_inputs_and_loss_have_no_inactive_dependence():
    class Recorder(nn.Module):
        def forward(self,x,t,stage):
            assert x.shape[1]==23
            self.seen=x.detach()
            return x[:,:3]*0+1
    model=Recorder()
    observed=torch.rand(2,1,16,16)
    mu,d=decompose(observed);cond=conditions(observed,8/255,mu)
    mask=torch.zeros_like(d);mask[:,:,::2,::2]=1
    x=torch.ones_like(d,requires_grad=True);noise=torch.randn_like(x)
    alpha=cosine_alpha_bar(20,x.device)
    losses,pred=masked_noise_loss(model,x,cond,mask,torch.tensor([1,3]),noise,alpha,0)
    assert losses.shape==(2,) and torch.equal(model.seen[:,3:6][mask.bool()],d[mask.bool()])
    torch.testing.assert_close(model.seen[:,:3][~mask.bool()],torch.zeros_like(model.seen[:,:3][~mask.bool()]))
    (pred*mask).sum().backward()
    assert torch.equal(x.grad[~mask.bool()],torch.zeros_like(x.grad[~mask.bool()]))


def test_two_stage_sampler_uses_generated_first_stage_as_second_context():
    class Constant(nn.Module):
        def __init__(self):super().__init__();self.inputs=[]
        def forward(self,x,t,stage):
            self.inputs.append((stage.detach().clone(),x.detach().clone()))
            return torch.ones_like(x[:,:3])*.1
    observed=torch.rand(1,1,8,8);mu,d=decompose(observed)
    head=MeanCorrectionHead(8)
    model=Constant()
    restorer=StagedRestorer(head,model,steps=3,schedule_steps=20)
    noise={'first':torch.ones(1,3,4,4),'second':torch.full((1,3,4,4),2.)}
    states=restorer(observed,noise,return_states=True)
    assert states['residual_first'].abs().sum()>0
    stage1_inputs=[x for stage,x in model.inputs if stage.item()==1]
    assert stage1_inputs and all(torch.equal(x[:,-3:],states['residual_first']) for x in stage1_inputs)
    assert states['output'].min()>=0 and states['output'].max()<=1


def test_cosine_schedule_and_small_unet_forward_backward():
    alpha=cosine_alpha_bar(32,'cpu')
    assert alpha.shape==(32,) and torch.all(alpha[1:]<alpha[:-1])
    assert alpha[0]>.99 and alpha[-1]<1e-3
    model=ConditionalUNet(channels=(8,16,24),blocks=1)
    image=torch.randn(2,23,8,8,requires_grad=True)
    output=model(image,torch.tensor([0,31]),torch.tensor([0,1]))
    assert output.shape==(2,3,8,8)
    output.square().mean().backward()
    assert image.grad is not None and torch.isfinite(image.grad).all()


def test_boundary_inputs_zero_pairs_and_empty_stage_are_valid():
    clean=torch.stack((torch.zeros(1,8,8),torch.ones(1,8,8)))*1.
    clean=clean.repeat(2,1,1,1)
    observed,zero=mixed_pairs(clean,(clean+.01).clamp(0,1))
    assert zero.sum()==1 and torch.equal(observed[zero],clean[zero])
    cond=conditions(clean,8/255,decompose(clean)[0])
    first,second=masks(cond,'uncertain_then_certain')
    assert torch.all(first==1) and not second.any()
    class Model(nn.Module):
        def forward(self,x,t,stage):return x[:,:3]*0
    losses,_=masked_noise_loss(Model(),first,cond,second,torch.zeros(4,dtype=torch.long),
                              first,cosine_alpha_bar(8,'cpu'),torch.zeros(4,dtype=torch.long))
    assert losses.numel()==0


def test_sampler_keeps_mask_and_context_detached_but_restoration_keeps_input_gradient():
    class Model(nn.Module):
        def forward(self,x,t,stage):return x[:,3:6]*.01
    image=torch.rand(1,1,8,8,requires_grad=True)
    cond=conditions(image,8/255,decompose(image)[0])
    mask=torch.zeros_like(cond['details']);mask[:,:,::2,:]=1
    alpha=cosine_alpha_bar(8,'cpu')
    context=generate_context(Model(),cond,mask,alpha,3)
    assert not context.requires_grad and torch.all(context[mask==0]==0)
    head=MeanCorrectionHead(8)
    for p in head.parameters():nn.init.zeros_(p)
    restorer=StagedRestorer(head,Model(),steps=2,schedule_steps=8)
    field=torch.zeros_like(mask)
    result=restorer(image,{'first':field,'second':field})
    result.sum().backward()
    assert image.grad is not None and torch.isfinite(image.grad).all() and image.grad.abs().sum()>0


def test_sparse_low_snr_ddim_clips_normalized_residual_context():
    class BiasedNoise(nn.Module):
        def forward(self,x,t,stage):return torch.full_like(x[:,:3],10.)
    image=torch.full((2,1,8,8),.5)
    mean,details=decompose(image);cond=conditions(image,8/255,mean)
    mask=torch.ones_like(details)
    residual=sample_stage(BiasedNoise(),cond,mask,None,cosine_alpha_bar(1000,'cpu'),steps=5)
    assert torch.isfinite(residual).all()
    assert residual.abs().max()<=1
