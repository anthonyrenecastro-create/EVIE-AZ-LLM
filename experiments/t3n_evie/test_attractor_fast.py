import math
import pytest
import torch
from models.transformer.config import TransformerConfig
from models.transformer.model import lm_loss
from research.t3n_evie.adapter import T3nAZTransformer,FieldOptions
from research.t3n_evie.attractor_fast import correct_scores,tiled_attention
from research.t3n_evie.optimized import FastT3nAZTransformer,FastGeometricAttractorAttention
from vendor.t3n_llm_v010.t3n_llm.attractor import GeometricAttractorAttention
from vendor.t3n_llm_v010.t3n_llm.fields import Graph,FieldConfig,correction


def reference(scores,mask,config,strength=.1):
    b,h,t,k=scores.shape
    rows=[]
    for j in range(b):
        rr=[]
        for i in range(t):
            idx=torch.arange(i+1,device=scores.device)
            if mask is not None: idx=idx[mask[j,:i+1].bool()]
            z=scores[j,:,i,:].index_select(-1,idx)
            zz=z+strength*correction(9,z-z.mean(-1,keepdim=True),Graph.chain(idx.numel()),config)
            rr.append(torch.full_like(scores[j,:,i,:],-float('inf')).index_copy(-1,idx,zz))
        rows.append(torch.stack(rr,dim=-2))
    return torch.stack(rows)


@pytest.mark.parametrize('dtype',[torch.float64,torch.float32,torch.bfloat16,torch.float16])
@pytest.mark.parametrize('mask_kind',['none','right','holes'])
def test_scores_and_gradients(dtype,mask_kind):
    torch.manual_seed(8)
    x=(torch.randn(2,3,11,11)*2.5).to(dtype).requires_grad_()
    y=x.detach().clone().requires_grad_()
    mask=None
    if mask_kind=='right': mask=torch.tensor([[1]*6+[0]*5,[1]*11])
    if mask_kind=='holes': mask=torch.tensor([[1,0,1,1,0,1,0,0,1,1,0],[1]*11])
    cfg=FieldConfig(step=.07,steps=3,bound=2.5,coeff={'rho':.03})
    a=reference(x,mask,cfg)
    b=correct_scores(y,mask,step=cfg.step,steps=cfg.steps,bound=cfg.bound,coeff=cfg.coeff)
    assert torch.equal(torch.isneginf(a),torch.isneginf(b))
    tol={torch.float64:1e-11,torch.float32:2e-6,torch.bfloat16:.035,torch.float16:.006}[dtype]
    torch.testing.assert_close(a,b,atol=tol,rtol=tol)
    w=torch.randn_like(a)
    (a.masked_fill(~a.isfinite(),0)*w).sum().backward()
    (b.masked_fill(~b.isfinite(),0)*w).sum().backward()
    torch.testing.assert_close(x.grad,y.grad,atol=tol,rtol=tol)
    assert torch.isfinite(y.grad).all()


@pytest.mark.parametrize('n',[1,2,3,17])
@pytest.mark.parametrize('tile',[1,4,64])
def test_tiled_attention(n,tile):
    torch.manual_seed(12)
    q,k,v=[torch.randn(2,2,n,8,dtype=torch.float64,requires_grad=True) for _ in range(3)]
    mask=torch.ones(2,n,dtype=torch.long); mask[0,2::3]=0
    cfg=FieldConfig()
    a=reference(q@k.transpose(-2,-1)/math.sqrt(8),mask,cfg).softmax(-1)
    expected=a@v
    clones=[x.detach().clone().requires_grad_() for x in (q,k,v)]
    got,weights=tiled_attention(*clones,key_padding_mask=mask,query_tile=tile,score_fp32=False,return_attention=True)
    torch.testing.assert_close(got,expected,atol=1e-11,rtol=1e-11)
    torch.testing.assert_close(weights,a,atol=1e-11,rtol=1e-11)
    assert weights.triu(1).count_nonzero()==0
    expected.square().sum().backward(); got.square().sum().backward()
    for x,y in zip((q,k,v),clones): torch.testing.assert_close(x.grad,y.grad,atol=1e-10,rtol=1e-10)


def test_standalone_parity():
    torch.manual_seed(13)
    a=GeometricAttractorAttention(32,4); b=FastGeometricAttractorAttention(32,4); b.query_tile=5
    b.load_state_dict(a.state_dict()); x=torch.randn(2,17,32)
    y,w=a(x,True); z,v=b(x,True)
    torch.testing.assert_close(y,z,atol=2e-6,rtol=1e-5)
    torch.testing.assert_close(w,v,atol=2e-6,rtol=1e-5)


def test_adapter_logits_gradients_and_recompute():
    torch.manual_seed(21)
    cfg=TransformerConfig(context=24,d_model=32,n_layer=2,n_head=4)
    opts=FieldOptions(attractor=.1)
    a=T3nAZTransformer(cfg,opts); b=FastT3nAZTransformer(cfg,opts); b.query_tile=4
    b.load_state_dict(a.state_dict()); assert a.num_parameters()==b.num_parameters()
    ids=torch.randint(0,257,(2,17)); mask=torch.ones_like(ids); mask[0,5]=0
    y=a(ids,mask); z=b(ids,mask,recompute=True)
    torch.testing.assert_close(y,z,atol=2e-6,rtol=1e-5)
    torch.testing.assert_close(z[:,:7],b(ids[:,:7],mask[:,:7]),atol=2e-6,rtol=1e-5)
    altered=ids.clone(); altered[0,5]=(altered[0,5]+1)%257
    torch.testing.assert_close(z[0,6:],b(altered,mask)[0,6:],atol=2e-6,rtol=1e-5)
    lm_loss(y,ids).backward(); lm_loss(z,ids).backward()
    for p,q in zip(a.parameters(),b.parameters()): torch.testing.assert_close(p.grad,q.grad,atol=2e-6,rtol=1e-5)


def test_disabled_and_invalid():
    x=torch.randn(2,2,5,5)
    expected=x.masked_fill(torch.ones(5,5,dtype=torch.bool).triu(1),-float('inf'))
    assert torch.equal(correct_scores(x,strength=0),expected)
    assert torch.equal(correct_scores(x,steps=0),expected)
    with pytest.raises(ValueError): correct_scores(x,torch.zeros(2,5))
    with pytest.raises(ValueError): correct_scores(x,coeff={'wrong':1})


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA not available')
def test_cuda_mixed_precision():
    torch.manual_seed(22)
    q,k,v=[torch.randn(2,4,33,16,device='cuda',dtype=torch.bfloat16,requires_grad=True) for _ in range(3)]
    a=reference((q@k.transpose(-2,-1)).float()/4,None,FieldConfig()).softmax(-1).to(v.dtype)@v
    b=tiled_attention(q,k,v,query_tile=16)
    torch.testing.assert_close(a,b,atol=.025,rtol=.025)
    b.float().square().mean().backward()
    assert all(torch.isfinite(x.grad).all() for x in (q,k,v))
