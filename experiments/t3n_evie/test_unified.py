import numpy as np
import pytest
import torch
from models.transformer.config import TransformerConfig, smoke_config
from models.transformer.model import AZTransformer, lm_loss
from research.t3n_evie.adapter import FieldOptions
from research.t3n_evie.optimized import FastT3nAZTransformer
from research.t3n_evie.unified import TARGET, T3nSettings, UnifiedEVIE, fit_edges
from vendor.t3n_llm_v010.t3n_llm.fields import Graph


def test_target_meta_count():
    with torch.device('meta'): m=UnifiedEVIE(TARGET)
    assert m.num_parameters()==TARGET.parameter_count()==2492344320


def test_graph_fit():
    x=np.frombuffer(b'hello world '*40,dtype=np.uint8)
    edges=fit_edges(x)
    assert edges and edges==fit_edges(x) and all(a<b for a,b in edges)
    assert max(sum(v in e for e in edges) for v in set(x))<=8


def test_all_fields_reference():
    torch.manual_seed(7)
    cfg=TransformerConfig(context=24,d_model=32,n_layer=2,n_head=4)
    edges=fit_edges(np.frombuffer(b'hello world '*40,dtype=np.uint8))
    reference=FastT3nAZTransformer(cfg,FieldOptions(.05,.05,.05,.05),Graph(257,edges))
    m=UnifiedEVIE(cfg,T3nSettings(tile=4),edges); m.load_state_dict(reference.state_dict())
    ids=torch.randint(0,257,(2,17)); mask=torch.ones_like(ids); mask[0,5]=0
    a=reference(ids,mask); b=m(ids,mask,recompute=True)
    torch.testing.assert_close(a,b,atol=3e-6,rtol=1e-5)
    torch.testing.assert_close(b[:,:7],m(ids[:,:7],mask[:,:7]),atol=3e-6,rtol=1e-5)
    lm_loss(a,ids).backward(); lm_loss(b,ids).backward()
    for p,q in zip(reference.parameters(),m.parameters()):
        assert torch.isfinite(q.grad).all()
        torch.testing.assert_close(p.grad,q.grad,atol=3e-6,rtol=1e-5)


def test_disabled_baseline():
    cfg=smoke_config(); a=AZTransformer(cfg); b=UnifiedEVIE(cfg,T3nSettings(0,0,0,0)); b.load_state_dict(a.state_dict())
    x=torch.randint(0,257,(1,15))
    assert torch.equal(a(x),b(x))


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),reason='BF16 CUDA unavailable')
def test_cuda_commissioning():
    m=UnifiedEVIE(smoke_config()).cuda(); x=torch.randint(0,257,(1,64),device='cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16): l=lm_loss(m(x,recompute=True),x)
    l.backward(); assert torch.isfinite(l) and all(torch.isfinite(p.grad).all() for p in m.parameters())
