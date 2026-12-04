"""Vectorized field-9 causal-chain stencil; optional query tiling.

The original graph implementation remains the reference. No learned weights.
Padding compacts visible keys in their original order, not zero-valued nodes.
"""
import math
import torch
import torch.nn.functional as F

DEFAULT_COEFF = dict(D=.05, eta=.015, rho=.015, alpha=.02)


def prefix_plan(batch, length, device, key_padding_mask=None):
    """Return packed key order (or None) and visible prefix lengths [B,T]."""
    if length < 1:
        raise ValueError('empty sequence')
    if key_padding_mask is None:
        return None, torch.arange(1, length+1, device=device).expand(batch, -1)
    if key_padding_mask.shape != (batch, length):
        raise ValueError('invalid key padding mask shape')
    valid = key_padding_mask.to(device=device, dtype=torch.bool)
    if not bool(valid[:, 0].all()):
        raise ValueError('no visible key; first position must be valid')
    # Stable sort moves invalid keys to the end without changing chain order.
    return (~valid).long().argsort(dim=-1, stable=True), valid.long().cumsum(-1)


def packed_scores(scores, lengths, strength=.1, *, step=.05, steps=2,
                  bound=3., coeff=None):
    """Correct [B,H,Q,K] logits for packed prefixes of lengths [B,Q].

    Graph.chain normalization is 1 for prefixes of length <=2, 2 otherwise.
    Padded/future keys do not contribute to mean, edges or field evolution.
    Half precision evolves in FP32, as in the reference correction.
    """
    if scores.ndim != 4 or lengths.shape != (scores.shape[0], scores.shape[2]):
        raise ValueError('invalid scores or prefix lengths shape')
    if not math.isfinite(strength) or not math.isfinite(step) or step < 0 or not isinstance(steps,int) or steps < 0 or not math.isfinite(bound) or bound <= 0:
        raise ValueError('invalid field settings')
    c = DEFAULT_COEFF.copy()
    if coeff:
        if set(coeff)-set(c) or any(not math.isfinite(v) for v in coeff.values()):
            raise ValueError('invalid field-9 coefficients')
        c.update(coeff)
    n = scores.shape[-1]
    lens = lengths[:, None, :, None]
    visible = torch.arange(n, device=scores.device) < lens
    if not strength or not step or not steps:
        return scores.masked_fill(~visible, -float('inf'))
    # Never sum masked infinities, including when called with pre-masked scores.
    raw = scores.masked_fill(~visible, 0.)
    acc = raw.float() if raw.dtype in (torch.float16, torch.bfloat16) else raw
    mean = (acc.sum(-1, keepdim=True)/lens).to(raw.dtype)
    z0 = (raw-mean).masked_fill(~visible, 0.).clamp(-bound,bound)
    z = z0.float() if z0.dtype in (torch.float16,torch.bfloat16) else z0
    edge = visible[...,1:]
    degree = torch.where(lens > 2, 2, 1).to(z.dtype)
    def lap(x):
        d = (x[...,:-1]-x[...,1:]).masked_fill(~edge,0.)
        return (F.pad(d,(0,1))-F.pad(d,(1,0)))/degree
    for _ in range(steps):
        lx = lap(z)
        rhs = -(c['D']+c['eta'])*lx + c['rho']*z.square() - c['alpha']*lap(lap(lx))
        z = (z+step*rhs).clamp(-bound,bound)
    return (scores+strength*(z.to(z0.dtype)-z0)).masked_fill(~visible,-float('inf'))


def correct_scores(scores, key_padding_mask=None, strength=.1, **field):
    """Correct full square logits, restoring original key order."""
    b,h,t,k = scores.shape
    if t != k:
        raise ValueError('expected square self-attention scores')
    order,lens = prefix_plan(b,t,scores.device,key_padding_mask)
    if order is None:
        return packed_scores(scores,lens,strength,**field)
    idx = order[:,None,None,:].expand(b,h,t,k)
    corrected = packed_scores(scores.gather(-1,idx),lens,strength,**field)
    return torch.empty_like(corrected).scatter(-1,idx,corrected)


def tiled_attention(q,k,v,*,strength=.1,key_padding_mask=None,query_tile=64,
                    dropout=None,score_fp32=True,return_attention=False,**field):
    """Query-tiled attention. Full square logits need not be materialized.

    With autograd, intermediates still accumulate across tiles; use enclosing
    block checkpointing to reduce saved state. No fused CUDA kernel claimed.
    score_fp32 selects EVIE's existing score precision vs upstream's dtype.
    """
    if q.ndim != 4 or q.shape != k.shape or k.shape != v.shape or query_tile < 1:
        raise ValueError('invalid q/k/v shape or tile size')
    b,h,t,d = q.shape
    order,lens = prefix_plan(b,t,q.device,key_padding_mask)
    if order is not None:
        idx = order[:,None,:,None].expand(b,h,t,d)
        k,v = k.gather(-2,idx),v.gather(-2,idx)
    out,weights = [],[]
    for start in range(0,t,query_tile):
        end=min(start+query_tile,t)
        # Packed visible lengths never exceed end; skip guaranteed future keys.
        score = q[:,:,start:end] @ k[:,:,:end].transpose(-2,-1)
        if score_fp32:
            score=score.float()
        score=score/math.sqrt(d)
        score=packed_scores(score,lens[:,start:end],strength,**field)
        a=score.softmax(-1).to(v.dtype)
        if dropout is not None:
            a=dropout(a)
        out.append(a @ v[:,:,:end])
        if return_attention:
            full=F.pad(a,(0,t-end))
            if order is not None:
                idx=order[:,None,None,:].expand(b,h,end-start,t)
                full=torch.empty_like(full).scatter(-1,idx,full)
            weights.append(full)
    result=torch.cat(out,dim=-2)
    return (result,torch.cat(weights,dim=-2)) if return_attention else result
