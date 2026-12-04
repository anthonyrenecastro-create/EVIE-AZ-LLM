"""Single active EVIE T3n model. Four bounded field residuals, tied weights.
The original AZTransformer remains an archived recovery/control implementation.
"""
from dataclasses import dataclass, asdict
import math
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from models.transformer.config import TransformerConfig
from models.transformer.model import AZTransformer, apply_rope
from research.t3n_evie.attractor_fast import tiled_attention

TARGET = TransformerConfig(context=1024, d_model=3072, n_layer=22, n_head=24)

@dataclass(frozen=True)
class T3nSettings:
    architect: float = .05
    smoother: float = .05
    foundation: float = .05
    attractor: float = .05
    tile: int = 64
    def __post_init__(self):
        if any(not math.isfinite(x) or not 0 <= x <= .1 for x in
               (self.architect, self.smoother, self.foundation, self.attractor)) or self.tile < 1:
            raise ValueError('invalid field strength or tile')
    def to_dict(self): return asdict(self)


def chain_lap(x):
    if x.shape[-1] == 1: return torch.zeros_like(x)
    d = x[..., :-1] - x[..., 1:]
    return (F.pad(d, (0, 1)) - F.pad(d, (1, 0))) / (2 if x.shape[-1] > 2 else 1)


def delta(x, rhs):
    z0 = x.clamp(-3., 3.)
    z = z0
    for _ in range(2): z = (z + .05 * rhs(z)).clamp(-3., 3.)
    return z - z0


def field1(x):
    def rhs(z):
        l = chain_lap(z)
        return -.02*z - .08*l - .025*z.pow(3) - .025*chain_lap(l)
    return delta(x, rhs)


def field4(x):
    def rhs(z):
        l = chain_lap(z)
        return -.04*l - .008*z.pow(5) - .012*chain_lap(l)
    return delta(x, rhs)


def fit_edges(data, vocab_size=257, sample_limit=1048576, neighbors=8):
    """Training-only deterministic local co-occurrence graph; bytes 0..255."""
    import numpy as np
    x = np.asarray(data[:sample_limit], dtype=np.int64)
    counts = np.zeros((vocab_size, vocab_size), dtype=np.int64)
    for offset in (1, 2):
        if len(x) > offset:
            a, b = x[:-offset], x[offset:]
            np.add.at(counts, (np.minimum(a,b), np.maximum(a,b)), 1)
    a, b = np.triu_indices(vocab_size, 1)
    candidates = sorted(((int(counts[i,j]),int(i),int(j)) for i,j in zip(a,b) if counts[i,j]),
                        key=lambda v: (-v[0],v[1],v[2]))
    degree = [0]*vocab_size; edges = []
    for _,i,j in candidates:
        if degree[i] < neighbors and degree[j] < neighbors:
            edges.append((i,j)); degree[i]+=1; degree[j]+=1
    return tuple(sorted(edges))


class UnifiedEVIE(AZTransformer):
    """Accelerator candidate, not GPU-certified. Use bounded pilot before scale."""
    def __init__(self, cfg=TARGET, settings=T3nSettings(), edges=()):
        super().__init__(cfg)
        self.settings = settings
        self.edges = tuple(sorted(set(tuple(sorted(e)) for e in edges)))
        if any(a < 0 or b >= cfg.vocab_size or a == b for a,b in self.edges):
            raise ValueError('invalid vocabulary graph')
        with torch.no_grad():
            if settings.architect:
                pos = torch.arange(cfg.context, dtype=torch.float32)[:, None]
                freq = torch.exp(-math.log(10000.)*torch.arange(0,cfg.d_model,2,dtype=torch.float32)/cfg.d_model)
                phase = pos*freq
                table = torch.stack([phase.sin(),phase.cos()],dim=-1).flatten(-2)
                self.register_buffer('position_delta',field1(table.T).T.contiguous(),persistent=False)
            if settings.foundation:
                degree = [0]*cfg.vocab_size
                for a,b in self.edges: degree[a]+=1; degree[b]+=1
                L = torch.diag(torch.tensor(degree,dtype=torch.float32))
                for a,b in self.edges: L[a,b]=L[b,a]=-1.
                self.register_buffer('vocab_lap', L/max(1,max(degree)),persistent=False)

    def embedding_table(self):
        w = self.embed.weight
        if not self.settings.foundation: return w
        # Prevent BF16 autocast from silently changing the field calculation.
        with torch.autocast(device_type=w.device.type,enabled=False):
            v=w.float(); scale=v.square().mean().add(1e-8).sqrt()
            def rhs(z):
                l=self.vocab_lap @ z
                return -.06*l + .01*z - .025*(self.vocab_lap @ l)
            return w+(self.settings.foundation*scale*delta(v/scale,rhs)).to(w.dtype)

    def _attention(self, attn, x, mask):
        if not self.settings.attractor: return attn(x,mask)
        B,T,D=x.shape; H=self.cfg.n_head; Dh=self.cfg.head_dim
        q,k,v=attn.qkv(x).view(B,T,3,H,Dh).unbind(2)
        q,k,v=[a.transpose(1,2) for a in (q,k,v)]
        q=apply_rope(q,attn.rope_cos[:T],attn.rope_sin[:T])
        k=apply_rope(k,attn.rope_cos[:T],attn.rope_sin[:T])
        y=tiled_attention(q,k,v,strength=self.settings.attractor,key_padding_mask=mask,
                          query_tile=self.settings.tile,dropout=attn.drop)
        return attn.out(y.transpose(1,2).contiguous().view(B,T,D))

    def _block(self, block, x, mask):
        x=x+self._attention(block.attn,block.norm1(x),mask)
        z=block.mlp(block.norm2(x))
        if self.settings.smoother:
            v=z.float(); scale=v.square().mean(-1,keepdim=True).add(1e-6).sqrt()
            z=z+(self.settings.smoother*scale*field4(v/scale)).to(z.dtype)
        return x+z

    def forward(self, ids, key_padding_mask=None, recompute=False):
        if ids.ndim!=2 or not 1<=ids.shape[1]<=self.cfg.context:
            raise ValueError('invalid input shape or context')
        w=self.embedding_table()
        x=F.embedding(ids,w)
        if self.settings.architect: x=x+self.settings.architect*self.position_delta[:ids.shape[1]].to(x.dtype)
        x=self.drop(x)
        for block in self.blocks:
            fn=lambda h,b=block: self._block(b,h,key_padding_mask)
            x=checkpoint(fn,x,use_reentrant=False) if recompute else fn(x)
        return F.linear(self.norm_f(x),w)
