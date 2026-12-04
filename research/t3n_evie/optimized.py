"""Opt-in optimized adapters. Original reference and 2.5B runner untouched."""
from models.transformer.model import apply_rope
from research.t3n_evie.adapter import T3nAZTransformer
from research.t3n_evie.attractor_fast import tiled_attention
from vendor.t3n_llm_v010.t3n_llm.attractor import GeometricAttractorAttention


def field_kwargs(config):
    return dict(step=config.step,steps=config.steps,bound=config.bound,coeff=config.coeff)


class FastT3nAZTransformer(T3nAZTransformer):
    """Drop-in research subclass; retains reference CPU/scale guard."""
    query_tile=64

    def _attention(self, attn, x, key_padding_mask):
        if not self.options.attractor:
            return attn(x,key_padding_mask)
        B,T,D=x.shape; H=self.cfg.n_head; Dh=self.cfg.head_dim
        q,k,v=attn.qkv(x).view(B,T,3,H,Dh).unbind(2)
        q,k,v=[a.transpose(1,2) for a in (q,k,v)]
        q=apply_rope(q,attn.rope_cos[:T],attn.rope_sin[:T])
        k=apply_rope(k,attn.rope_cos[:T],attn.rope_sin[:T])
        y=tiled_attention(q,k,v,strength=self.options.attractor,
                          key_padding_mask=key_padding_mask,query_tile=self.query_tile,
                          dropout=attn.drop,**field_kwargs(self.field_config))
        return attn.out(y.transpose(1,2).contiguous().view(B,T,D))


class FastGeometricAttractorAttention(GeometricAttractorAttention):
    """Drop-in upstream variant, with original parameter names and weights."""
    query_tile=64

    def forward(self,x,return_attention=False):
        b,n,d=x.shape
        if n<1:
            raise ValueError('empty sequence')
        if not self.config.active or not self.strength:
            return super().forward(x,return_attention)
        q,k,v=self.qkv(x).reshape(b,n,3,self.heads,self.dk).permute(2,0,3,1,4).unbind(0)
        result=tiled_attention(q,k,v,strength=self.strength,query_tile=self.query_tile,
                               score_fp32=False,return_attention=return_attention,
                               **field_kwargs(self.config))
        y,a=result if return_attention else (result,None)
        out=self.out(y.transpose(1,2).reshape(b,n,d))
        return (out,a) if return_attention else out
