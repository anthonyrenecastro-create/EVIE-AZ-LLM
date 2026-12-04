"""Reproducible CPU microbenchmark: matched inputs, forward and backward."""
import argparse,json,math,statistics,time
import torch
from research.t3n_evie.attractor_fast import tiled_attention
from experiments.t3n_evie.test_attractor_fast import reference
from vendor.t3n_llm_v010.t3n_llm.fields import FieldConfig


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--lengths',nargs='+',type=int,default=[32,64,128,256])
    p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--tile',type=int,default=64)
    a=p.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(123)
    result={'torch':str(torch.__version__),'device':'CPU','threads':a.threads,'batch':1,'heads':4,'head_dim':32,'dtype':'float32','tile':a.tile,'repeats':a.repeats,'rows':[]}
    for n in a.lengths:
        inputs=[torch.randn(1,4,n,32) for _ in range(3)]
        def slow(q,k,v):
            return reference(q@k.transpose(-2,-1)/math.sqrt(32),None,FieldConfig()).softmax(-1)@v
        def fast(q,k,v): return tiled_attention(q,k,v,query_tile=a.tile)
        def measure(fn,backward):
            times=[]
            for i in range(a.repeats+1):
                x=[v.clone().requires_grad_(backward) for v in inputs]
                t=time.perf_counter(); y=fn(*x)
                if backward: y.square().mean().backward()
                elapsed=(time.perf_counter()-t)*1000
                if i: times.append(elapsed)
            return statistics.median(times)
        row={'length':n,'max_abs_output_error':float((slow(*inputs)-fast(*inputs)).abs().max())}
        for backward,label in [(False,'forward'),(True,'forward_backward')]:
            s,f=measure(slow,backward),measure(fast,backward)
            row[label]={'reference_ms':s,'optimized_ms':f,'speedup':s/f}
        result['rows'].append(row)
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
