"""Primary training runner: E.V.I.E. T3n 2.492B, bounded commissioning pilot."""
import argparse, hashlib, json, math, os, shutil, time
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from models.transformer.config import smoke_config
from research.t3n_evie.unified import TARGET, T3nSettings, UnifiedEVIE, fit_edges


def digest(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',type=Path,required=True); p.add_argument('--val',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True); p.add_argument('--steps',type=int,default=20)
    p.add_argument('--accum',type=int,default=8); p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--seed',type=int,default=4321); p.add_argument('--save-every',type=int,default=10)
    p.add_argument('--resume',action='store_true'); p.add_argument('--smoke',action='store_true')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--confirm-data-rights',action='store_true')
    a=p.parse_args()
    if not a.confirm_data_rights or min(a.steps,a.accum,a.save_every)<1 or not 0<a.lr<=.001:
        p.error('confirm data rights and provide valid run settings')
    if not a.smoke and a.device!='cuda': p.error('full model requires GPU; CPU is smoke only')
    if a.device=='cuda':
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('BF16-capable CUDA required')
        if not a.smoke and torch.cuda.mem_get_info()[0]<70*2**30:
            raise RuntimeError('need at least 70 GiB free VRAM; fit not yet certified')
    else: torch.set_num_threads(min(4,torch.get_num_threads()))
    cfg=smoke_config() if a.smoke else TARGET
    fields=T3nSettings()
    a.out.mkdir(parents=True,exist_ok=True)
    pointer=a.out/'latest.json'
    if a.resume!=pointer.exists(): raise RuntimeError('use a fresh output directory or --resume')
    if not a.resume and any(a.out.iterdir()): raise RuntimeError('fresh output directory must be empty')
    if not a.smoke and shutil.disk_usage(a.out).free<35*2**30:
        raise RuntimeError('need 35 GiB free for next checkpoint')
    train_sha,val_sha=digest(a.train),digest(a.val)
    if train_sha==val_sha: raise ValueError('training and validation files must differ')
    train,val=[np.memmap(f,dtype=np.uint8,mode='r') for f in (a.train,a.val)]
    if min(len(train),len(val))<cfg.context: raise ValueError('corpora too short')
    edges=fit_edges(train,cfg.vocab_size)
    source_root=Path(__file__).resolve().parents[1]
    source_paths=['scaling/evie_t3n_2p5b.py','research/t3n_evie/unified.py','research/t3n_evie/attractor_fast.py','models/transformer/model.py','models/transformer/config.py']
    source_hashes={p:digest(source_root/p) for p in source_paths}
    settings=dict(source_hashes=source_hashes,config=cfg.to_dict(),fields=fields.to_dict(),edges=[list(e) for e in edges],
                  train_sha256=train_sha,val_sha256=val_sha,seed=a.seed,accum=a.accum,lr=a.lr,
                  precision='bf16-autocast' if a.device=='cuda' else 'fp32',optimizer='AdamW',
                  architecture='EVIE-T3n-2p5B-v1')
    torch.manual_seed(a.seed); rng=torch.Generator().manual_seed(a.seed)
    with torch.device(a.device): model=UnifiedEVIE(cfg,fields,edges)
    assert model.num_parameters()==cfg.parameter_count()
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,fused=a.device=='cuda')
    start=0
    if a.resume:
        record=json.loads(pointer.read_text()); name=record['file']
        if Path(name).name!=name or not name.startswith('step-') or not name.endswith('.pt'):
            raise ValueError('invalid checkpoint filename')
        path=a.out/name
        if digest(path)!=record['sha256']: raise RuntimeError('checkpoint integrity failure')
        state=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        if state['settings']!=settings: raise RuntimeError('resume settings differ')
        model.load_state_dict(state['model'],strict=True); opt.load_state_dict(state['optimizer'])
        rng.set_state(state['data_rng']); torch.set_rng_state(state['torch_rng'])
        if a.device=='cuda': torch.cuda.set_rng_state(state['cuda_rng'])
        start=state['step']; del state
    if start>=a.steps: raise ValueError('--steps must exceed checkpoint step')
    def amp(): return torch.autocast('cuda',dtype=torch.bfloat16) if a.device=='cuda' else nullcontext()
    def window(data,i): return torch.from_numpy(np.array(data[i:i+cfg.context],dtype=np.int64))[None].to(a.device)
    def loss(x,recompute):
        with amp(): logits=model(x,recompute=recompute)
        return F.cross_entropy(logits[:,:-1].float().reshape(-1,cfg.vocab_size),x[:,1:].reshape(-1))
    @torch.no_grad()
    def evaluate():
        model.eval()
        starts=np.linspace(0,len(val)-cfg.context,min(16,max(1,len(val)//cfg.context)),dtype=np.int64)
        nll=sum(float(loss(window(val,int(i)),False)) for i in starts)/len(starts)
        model.train()
        if not math.isfinite(nll): raise RuntimeError('nonfinite validation loss')
        return dict(nll=nll,bits_per_byte=nll/math.log(2),positions=len(starts)*(cfg.context-1))
    def save(step,metrics):
        # Old checkpoint survives until the new checkpoint and pointer are published.
        if not a.smoke and shutil.disk_usage(a.out).free<35*2**30:
            raise RuntimeError('need 35 GiB free for next checkpoint')
        name=f'step-{step:08d}.pt'; path=a.out/name; tmp=a.out/(name+'.tmp')
        if path.exists(): raise RuntimeError('checkpoint exists; recover or use a fresh output directory')
        torch.save(dict(settings=settings,step=step,model=model.state_dict(),optimizer=opt.state_dict(),
                        data_rng=rng.get_state(),torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state() if a.device=='cuda' else None),tmp)
        h=digest(tmp); os.replace(tmp,path)
        record=dict(file=name,sha256=h,step=step,validation=metrics,parameters=model.num_parameters(),settings=settings)
        previous=json.loads(pointer.read_text())['file'] if pointer.exists() else None
        new=a.out/'latest.json.tmp'; new.write_text(json.dumps(record,indent=2)); os.replace(new,pointer)
        if previous and previous!=name and Path(previous).name==previous and previous.startswith('step-'):
            (a.out/previous).unlink(missing_ok=True)
    initial=evaluate(); print(json.dumps(dict(parameters=model.num_parameters(),initial_validation=initial,step=start)),flush=True)
    began=time.perf_counter(); metrics=initial
    for step in range(start+1,a.steps+1):
        opt.zero_grad(set_to_none=True); running=0.
        for _ in range(a.accum):
            i=int(torch.randint(len(train)-cfg.context+1,(1,),generator=rng).item())
            l=loss(window(train,i),True)
            if not torch.isfinite(l): raise RuntimeError('nonfinite loss')
            (l/a.accum).backward(); running+=float(l.detach())/a.accum
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step(); opt.zero_grad(set_to_none=True)
        print(json.dumps(dict(step=step,train_loss=running)),flush=True)
        if step%a.save_every==0 or step==a.steps:
            metrics=evaluate(); save(step,metrics)
    report=dict(parameters=model.num_parameters(),start_step=start,final_step=a.steps,initial_validation=initial,
                final_validation=metrics,predictions=(a.steps-start)*a.accum*(cfg.context-1),
                seconds=time.perf_counter()-began,device=a.device,peak_vram_bytes=torch.cuda.max_memory_allocated() if a.device=='cuda' else None)
    (a.out/'report.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))

if __name__=='__main__': main()
