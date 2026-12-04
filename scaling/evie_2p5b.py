"""Additive AZ-Transformer scale-up; original model and tokenizer are unchanged."""
import argparse, hashlib, json, math, os, shutil, time
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from models.transformer.config import TransformerConfig, smoke_config
from models.transformer.model import AZTransformer

TARGET = TransformerConfig(context=1024, d_model=3072, n_layer=22, n_head=24)

def digest(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''): h.update(chunk)
    return h.hexdigest()

def forward(m, ids, recompute):
    x = m.drop(m.embed(ids))
    for block in m.blocks:
        x = checkpoint(block, x, use_reentrant=False) if recompute else block(x)
    return F.linear(m.norm_f(x), m.embed.weight)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--val', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=20, help='total optimizer updates, including resume')
    p.add_argument('--accum', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=4321)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--smoke', action='store_true', help='small CPU test only')
    p.add_argument('--confirm-data-rights', action='store_true')
    a = p.parse_args()
    assert a.confirm_data_rights and a.steps > 0 and a.accum > 0 and 0 < a.lr <= .001
    cfg = smoke_config() if a.smoke else TARGET
    device = 'cpu' if a.smoke else 'cuda'
    if not a.smoke:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('BF16-capable CUDA accelerator required')
        free, total = torch.cuda.mem_get_info()
        if free < 70 * 2**30: raise RuntimeError('This pilot requires at least 70 GiB free VRAM; use an 80 GB-class GPU or a separate sharded trainer')
    a.out.mkdir(parents=True, exist_ok=True)
    state, manifest = a.out/'resume.pt', a.out/'resume.json'
    assert a.resume == state.exists() == manifest.exists(), 'Use a fresh directory or explicitly resume a verified checkpoint'
    if not a.smoke and shutil.disk_usage(a.out).free < 35 * 2**30:
        raise RuntimeError('Need at least 35 GiB free for one FP32 model+Adam checkpoint (more if retaining older files)')
    th, vh = digest(a.train), digest(a.val)
    assert th != vh, 'Train and validation corpora must differ'
    train, val = [np.memmap(f, dtype=np.uint8, mode='r') for f in (a.train, a.val)]
    assert min(len(train), len(val)) >= cfg.context
    settings = dict(config=cfg.to_dict(), train_sha256=th, val_sha256=vh, seed=a.seed, accum=a.accum, lr=a.lr, precision='fp32' if a.smoke else 'bf16-autocast', optimizer='AdamW')
    torch.manual_seed(a.seed)
    rng = torch.Generator().manual_seed(a.seed)
    with torch.device(device): m = AZTransformer(cfg)
    assert m.num_parameters() == cfg.parameter_count()
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, fused=not a.smoke)
    start = 0
    if a.resume:
        record = json.loads(manifest.read_text())
        assert digest(state) == record['sha256'], 'Checkpoint integrity failure'
        saved = torch.load(state, map_location='cpu', weights_only=True, mmap=True)
        assert saved['settings'] == settings, 'Resume settings or corpora differ'
        m.load_state_dict(saved['model'], strict=True)
        opt.load_state_dict(saved['optimizer'])
        rng.set_state(saved['rng'])
        start = saved['step']
        del saved
    assert start < a.steps
    def amp(): return nullcontext() if a.smoke else torch.autocast('cuda', dtype=torch.bfloat16)
    def window(data, i):
        return torch.from_numpy(np.array(data[i:i+cfg.context], dtype=np.int64))[None].to(device)
    def loss(x, recompute):
        with amp(): logits = forward(m, x, recompute)
        return F.cross_entropy(logits[:, :-1].float().reshape(-1,cfg.vocab_size), x[:,1:].reshape(-1))
    @torch.no_grad()
    def evaluate():
        m.eval()
        starts = np.linspace(0,len(val)-cfg.context,min(16, max(1,len(val)//cfg.context)),dtype=np.int64)
        result = sum(float(loss(window(val,int(i)),False)) for i in starts)/len(starts)
        m.train()
        return dict(nll=result,bits_per_byte=result/math.log(2),positions=len(starts)*(cfg.context-1))
    initial = evaluate(); print(json.dumps({'parameters':m.num_parameters(),'initial_validation':initial,'start_step':start}),flush=True)
    started=time.perf_counter()
    for step in range(start+1,a.steps+1):
        opt.zero_grad(set_to_none=True); running=0.
        for _ in range(a.accum):
            i=int(torch.randint(len(train)-cfg.context+1,(1,),generator=rng).item())
            l=loss(window(train,i),True)
            if not torch.isfinite(l): raise RuntimeError('Nonfinite loss')
            (l/a.accum).backward(); running+=float(l.detach())/a.accum
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step(); opt.zero_grad(set_to_none=True)
        print(json.dumps({'step':step,'train_loss':running}),flush=True)
    final=evaluate()
    # Store FP32 weights AND Adam state for exact optimizer continuation, not the old limited checkpoint format.
    tmp=a.out/'resume.tmp'
    torch.save({'settings':settings,'step':a.steps,'model':m.state_dict(),'optimizer':opt.state_dict(),'rng':rng.get_state()},tmp)
    sha=digest(tmp); os.replace(tmp,state)
    report={'sha256':sha,'settings':settings,'parameters':m.num_parameters(),'step':a.steps,'initial_validation':initial,'final_validation':final,'updates_this_run':a.steps-start,'predictions_this_run':(a.steps-start)*a.accum*(cfg.context-1),'seconds':time.perf_counter()-started,'device':torch.cuda.get_device_name(0) if not a.smoke else 'CPU smoke only','peak_vram_bytes':torch.cuda.max_memory_allocated() if not a.smoke else None}
    temp_manifest=a.out/'resume.json.tmp'; temp_manifest.write_text(json.dumps(report,indent=2)); os.replace(temp_manifest,manifest)
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
