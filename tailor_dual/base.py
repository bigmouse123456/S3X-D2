import os as _os
from pathlib import Path as _Path
_WORKSPACE = _Path(_os.environ.get('S3X_WORKSPACE', _Path(__file__).resolve().parents[2])).expanduser().resolve()
"""Train the native nonaligned TAILOR U2-RM backbone without evaluating TEST."""
import argparse
from copy import deepcopy
import hashlib
import inspect
import json
import os
from pathlib import Path
import pickle
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent

import native as old
from native import L, DS
P=Path(__file__).resolve().parent
ROOT=P/DS
R=P.parent
RAW=Path(str(_WORKSPACE / 'datasets/CMU-MOSEI/mmsa_bert/Processed/unaligned_50.pkl'))
CSV=Path(str(_WORKSPACE / 'LDDU/dataset/dataset1/label.csv'))
CHECKPOINT=ROOT/'base.pt'
LOCK=ROOT/'LOCK.json'
def save_json(path, result):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def save_torch(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    torch.save(payload, temp)
    temp.replace(path)


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as file:
        for part in iter(lambda: file.read(2**20), b''):
            result.update(part)
    return result.hexdigest()


def ctc_position_loss(logits, text_frames):
    frames, rows, classes = logits.shape[1], logits.shape[0], logits.shape[2]
    assert frames >= text_frames and classes == text_frames + 1
    target = torch.arange(1, text_frames + 1, dtype=torch.int32, device=logits.device).repeat(rows)
    input_lengths = torch.full((rows,), frames, dtype=torch.int32, device=logits.device)
    output_lengths = torch.full((rows,), text_frames, dtype=torch.int32, device=logits.device)
    return F.ctc_loss(logits.float().log_softmax(-1).transpose(0, 1).contiguous(),
                      target, input_lengths, output_lengths,
                      blank=0, reduction='mean', zero_infinity=False)


def native_forward():
    src = inspect.getsource(old.TAILOR.forward)
    from textwrap import dedent
    src = dedent(src)
    begin = src.index('            text_length , audio_length')
    end = src.index('        if self.aligned:', begin)
    src = src[:begin] + (
        '            ctc_loss = ctc_position_loss(v2t_position, text.shape[1]) + '
        'ctc_position_loss(a2t_position, text.shape[1])\n\n'
    ) + src[end:]
    scope = vars(sys.modules[old.TAILOR.__module__]).copy()
    scope['ctc_position_loss'] = ctc_position_loss
    exec(compile(src, 'tailor_native_unaligned_forward', 'exec'), scope)
    return scope['forward']


class TailorUnaligned(old.TAILOR):
    forward = native_forward()

    def get_text_visual_audio_output(self, text, text_mask, visual, visual_mask, audio, audio_mask):
        # Historical LWR extraction calls the encoder directly. The native
        # model forward has already applied CTC before reaching this method.
        if visual.shape[1] != text.shape[1]:
            visual, _ = self.v2t_ctc(visual)
        if audio.shape[1] != text.shape[1]:
            audio, _ = self.a2t_ctc(audio)
        return super().get_text_visual_audio_output(text, text_mask, visual, visual_mask, audio, audio_mask)


def build(device):
    if DS=="utt":
        from src.models.models import DecoderConfig
        original = DecoderConfig.get_config
        def seven(*args,**kwargs):
            c,d=original(*args,**kwargs)
            c.vocab_size=c.max_target_embeddings=L
            return c,d
        DecoderConfig.get_config=staticmethod(seven)
        try:return old.build_tailor(device)
        finally:DecoderConfig.get_config=staticmethod(original)
    from textwrap import dedent
    src = dedent(inspect.getsource(old.build_tailor))
    assert src.count('aligned=True') == 1
    src = src.replace('aligned=True', 'aligned=False')
    scope = vars(old).copy()
    scope['TAILOR'] = TailorUnaligned
    # The upstream TAILOR import for optional warpctc is commented out.
    # This constructor placeholder is never called by the patched loss.
    old.TAILOR.__init__.__globals__['CTCLoss'] = nn.CTCLoss
    exec(compile(src, 'tailor_unaligned_builder', 'exec'), scope)
    return scope['build_tailor'](device)


def val_mask(rows):
    return old.sample_gated_availability(rows, old.U2_CFG, np.random.default_rng(4119), 'cpu')


@torch.no_grad()
def parity_check(model, data, device):
    model.eval()
    ids = torch.arange(L, device=device)
    ones = torch.ones_like(ids)
    generator = torch.Generator().manual_seed(0)
    batch = next(iter(DataLoader(data, batch_size=4, generator=generator)))
    t, tm, v, vm, a, am, y = (x.to(device) for x in batch)
    for name, mode in old.MODE_MASKS.items():
        tx, ax, vx = (x if flag else torch.zeros_like(x) for x, flag in zip((t, a, v), mode.tolist()))
        _, _, native = model(tx, tm, vx, vm, ax, am, ids, ones,
                             groundTruth_labels=y, training=False)
        to, vo, ao = model.get_text_visual_audio_output(
            model.text_norm(tx), tm, model.visual_norm(vx), vm, model.audio_norm(ax), am)
        _, replay = old.tailor_decode_from_unimodal(model, to, vo, ao, tm, vm, am, ids, ones)
        torch.testing.assert_close(native.clamp(1e-6, 1 - 1e-6), replay, rtol=0, atol=2e-6, msg=name)


def train_base(splits, device):
    if CHECKPOINT.is_file() and (ROOT / 'base_training.json').is_file():
        return
    seed, epochs = 1, 20
    old.set_seed(seed)
    model = build(device)
    print('base',DS,sum(p.numel() for p in model.parameters()),flush=True)
    parity_check(model, splits['valid'], device)
    loader = DataLoader(splits['train'], batch_size=64, shuffle=True, drop_last=True,
                        num_workers=0, pin_memory=True)
    opt = old.make_tailor_optimizer(model, total_steps=len(loader) * epochs, lr=5e-5, warmup=.1)
    ids = torch.arange(L, dtype=torch.long, device=device)
    one = torch.ones_like(ids)
    mask = val_mask(len(splits['valid']))
    history, best_ep, best_score = [], 0, -1.
    resume = ROOT / 'checkpoints/u2_working.pt'
    if resume.is_file():
        state = torch.load(resume, weights_only=False, map_location='cpu')
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        history, best_ep, best_score = state['history'], state['best_epoch'], state['best_val']
        torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state(state['cuda_rng'])
        np.random.set_state(state['numpy_rng'])
        random.setstate(state['python_rng'])
    for epoch in range(len(history) + 1, epochs + 1):
        model.train()
        begin = time.monotonic()
        rng = np.random.default_rng(np.random.SeedSequence([4000000 + seed, epoch - 1]))
        losses, mask_hash = [], hashlib.sha256()
        for batch in loader:
            t, tm, v, vm, a, am, y = (x.to(device, non_blocking=True) for x in batch)
            available = old.sample_gated_availability(len(t), old.U2_CFG, rng, 'cpu')
            mask_hash.update(available.numpy().tobytes())
            available = available.to(device)
            t, a, v = (x.masked_fill(~flag[:, None, None], 0.) for x, flag in zip((t, a, v), available.T))
            loss, *_ = model(t, tm, v, vm, a, am, ids, one, groundTruth_labels=y, training=True)
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite TAILOR U2 objective at epoch {epoch}, batch {len(losses)}.')
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            fast_step(opt)
            losses.append(float(loss.detach()))
        ev = old.eval_tailor_split(model, splits['valid'], mask, device)
        score, tav, fix6, mixed = old.compute_unified_val_score(ev, mask.numpy())
        if score > best_score:
            best_ep, best_score = epoch, score
            save_torch(CHECKPOINT, model.state_dict())
        row = dict(epoch=epoch, loss=float(np.mean(losses)), val_score=score, val_tav=tav,
                   val_fix6=fix6, val_mixed_missing=mixed, mask_sha256=mask_hash.hexdigest(),
                   elapsed_seconds=time.monotonic() - begin)
        history.append(row)
        save_torch(resume, dict(model=model.state_dict(), optimizer=opt.state_dict(), history=history,
                                  best_epoch=best_ep, best_val=best_score,
                                  torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                                  numpy_rng=np.random.get_state(), python_rng=random.getstate()))
        print('U2 RM', row, 'best epoch', best_ep, flush=True)
    save_json(ROOT / 'base_training.json', dict(best_epoch=best_ep, best_val=best_score,
             seed=seed, epochs=epochs, best_sha256=digest(CHECKPOINT), history=history,
             native_forward_probe_passed=True, ctc=None if DS=='utt' else dict(audio_input=500, visual_input=500, output=50,
                 coefficient=.5, reduction='mean', loss='PyTorch CTCLoss over all raw positions',
                 dataset_mask='50 downstream steps all valid, same as archived 300-d unaligned loader'),
             unified_val='0.5*MixMiss Mi + 0.4*Fix6 Mi + 0.1*Fix6 Ma'))


def load_model(device):
    model = build(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
    return model.eval().requires_grad_(False)



@torch.no_grad()
def fast_step(opt):
    # BertAdam, no bias correction, global clip 1 has already been applied.
    from src.models.optimization import SCHEDULES
    for g in opt.param_groups:
        ps=[p for p in g['params'] if p.grad is not None]
        gs=[p.grad for p in ps]
        ss=[opt.state[p] for p in ps]
        for s,p in zip(ss,ps):
            if not s:s.update(step=0,next_m=torch.zeros_like(p),next_v=torch.zeros_like(p))
        lr=g['lr']*SCHEDULES[g['schedule']](ss[0]['step']/g['t_total'],g['warmup'])
        m,v=([s[k] for s in ss] for k in ('next_m','next_v'))
        torch._foreach_mul_(m,g['b1'])
        torch._foreach_add_(m,gs,alpha=1-g['b1'])
        torch._foreach_mul_(v,g['b2'])
        torch._foreach_addcmul_(v,gs,gs,value=1-g['b2'])
        den=torch._foreach_sqrt(v)
        torch._foreach_add_(den,g['e'])
        u=torch._foreach_div(m,den)
        if g['weight_decay']:torch._foreach_add_(u,ps,alpha=g['weight_decay'])
        torch._foreach_mul_(u,lr)
        torch._foreach_sub_(ps,u)
        for s in ss:s['step']+=1

def gpu():
    assert torch.cuda.device_count()==1 and str(torch.cuda.get_device_properties(0).uuid)=='121c6939-1f0e-3736-b254-b60d417101b3'
    torch.backends.cuda.matmul.allow_tf32=False
    return torch.device('cuda:0')

def data(splits):
    import csv,ast
    if 'test' in splits:assert LOCK.exists()
    if DS=='mo':
        raw=pickle.load(RAW.open('rb'))
        ref={r['key_id']:r for r in csv.DictReader(CSV.open())}
    result={}
    for split in splits:
        z=np.load(R/f'{DS}_{split}.npz')
        y=z['y']
        if DS=='mo':
            x=raw[split]
            rows=[ref[str(i)] for i in x['id']]
            y2=np.zeros_like(y)
            for j,row in enumerate(rows):
                assert row['mode']==split
                y2[j,np.array(ast.literal_eval(row['tgt'])[1:-1],dtype=int)-4]=1
            assert np.array_equal(y,y2) and np.array_equal(z['g'],[r['video_id'] for r in rows])
            a=[np.nan_to_num(np.asarray(x[k],dtype=np.float32),copy=False,posinf=0,neginf=0) for k in ('text','vision','audio')]
        else:
            a=[z[k][:,None,:].astype('f') for k in 'TVA']
        print(split,[i.shape for i in a],len(set(z['g'])),flush=True)
        mask=torch.ones(a[0].shape[:2],dtype=torch.long)
        result[split]=torch.utils.data.TensorDataset(*[t for i in a for t in (torch.from_numpy(i),mask)],torch.from_numpy(y).float())
    return result

def cache(model,splits,device):
    for split,x in splits.items():
        if split=='test':assert LOCK.exists()
        if (ROOT/f'{split}.pt').exists():continue
        c=old.extract_tailor_lwr(model,x,device)
        if split!='train':
            e=old.eval_tailor_split(model,x,None,device)
            np.savez(ROOT/f'U2_{split}.npz',p=np.stack([e[k] for k in old.FIX6]))
        save_torch(ROOT/f'{split}.pt',c)
        print('cache',split,{k:v.shape for k,v in c.items()})
if __name__=='__main__':
    import fcntl
    guard=(ROOT/'base.pidlock').open('a')
    try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:sys.exit(0)
    if (ROOT/'valid.pt').exists():sys.exit(0)
    assert not LOCK.exists()
    device=gpu()
    splits=data(['train','valid'])
    train_base(splits,device)
    cache(load_model(device),splits,device)
