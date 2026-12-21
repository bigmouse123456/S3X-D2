"""TAILOR-specific Minimal adapter from run_tailor_minimal.py.
The original 'M3' in this legacy class name refers to EMA/MI-CL, now grouped with M2.
"""
from native import *
from base import ROOT,save_torch,save_json,val_mask,gpu,load_model,LOCK
class TAILORMemoryBank:
    """Centered complete-modality label-wise memory bank [N, 3, 6, 256] (identical to CARAT/LDDU)."""

    @torch.no_grad()
    def __init__(self, features, labels, device):
        self.device = device
        self.size, _, self.labels, self.dim = features.shape
        self.features = features.to(device=device, dtype=torch.float16)
        self.mu = features.mean(dim=0, keepdim=True).to(device=device, dtype=torch.float32)  # [1, 3, L, D]
        centered = features.to(device=device, dtype=torch.float32) - self.mu
        self.label_keys = F.normalize(centered, dim=-1).half().contiguous()  # [N, 3, L, D]
        self.global_keys = F.normalize(centered.flatten(2), dim=-1).half().contiguous()  # [N, 3, L*D]
        self.base_rate = labels.float().mean(dim=0).to(device)

    @torch.no_grad()
    def retrieve_candidates(self, lwr, available, cand_k=64, mix=0.5, exclude_ids=None):
        B = lwr.shape[0]
        obs = lwr.masked_fill(~available[..., None, None], 0.0)
        q_l = F.normalize(obs - self.mu, dim=-1)
        q_g = F.normalize((obs - self.mu).flatten(2), dim=-1)

        avail_f = available.to(lwr.dtype)
        denom = avail_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        g_sim = lwr.new_zeros((B, self.size))
        l_sim = lwr.new_zeros((B, self.labels, self.size))

        for m in range(3):
            if bool(available[:, m].any()):
                g_sim = g_sim + (q_g[:, m] @ self.global_keys[:, m].float().T).clamp(-1.0, 1.0) * avail_f[:, m:m + 1]
                l_sim = l_sim + torch.einsum('bld,nld->bln', q_l[:, m], self.label_keys[:, m].float()).clamp(-1.0, 1.0) * avail_f[:, m, None, None]
        g_sim = g_sim / denom
        l_sim = l_sim / denom[:, :, None]
        combined = (1.0 - mix) * g_sim[:, None, :] + mix * l_sim
        if exclude_ids is not None:
            row = torch.arange(B, device=lwr.device)
            combined[row, :, exclude_ids.to(lwr.device)] = -torch.inf
        k_eff = min(cand_k, self.size - (1 if exclude_ids is not None else 0))
        return combined.topk(k_eff, dim=-1)


class TAILORM1M2M3(nn.Module):
    """Exact Deep Minimal (M1 retrieval + reranker + Top-16 donor attn, M2 2-level HMG + Ridge cross_base,
    M3 EMA TAV KD + Proj MI-CL) plugged cleanly into frozen TAILOR's label-decoder & cross_classifier."""

    def __init__(self, tailor_model, hidden=256, width=64, labels=L, heads=4, dropout=0.1,
                 cand_k=64, k=16, retrieval_temp=0.08, retrieval_mix=0.5):
        super().__init__()
        self.hidden = hidden
        self.width = width
        self.labels = labels
        self.cand_k = cand_k
        self.k = k
        self.retrieval_temp = retrieval_temp
        self.retrieval_mix = retrieval_mix

        # M1: Learnable residual retrieval reranker (exact Deep Minimal architecture)
        self.ret_proj = nn.ModuleList()
        for _ in range(3):
            net = nn.Sequential(
                nn.LayerNorm(hidden), nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, hidden)
            )
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)
            self.ret_proj.append(net)
        self.ret_mix_logit = nn.Parameter(torch.tensor(0.0))
        self.donor_token_attn = nn.MultiheadAttention(width, heads, dropout=0.0, batch_first=True)
        self.donor_token_norm = nn.LayerNorm(width)

        # M2: Shared semantic + Ridge cross_base + 2-Level Hyper-Modality Graph Attention
        self.semantic = CompactSharedSemantic(hidden, labels, width)
        self.cross_base = nn.ModuleList([nn.Linear(hidden * 3, hidden) for _ in range(3)])

        self.src_embed = nn.Linear(hidden, width)
        self.q_embed = nn.Linear(hidden, width)
        self.donor_embed = nn.Linear(hidden, width)
        self.modality_emb = nn.Parameter(torch.randn(3, width) * 0.02)
        self.donor_mod_emb = nn.Parameter(torch.randn(3, width) * 0.02)
        self.target_emb = nn.Parameter(torch.randn(3, width) * 0.02)
        self.label_emb = nn.Parameter(torch.randn(labels, width) * 0.02)

        self.token_norm = nn.LayerNorm(width)
        self.q1_norm = nn.LayerNorm(width)
        self.first_attn = nn.MultiheadAttention(width, heads, dropout=0.0, batch_first=True)
        self.pair_norm = nn.LayerNorm(width)

        self.es_norm = nn.LayerNorm(width)
        self.second_attn = nn.MultiheadAttention(width, heads, dropout=0.0, batch_first=True)
        self.out_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.ffn_norm = nn.LayerNorm(width)
        self.hmg_outputs = nn.ModuleList([PerLabelLinear(labels, width, hidden, init_std=0.002) for _ in range(3)])

        # M3: Training-only Projection Head for MI-CL
        self.micl_proj = nn.Sequential(
            nn.Linear(hidden * 3, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, 128)
        )

        # TAILOR label-modal fusion head (residual over mean of reconstructed 3-modality label-tokens)
        self.tailor_fusion = nn.Sequential(
            nn.Linear(hidden * 3, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        nn.init.zeros_(self.tailor_fusion[-1].weight)
        nn.init.zeros_(self.tailor_fusion[-1].bias)
        self.tailor_label_attn = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.tailor_label_proj = nn.Linear(hidden, hidden)
        nn.init.zeros_(self.tailor_label_proj.weight)
        nn.init.zeros_(self.tailor_label_proj.bias)
        self.tailor_label_norm = nn.LayerNorm(hidden)

        # Cloned TAILOR downstream classification head (frozen in warmup, fine-tuned in Stage 2)
        self.cross_classifier = deepcopy(tailor_model.cross_classifier)

    def set_stage_trainable(self, stage2_active: bool):
        for p in self.cross_classifier.parameters():
            p.requires_grad_(stage2_active)

    @torch.no_grad()
    def align_cross_base_from_train(self, train_features, ridge=1e-2):
        dev = self.modality_emb.device
        f = train_features.float().cpu()  # [N, 3, L, D]
        rows = f.shape[0] * self.labels
        x_tva = torch.cat((f[:, 0], f[:, 2], f[:, 1]), dim=-1).reshape(rows, self.hidden * 3)
        ones = torch.ones((rows, 1), dtype=f.dtype)
        xb = torch.cat((x_tva, ones), dim=-1)
        reg = ridge * torch.eye(self.hidden * 3 + 1, dtype=f.dtype)
        reg[-1, -1] = 0.0
        xtx = xb.T @ xb / rows + reg
        for m in range(3):
            y = f[:, m].reshape(rows, self.hidden)
            sol = torch.linalg.solve(xtx, xb.T @ y / rows)
            self.cross_base[m].weight.copy_(sol[:-1].T.to(dev))
            self.cross_base[m].bias.copy_(sol[-1].to(dev))

    def _deep_retrieve(self, obs_lwr, available, bank, exclude_ids=None, query_lens=None):
        B, _, L, D = obs_lwr.shape
        cand_sim, cand_idx = bank.retrieve_candidates(
            obs_lwr, available, cand_k=self.cand_k, mix=self.retrieval_mix, exclude_ids=exclude_ids
        )
        C = cand_idx.shape[-1]
        avail_f = available.to(obs_lwr.dtype)
        denom = avail_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        learn_sim = obs_lwr.new_zeros((B, L, C))
        label_idx = torch.arange(L, device=obs_lwr.device)[None, :, None]

        for m in range(3):
            if exclude_ids is not None or bool(available[:, m].any()):
                q_raw = obs_lwr[:, m] - bank.mu[:, m]
                q_emb = F.normalize(q_raw + self.ret_proj[m](q_raw), dim=-1)
                k_raw = bank.features[:, m][cand_idx, label_idx].float() - bank.mu[:, m][:, :, None, :]
                k_emb = F.normalize(k_raw + self.ret_proj[m](k_raw), dim=-1)
                sim_m = torch.einsum('bld,blcd->blc', q_emb, k_emb).clamp(-1.0, 1.0)
                learn_sim = learn_sim + sim_m * avail_f[:, m, None, None]
        learn_sim = learn_sim / denom[:, :, None]
        mix_w = torch.sigmoid(self.ret_mix_logit)
        total_sim = (1.0 - mix_w) * cand_sim + mix_w * learn_sim

        k_eff = min(self.k, C)
        top_sim, sub_idx = total_sim.topk(k_eff, dim=-1)
        top_idx = torch.gather(cand_idx, dim=-1, index=sub_idx)
        w = F.softmax(top_sim / self.retrieval_temp, dim=-1)

        f_t = bank.features.permute(0, 2, 1, 3)  # [N, L, 3, D]
        top_blkm = f_t[top_idx, label_idx].float()
        donor_mean = torch.einsum('blk,blkmd->bmld', w, top_blkm)
        top16 = top_blkm.permute(0, 3, 1, 2, 4).contiguous()  # [B, 3, L, K, D]
        return donor_mean, top16

    def forward(self, lwr, available, bank, exclude_ids=None, return_details=False, query_lens=None):
        obs = lwr.detach().masked_fill(~available[..., None, None], 0.0)
        donor_mean, top16 = self._deep_retrieve(obs, available, bank, exclude_ids=exclude_ids, query_lens=query_lens)
        shared = self.semantic(obs, available)

        vis_tokens = self.token_norm(
            self.src_embed(obs) + self.modality_emb[None, :, None] + self.label_emb[None, None]
        )
        B, L = lwr.shape[0], self.labels
        K = top16.shape[3]
        bases, r_list = [], []
        for m in range(3):
            is_vis = available[:, m]
            base_m = torch.where(is_vis[:, None, None], obs[:, m], donor_mean[:, m])
            bases.append(base_m)

            q1 = self.q1_norm(self.q_embed(base_m) + self.target_emb[None, m:m + 1] + self.label_emb[None])
            pair_tokens, pair_valid = [], []
            for s in range(3):
                kv_s = vis_tokens[:, s]
                attn_s, _ = self.first_attn(q1, kv_s, kv_s, need_weights=False)
                pair_tokens.append(self.pair_norm(q1 + attn_s))
                pair_valid.append(available[:, s])

            kv_tok = self.donor_token_norm(
                self.donor_embed(top16[:, m])
                + self.donor_mod_emb[None, m:m + 1, None, :]
                + self.label_emb[None, :, None, :]
            )
            attn_d, _ = self.donor_token_attn(
                q1.reshape(B * L, 1, self.width), kv_tok.reshape(B * L, K, self.width),
                kv_tok.reshape(B * L, K, self.width), need_weights=False
            )
            pair_tokens.append(self.pair_norm(q1 + attn_d.reshape(B, L, self.width)))
            pair_valid.append(torch.ones_like(is_vis))

            evidence = torch.stack(pair_tokens, dim=1).flatten(1, 2)
            pad_mask_2 = (~torch.stack(pair_valid, dim=1)[:, :, None]).expand(-1, -1, L).flatten(1)
            q2 = self.es_norm(shared + self.target_emb[None, m:m + 1] + self.label_emb[None])
            gathered, _ = self.second_attn(q2, evidence, evidence, key_padding_mask=pad_mask_2, need_weights=False)
            r_m = self.out_norm(q2 + gathered)
            r_m = self.ffn_norm(r_m + self.ffn(r_m))
            r_list.append(r_m)

        base_tva = torch.cat((bases[0], bases[2], bases[1]), dim=-1)
        recon_list = [
            torch.where(
                available[:, m, None, None],
                obs[:, m] + self.hmg_outputs[m](r_list[m]),
                self.cross_base[m](base_tva) + self.hmg_outputs[m](r_list[m]),
            )
            for m in range(3)
        ]
        recon_lwr = torch.stack(recon_list, dim=1)  # [B, 3, L, D]

        # Fuse reconstructed 3-modality label-tokens -> TAILOR cross_classifier
        cat_tav = torch.cat((recon_lwr[:, 0], recon_lwr[:, 1], recon_lwr[:, 2]), dim=-1)  # [B, 6, 768]
        fused = recon_lwr.mean(dim=1) + self.tailor_fusion(cat_tav)
        attn_l, _ = self.tailor_label_attn(fused, fused, fused, need_weights=False)
        fused_dec = self.tailor_label_norm(fused + self.tailor_label_proj(attn_l))
        # Use cross_classifier.dense directly for exact logits (matches EmotionClassifier at eval)
        logits = self.cross_classifier.dense(fused_dec).view(B, L)
        final_prob = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
        if not return_details:
            return final_prob

        return dict(
            final=final_prob,
            recon=recon_lwr,
            fused_dec=fused_dec,
            logits=logits,
            micl_z=self.micl_proj(cat_tav),
        )


@torch.no_grad()
def eval_tailor_minimal(net, cache, bank, mixed_mask, device):
    net.eval()
    n = len(cache['labels'])
    res = {}
    for c in CONDS:
        flag = MODE_MASKS[c].to(device)
        preds = []
        for ids in torch.arange(n).split(256):
            m = flag[None].expand(len(ids), -1)
            lwr = torch.where(m[..., None, None], cache['features'][ids].to(device), cache['zero'][ids].to(device))
            lens = cache['lengths'][ids] if 'lengths' in cache else None
            preds.append(net(lwr, m, bank, query_lens=lens).cpu().numpy())
        res[c] = np.concatenate(preds, axis=0)
    if mixed_mask is not None:
        preds_m = []
        for ids in torch.arange(n).split(256):
            m = mixed_mask[ids].to(device)
            lwr = torch.where(m[..., None, None], cache['features'][ids].to(device), cache['zero'][ids].to(device))
            lens = cache['lengths'][ids] if 'lengths' in cache else None
            preds_m.append(net(lwr, m, bank, query_lens=lens).cpu().numpy())
        res['mixed'] = np.concatenate(preds_m, axis=0)
    res['labels'] = cache['labels'].numpy().astype(np.float32)
    return res


class OrigBank(TAILORMemoryBank):
    def __init__(self, train, device):
        super().__init__(train['features'], train['labels'], device)
        self.label_keys = self.label_keys.float()
        self.global_keys = self.global_keys.float()
        self.shortlist = None

    @torch.no_grad()
    def cache_train(self, train):
        original = super().retrieve_candidates
        codes = torch.tensor([1, 2, 4], device=self.device)
        shape = (8, self.size, L, 64)
        scores = torch.empty(shape, device=self.device)
        donors = torch.empty(shape, device=self.device, dtype=torch.int32)
        features = train['features']
        for code in range(1, 8):
            mask = ((code & codes) != 0)[None]
            for ids in torch.arange(self.size).split(64):
                value, order = original(features[ids].to(self.device), mask.expand(len(ids), -1),
                                        exclude_ids=ids)
                scores[code, ids] = value
                donors[code, ids] = order.int()
        rng = torch.Generator().manual_seed(418)
        matches, worst_error = 0, 0.
        for ids in torch.randperm(self.size, generator=rng)[:512].split(64):
            patterns = torch.randint(1, 8, (len(ids),), generator=rng).to(self.device)
            mask = (patterns[:, None] & codes) != 0
            val, idx = original(features[ids].to(self.device), mask, exclude_ids=ids)
            cached = donors[patterns, ids]
            worst_error = max(worst_error, float((val - scores[patterns, ids]).abs().max()))
            matches += int((cached.sort(-1).values == idx.sort(-1).values).all(dim=(1, 2)).sum())
            assert not (cached == ids.to(self.device)[:, None, None]).any()
        enabled = matches == 512 and worst_error < 1e-6
        save_json(ROOT / 'orig_train_shortlist_audit.json', dict(enabled=enabled, sampled=512,
                  equal_candidate_sets=matches, max_score_error=worst_error))
        assert enabled
        if enabled:
            self.shortlist = scores, donors, codes

    def retrieve_candidates(self, lwr, available, cand_k=64, mix=.5, exclude_ids=None):
        if self.shortlist is not None and exclude_ids is not None and cand_k == 64 and mix == .5:
            scores, donors, flags = self.shortlist
            mask_code = (available.long() * flags).sum(1)
            rows = exclude_ids.to(self.device)
            return scores[mask_code, rows], donors[mask_code, rows].long()
        return super().retrieve_candidates(lwr, available, cand_k, mix, exclude_ids)

def getcache(split):
    if split=='test':assert LOCK.is_file()
    return torch.load(ROOT/f'{split}.pt',weights_only=True,map_location='cpu',mmap=True)

@torch.no_grad()
def knn(train,other,bank):
    # Original centered 16-neighbor voting (plug_posthoc_check run_check.py).
    labels=train['labels'].cuda()
    out=[]
    for c in FIX6:
        part=[]
        for q in other['features'].split(256):
            m=MODE_MASKS[c].cuda()[None].expand(len(q),-1)
            score,index=bank.retrieve_candidates(q.cuda(),m,cand_k=16)
            y=labels[index,torch.arange(L,device='cuda')[None,:,None]]
            part.append(((score/.08).softmax(-1)*y).sum(-1))
        out.append((torch.cat(part)+.25*bank.base_rate)/1.25)
    return torch.stack(out).cpu().numpy()

def save_probs(net,other,bank,s,split):
    out=eval_tailor_minimal(net,other,bank,None,bank.device)
    p=np.stack([out[k] for k in FIX6])
    assert np.isfinite(p).all()
    np.savez(ROOT/f'M12{s}_{split}.npz',p=p)

def train(seed,model,train,valid,bank):
    """Static shape equivalent of TAILOR Minimal losses for CUDA graph replay.
    For the teacher, complete rows get zero KD and no MI-CL contribution.
    """
    set_seed(seed)
    net=TAILORM1M2M3(model).cuda()
    net.align_cross_base_from_train(train['features'])
    groups=[[],[],[]]
    for name,p in net.named_parameters():
        groups[2 if name.startswith('cross_classifier.') else int(name.startswith('cross_base.'))].append(p)
    print(seed,'adapter params',sum(p.numel() for p in net.parameters()))
    rates=[torch.zeros((),device='cuda') for _ in groups]
    opt=torch.optim.AdamW([dict(params=g,lr=lr,weight_decay=wd) for g,lr,wd in zip(groups,rates,[1e-4,1e-4,1e-5])],fused=True,capturable=True)
    gen=torch.Generator().manual_seed(seed)
    teacher=None
    best=-1
    mm=val_mask(len(valid['labels']))
    batch=64
    ids=torch.zeros(batch,dtype=torch.long,device='cuda')
    mask=torch.ones((batch,3),dtype=torch.bool,device='cuda')
    a,y,dec=[train[k].cuda() for k in ('features','labels','full_dec')]
    tls=list(net.parameters())
    def step():
        opt.zero_grad(set_to_none=True)
        X=a[ids]
        o=net(X,mask,bank,exclude_ids=ids,return_details=True)
        loss=F.binary_cross_entropy_with_logits(o['logits'],y[ids])
        missing=~mask
        dist=(o['recon']-X).square().mean((-1,-2))
        cos=1-F.cosine_similarity(o['recon'],X,dim=-1).mean(-1)
        loss=loss+((dist+.15*cos)*missing).sum()/missing.sum().clamp_min(1)+.5*(dist*mask).sum()/mask.sum()+.25*F.mse_loss(o['fused_dec'],dec[ids])
        miss=missing.any(1)
        with torch.no_grad():
            t=(net if teacher is None else teacher)(X,torch.ones_like(mask),bank,exclude_ids=ids,return_details=True)
        kd=F.binary_cross_entropy_with_logits(o['logits']/2,(t['logits']/2).sigmoid().clamp(1e-5,1-1e-5),reduction='none').mean(-1)
        loss=loss+.8*(kd*miss).sum()/miss.sum().clamp_min(1)
        if teacher is not None:
            u,v=[F.normalize(z['micl_z'].flatten(1),dim=-1) for z in [o,t]]
            sim=(u@v.T/.2).masked_fill(~miss[None],-1e4)
            loss=loss+.05*(F.cross_entropy(sim,torch.arange(batch,device='cuda'),reduction='none')*miss).sum()/miss.sum().clamp_min(1)
        loss.backward()
        nn.utils.clip_grad_norm_(tls,2.)
        opt.step()
        if teacher is not None:
            with torch.no_grad():
                torch._foreach_mul_(tps,.99)
                torch._foreach_add_(tps,tls,alpha=.01)
        return loss.detach()
    history=[]
    for ep in range(1,19):
        start=time.monotonic()
        if ep==3:
            teacher=deepcopy(net).eval().requires_grad_(False)
            tps=list(teacher.parameters())
        net.set_stage_trainable(ep>2)
        net.train()
        cosine=.5*(1+math.cos(math.pi*max(ep-3,0)/15))
        lr=1.5e-5+1.35e-4*cosine
        for rate,value in zip(rates,[lr,.5*lr,0 if ep<=2 else 2e-6+1.8e-5*cosine]):rate.fill_(value)
        rng=np.random.default_rng(np.random.SeedSequence([2000000+seed,ep-1]))
        batches=torch.randperm(len(y),generator=gen)[:len(y)//batch*batch].view(-1,batch).cuda()
        masks_all=torch.stack([sample_gated_availability(batch,U2_CFG,rng,'cpu') for _ in batches]).cuda()
        losses=torch.empty(len(batches),device='cuda')
        if ep in (1,3): graph=None
        for i in range(len(batches)):
            ids.copy_(batches[i]);mask.copy_(masks_all[i])
            if graph is None and i<5:
                loss=step()
            else:
                if graph is None:
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                        loss=step()
                graph.replay()
            losses[i]=loss
        mean_loss=losses.mean().item()
        assert np.isfinite(mean_loss)
        va=eval_tailor_minimal(net,valid,bank,mm,bank.device)
        score,tav,mi,mix=compute_unified_val_score(va,mm.numpy())
        if score>best:
            best=score;best_ep=ep
            save_torch(ROOT/f'M12{seed}.pt',net.state_dict())
        history.append(dict(epoch=ep,loss=mean_loss,val_score=score,fix6=mi))
        print(seed,ep,'loss %.5f val %.5f Mi %.5f best %d seconds %.1f'%(mean_loss,score,mi,best_ep,time.monotonic()-start),flush=True)
    net.load_state_dict(torch.load(ROOT/f'M12{seed}.pt',weights_only=True))
    save_probs(net,valid,bank,seed,'valid')
    save_json(ROOT/f'adapter{seed}.json',dict(best=best_ep,history=history))

def run():
    assert not LOCK.exists()
    device=gpu()
    model=load_model(device)
    tr=getcache('train')
    va=getcache('valid')
    bank=OrigBank(tr,device)
    bank.cache_train(tr)
    np.savez(ROOT/'knn_valid.npz',p=knn(tr,va,bank))
    for s in (1,2,3):
        if not (ROOT/f'adapter{s}.json').exists():train(s,model,tr,va,bank)
    print('adapters complete',DS)
if __name__=='__main__':
    gpu()
    with torch.cuda.stream(torch.cuda.Stream()):run()
