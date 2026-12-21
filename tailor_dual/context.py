"""Same-mask past-only refinement and the same encoder without its context path."""
from adapter import *
from collections import defaultdict
from base import R, CSV
import csv

def masks():
    return torch.stack([MODE_MASKS[c] for c in (*FIX6,'TAV')]).float().cuda()

def build_neighbors(seq_id, start_t, end_t, arm):
    N = len(seq_id)
    by_seq = defaultdict(list)
    for i, s in enumerate(seq_id):
        by_seq[s].append(i)
    for s in by_seq:
        by_seq[s].sort(key=lambda i: (start_t[i], end_t[i], i))

    K = 2 if arm == 'Clean_Causal' else 4
    nbr_idx = np.zeros((N, K), dtype=np.int64)
    nbr_valid = np.zeros((N, K), dtype=np.float32)

    for s, arr in by_seq.items():
        for p, i in enumerate(arr):
            prevs = [j for j in arr[:p] if end_t[j] <= start_t[i]]
            nexts = [j for j in arr[p + 1:] if start_t[j] >= end_t[i]]
            if arm == 'Clean_Causal':
                slots = [
                    prevs[-2] if len(prevs) >= 2 else -1,
                    prevs[-1] if len(prevs) >= 1 else -1,
                ]
            else:
                slots = [
                    prevs[-2] if len(prevs) >= 2 else -1,
                    prevs[-1] if len(prevs) >= 1 else -1,
                    nexts[0] if len(nexts) >= 1 else -1,
                    nexts[1] if len(nexts) >= 2 else -1,
                ]
            for k, j in enumerate(slots):
                if j >= 0:
                    nbr_idx[i, k] = j
                    nbr_valid[i, k] = 1.0

    return torch.from_numpy(nbr_idx).cuda(), torch.from_numpy(nbr_valid).cuda()


class CleanCtxHead(nn.Module):
    """Pruned minimal architecture: NO attention head, NO meta features, NO aux loss.
    Only: (1) Missing-aware encoder with mask m, (2) Uniform mean over strictly non-overlapping
    identical-mask neighbors, (3) Missing-aware context residual refinement ctx_delta + zero-init gate.
    """
    def __init__(self, y_tr,local=False):
        super().__init__()
        self.mask = masks()
        self.logit = torch.logit(y_tr.mean(0).clamp(1e-4, 1 - 1e-4))
        self.proj = nn.ModuleList([
            nn.Sequential(nn.Dropout(0.3), nn.Linear(L*256, 128), nn.LayerNorm(128), nn.GELU())
            for _ in range(3)
        ])
        self.enc = nn.Sequential(nn.Dropout(0.3), nn.Linear(387, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.25))
        self.u = nn.Linear(128, L)
        self.local=local
        if local:return
        self.ctx_delta = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(128 + L + 4, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, L)
        )
        self.gate = nn.Parameter(torch.zeros(L))

    def encode(self, x_b, c):
        m = self.mask[c]
        f = torch.cat([self.proj[i](x_b[:, i]) * m[:, i:i + 1] for i in range(3)] + [m], dim=1)
        return self.enc(f), m

    def forward(self, X_all, idx, c, nbr_idx, nbr_valid):
        h, m = self.encode(X_all[idx], c)
        s_local = self.u(h) + self.logit
        if self.local:return s_local.sigmoid()

        B, K = nbr_idx.shape
        flat_n = nbr_idx.reshape(-1)
        c_n = c[:, None].expand(B, K).reshape(-1)
        hc, _ = self.encode(X_all[flat_n], c_n)
        sc = (self.u(hc) + self.logit).view(B, K, L)
        hc = hc.view(B, K, 128)

        cnt = nbr_valid.sum(1, keepdim=True)
        has_ctx = (cnt > 0).float()
        w = nbr_valid / cnt.clamp_min(1.0)
        h_ctx = (w.unsqueeze(-1) * hc).sum(1)
        s_ctx = (w.unsqueeze(-1) * sc).sum(1)

        delta = (s_ctx - s_local) + 0.5 * self.ctx_delta(torch.cat([h_ctx, s_ctx, m, has_ctx], dim=-1))
        s = s_local + self.gate[None, :] * has_ctx * delta
        return s.sigmoid()


@torch.no_grad()
def predict(net, X_all, nbr_idx, nbr_valid):
    net.eval()
    N = len(X_all)
    out = []
    for c in range(7):
        ps = []
        for ii in torch.arange(N, device='cuda').split(512):
            cc = torch.full_like(ii, c)
            ps.append(net(X_all, ii, cc, nbr_idx[ii], nbr_valid[ii]))
        out.append(torch.cat(ps))
    return torch.stack(out)


def val_obj(p, y):
    p6 = p[:6].clamp(1e-6, 1 - 1e-6)
    y6 = y.unsqueeze(0).expand_as(p6)
    ii, jj = torch.triu_indices(L, L, offset=1, device=p.device)
    return float((
        F.binary_cross_entropy(p6, y6) +
        F.binary_cross_entropy((p6[:, :, ii] * p6[:, :, jj]).clamp(1e-6, 1 - 1e-6), y6[:, :, ii] * y6[:, :, jj])
    ).item())

def inputs(split,cache,normal=None):
    z=np.load(R/f'{DS}_{split}.npz')
    x=cache['features'].cuda().flatten(2)
    y=cache['labels'].cuda()
    np.testing.assert_array_equal(y.cpu().numpy(),z['y'])
    if normal is None:
        assert split=='train'
        normal=torch.std_mean(x,0)
    sd,mu=normal
    x=((x-mu)/sd.clamp_min(1e-3)).clamp(-6,6)
    assert torch.isfinite(x).all()
    if DS=='utt':
        parts=[uid.split('_') for uid in z['id']]
        g=np.array(['_'.join(p[1:-1]) for p in parts])
        st=np.array([int(p[-1]) for p in parts])
        en=st+1
        assert len(set(zip(g,st)))==len(g)
        assert np.array_equal(z['g'],[k.rsplit('_',1)[0] for k in g])
    else:
        with CSV.open() as stream:
            rows=[r for r in csv.DictReader(stream) if r['mode']==split]
        g=np.array([r['video_id'] for r in rows])
        assert np.array_equal(g,z['g'])
        st,en=[np.array([float(r[k]) for r in rows]) for k in ['start_time','end_time']]
        assert np.all(st<=en)
    ni,nv=build_neighbors(g,st,en,'Clean_Causal')
    i,j=np.where(nv.cpu().numpy()>0)
    p=ni.cpu().numpy()[i,j]
    assert (g[p]==g[i]).all() and (en[p]<=st[i]).all() and (i!=p).all()
    print(split,'edges',len(i),'covered',len(set(i)),'groups',len(set(z['g'])))
    save_json(ROOT/f'neighbors_{split}.json',dict(n=len(y),edges=len(i),covered=len(set(i)),groups=len(set(z['g'])),violations=0))
    return x,y,ni,nv,normal

@torch.no_grad()
def check_mask(net,x,ni,nv):
    net.eval()
    x0=x.clone()
    x0[:,0]=0
    for c in (2,4,5):
        for ii in torch.arange(len(x),device='cuda').split(512):
            cc=torch.full_like(ii,c)
            torch.testing.assert_close(net(x,ii,cc,ni[ii],nv[ii]),net(x0,ii,cc,ni[ii],nv[ii]),atol=0,rtol=0)
    del x0

def run():
    gpu()
    assert not LOCK.exists()
    x,y,ni,nv,normal=inputs('train',getcache('train'))
    v,z,vi,vv,_=inputs('valid',getcache('valid'),normal)
    save_torch(ROOT/'normal.pt',(*normal,y.mean(0)))
    for s in (1,2,3):
        gen=torch.Generator().manual_seed(4080+s)
        sched=torch.stack([torch.stack([torch.randperm(len(y),generator=gen),torch.randint(7,(len(y),),generator=gen)]) for _ in range(20)]).cuda()
        for arm in ['Local','Causal']:
            pt=ROOT/f'{arm}{s}.pt'
            torch.manual_seed(500+s)
            net=CleanCtxHead(y,arm=='Local').cuda()
            opt=torch.optim.AdamW(net.parameters(),lr=7e-4)
            best=1e10
            for ep,m in enumerate(sched):
                net.train()
                for ii,c in m.split(256,dim=1):
                    q=net(x,ii,c,ni[ii],nv[ii])
                    loss=F.binary_cross_entropy(q.clamp(1e-6,1-1e-6),y[ii])
                    opt.zero_grad();loss.backward();opt.step()
                pv=predict(net,v,vi,vv)
                sc=val_obj(pv,z)
                if sc<best:
                    best,chosen=sc,ep+1
                    save_torch(pt,dict(state=net.state_dict(),epoch=chosen,val=sc,arm=arm))
                    np.savez(ROOT/f'{arm}{s}_valid.npz',p=pv[:6].cpu().numpy())
            net.load_state_dict(torch.load(pt,weights_only=True)['state'])
            check_mask(net,v,vi,vv)
            print('context',arm,s,'params',sum(p.numel() for p in net.parameters()),'best',chosen,best,'text probe OK')
if __name__=='__main__':run()
