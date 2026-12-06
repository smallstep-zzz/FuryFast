"""Native-planner-friendly (FuryNo5 TCL rules) variants of the Qwen4 programs: weights stored [in,out] (no transpose),
no einsum/chunk/split/topk/scatter/rsub. Top-k routing is a host step between the two MoE programs.
Only the programs; weights here are bf16 (int8 weight dequant is not accepted by the native planner yet)."""
import torch
import torch.nn.functional as F
bf = torch.bfloat16
HC, DIM, HD, NQ, NKV, ROT, NV, NK, KD, VD, KS, CH = 4, 2048, 256, 16, 2, 64, 32, 16, 128, 128, 4, 8192


def P(w):
    return torch.nn.Parameter(w.contiguous().clone(memory_format=torch.contiguous_format), requires_grad=False)


def hcmix(h, hn, hd, hu, hb):
    """h [1,8192] -> (x [1,2048], inj [1,4] or None); weights hd [8192,256], hu [256,8192], hb [8192,4]"""
    g = h.float().reshape(HC, DIM)
    n = ((g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + 1e-6)).reshape(1, HC * DIM) * (1 + hn.float())).to(bf)
    m = torch.sigmoid(F.silu((n @ hd) / HC) @ hu).reshape(HC, DIM)
    x = (m * n.reshape(HC, DIM)).mean(0, keepdim=True)
    return x, (2 * torch.sigmoid((n @ hb) / HC) if hb is not None else None)


def inject(h, y, inj):
    return h + (y.reshape(1, 1, DIM) * inj.reshape(1, HC, 1)).reshape(1, HC * DIM)


class HCW(torch.nn.Module):
    def __init__(self, hcw):                     # hcw in checkpoint layout [out,in]
        super().__init__()
        self.hn = P(hcw["hn"]); self.hd = P(hcw["hd"].t()); self.hu = P(hcw["hu"].t()); self.hb = P(hcw["hb"].t()) if "hb" in hcw else None


class NLin(HCW):
    """state: cst [3,C] last conv inputs, S [NV,KD,VD]"""
    def __init__(self, W, hcw):
        super().__init__(hcw)
        self.qkv = P(W["qkv"].t()); self.z = P(W["z"].t()); self.o = P(W["o"].t()); self.a = P(W["a"].t()); self.b = P(W["b"].t())
        self.A = P(W["A"].reshape(1, NV)); self.dt = P(W["dt"].reshape(1, NV)); self.cw = P(W["cw"].squeeze(1).t()); self.nw = P(W["nw"].reshape(1, VD))
        sel = torch.zeros(NV, NK); sel[torch.arange(NV), torch.arange(NV) // 2] = 1.0
        self.sel = P(sel.to(bf))

    def forward(self, h, cst, S):
        x, inj = hcmix(h, self.hn, self.hd, self.hu, self.hb)
        xp = torch.cat([cst, x @ self.qkv], 0)                                    # [4,C]
        conv = F.silu(self.cw[0:1] * xp[0:1] + self.cw[1:2] * xp[1:2] + self.cw[2:3] * xp[2:3] + self.cw[3:4] * xp[3:4])   # [1,C]
        q = self.sel @ conv[:, :NK * KD].reshape(NK, KD)                          # [NV,KD]
        k = self.sel @ conv[:, NK * KD:2 * NK * KD].reshape(NK, KD)
        v = conv[:, 2 * NK * KD:].reshape(NV, VD)
        q = q * torch.rsqrt(q.float().pow(2).sum(-1, keepdim=True) + 1e-6).to(bf) * (KD ** -0.5)
        k = k * torch.rsqrt(k.float().pow(2).sum(-1, keepdim=True) + 1e-6).to(bf)
        beta = torch.sigmoid(x @ self.b).reshape(NV, 1)
        g = (-self.A.float().exp() * F.softplus((x @ self.a).float() + self.dt.float())).to(bf).reshape(NV, 1)
        S = S * g.exp().reshape(NV, 1, 1)
        kv = torch.matmul(k.reshape(NV, 1, KD), S).reshape(NV, VD)
        S = S + k.reshape(NV, KD, 1) * ((v - kv) * beta).reshape(NV, 1, VD)
        o = torch.matmul(q.reshape(NV, 1, KD), S).reshape(NV, VD)
        z = (x @ self.z).reshape(NV, VD)
        o = o * torch.rsqrt(o.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(bf) * self.nw
        y = (o * torch.sigmoid(z)).reshape(1, NV * VD) @ self.o
        return inject(h, y, inj), xp[1:4], S


def rope(x, cos, sin):
    r, rest = x[:, :ROT], x[:, ROT:]
    return torch.cat([r * cos + torch.cat([-r[:, ROT // 2:], r[:, :ROT // 2]], -1) * sin, rest], -1)


class NFull(HCW):
    def __init__(self, W, hcw):
        super().__init__(hcw)
        self.q = P(W["q"].t()); self.k = P(W["k"].t()); self.v = P(W["v"].t()); self.o = P(W["o"].t()); self.qn = P(W["qn"].reshape(1, HD)); self.kn = P(W["kn"].reshape(1, HD))

    def forward(self, h, K, V, onehot, keep, mask, cos, sin):
        x, inj = hcmix(h, self.hn, self.hd, self.hu, self.hb)
        qg = (x @ self.q).reshape(NQ, 2 * HD)
        qh, gate = qg[:, :HD], qg[:, HD:]
        nrm = lambda t, w: (t.float() * torch.rsqrt(t.float().pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + w.float())).to(bf)
        qh = rope(nrm(qh, self.qn), cos, sin)
        kn = rope(nrm((x @ self.k).reshape(NKV, HD), self.kn), cos, sin)
        vn = (x @ self.v).reshape(NKV, HD)
        K = K * keep + kn.reshape(NKV, 1, HD) * onehot
        V = V * keep + vn.reshape(NKV, 1, HD) * onehot
        sc = torch.matmul(qh.reshape(NKV, NQ // NKV, HD), K.transpose(1, 2)) * (HD ** -0.5) + mask       # [NKV,8,L]
        o = torch.matmul(torch.softmax(sc.float(), -1).to(bf), V).reshape(1, NQ * HD)
        y = (o * torch.sigmoid(gate.reshape(1, NQ * HD))) @ self.o
        return inject(h, y, inj), K, V


class NRouter(HCW):
    """h -> probs [1,256] (fp32->bf16), x [1,2048], inj [1,4]; top-k is done by the host"""
    def __init__(self, W, hcw):
        super().__init__(hcw)
        self.gate = P(W["gate"].t())

    def forward(self, h):
        x, inj = hcmix(h, self.hn, self.hd, self.hu, self.hb)
        return torch.softmax((x @ self.gate).float(), -1), x, inj


class NExperts(torch.nn.Module):
    """h, x, inj, dense [1,E] -> h'; experts as batched matmuls over all E (dense-masked)"""
    def __init__(self, W):
        super().__init__()
        self.gu = P(W["gu"]); self.dn = P(W["dn"])                                 # [E,2F,H] [E,H,F]
        self.sg = P(W["sg"].t()); self.su = P(W["su"].t()); self.sd = P(W["sd"].t()); self.seg = P(W["seg"].t())

    def forward(self, h, x, inj, dense):
        E = self.gu.shape[0]
        gu = torch.matmul(self.gu, x.reshape(1, DIM, 1).expand(E, DIM, 1)).reshape(E, -1)      # [E,2F]
        F_ = gu.shape[1] // 2
        a = (F.silu(gu[:, :F_]) * gu[:, F_:]).reshape(E, F_, 1)
        o = torch.matmul(self.dn, a).reshape(E, DIM)                                           # [E,H]
        y = dense @ o
        s = (F.silu(x @ self.sg) * (x @ self.su)) @ self.sd
        y = y + torch.sigmoid(x @ self.seg) * s
        return inject(h, y, inj)


class NHead(torch.nn.Module):
    def __init__(self, W):
        super().__init__()
        self.hn = P(W["hn"]); self.hd = P(W["hd"].t()); self.hu = P(W["hu"].t()); self.lm = P(W["lm"].t())

    def forward(self, h):
        x, _ = hcmix(h, self.hn, self.hd, self.hu, None)
        return x @ self.lm


def q8c(w):
    """per-output-channel int8 along the last dim; returns (int8, scale[...,1] bf16)"""
    s = w.float().abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127
    return torch.round(w.float() / s).clamp(-127, 127).to(torch.int8), s.to(bf)


class NExperts8(torch.nn.Module):
    """int8 experts in groups of G (keeps each dequant pointwise inside the planner's 128 MiB working-set limit)"""
    def __init__(self, W, G=4):
        super().__init__()
        E = W["gu"].shape[0]
        self.E, self.G = E, G
        for g in range(E // G):
            sl = slice(g * G, (g + 1) * G)
            q, s = q8c(W["gu"][sl]); self.register_buffer(f"qgu{g}", q.contiguous()); setattr(self, f"sgu{g}", P(s))
            q, s = q8c(W["dn"][sl]); self.register_buffer(f"qdn{g}", q.contiguous()); setattr(self, f"sdn{g}", P(s))
        self.sg = P(W["sg"].t()); self.su = P(W["su"].t()); self.sd = P(W["sd"].t()); self.seg = P(W["seg"].t())

    def forward(self, h, x, inj, dense, tick):
        G = self.G
        y = None
        for g in range(self.E // G):
            gu = torch.matmul(getattr(self, f"qgu{g}").to(bf) * getattr(self, f"sgu{g}"), x.reshape(1, DIM, 1).expand(G, DIM, 1)).reshape(G, -1)
            F_ = gu.shape[1] // 2
            a = (F.silu(gu[:, :F_]) * gu[:, F_:]).reshape(G, F_, 1)
            o = torch.matmul(getattr(self, f"qdn{g}").to(bf) * getattr(self, f"sdn{g}"), a).reshape(G, DIM)
            t = dense[:, g * G:(g + 1) * G] @ o
            y = t if y is None else y + t
        s = (F.silu(x @ self.sg) * (x @ self.su)) @ self.sd
        y = y + torch.sigmoid(x @ self.seg) * s
        # `tick` is a 1-element dummy state: fxbX folds weight-only steps of STATELESS entries at load (int8 dequant would become resident bf16)
        return inject(h, y, inj), tick * 0.5 + 0.25
