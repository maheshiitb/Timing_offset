"""
Model_time.py: ECCT with a built-in timing-offset estimator + equaliser (single network).
Interface matches Main_timing_offset.py:
    z_pred, y_eq, aux = model(y, tau_sign=..., tf_prob=...)
    loss, x_pred      = model.loss(z_pred, y_eq, x, aux=aux, tau=tau, w_aux=..., w_tau=...)
x and x_pred are bits in {0,1}.
Based on ECCT: https://arxiv.org/abs/2203.14966
"""
from torch.nn import LayerNorm
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import copy
import logging


def clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


class Encoder(nn.Module):
    def __init__(self, layer, N):
        super(Encoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)
        if N > 1:
            self.norm2 = LayerNorm(layer.size)

    def forward(self, x, mask):
        for idx, layer in enumerate(self.layers, start=1):
            x = layer(x, mask)
            if idx == len(self.layers)//2 and len(self.layers) > 1:
                x = self.norm2(x)
        return self.norm(x)


class SublayerConnection(nn.Module):
    def __init__(self, size, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))


class EncoderLayer(nn.Module):
    def __init__(self, size, self_attn, feed_forward, dropout):
        super(EncoderLayer, self).__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 2)
        self.size = size

    def forward(self, x, mask):
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
        return self.sublayer[1](x, self.feed_forward)


class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0
        self.d_k = d_model // h
        self.h = h
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        nbatches = query.size(0)
        query, key, value = \
            [l(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
             for l, x in zip(self.linears, (query, key, value))]

        x, self.attn = self.attention(query, key, value, mask=mask)

        x = x.transpose(1, 2).contiguous() \
            .view(nbatches, -1, self.h * self.d_k)
        return self.linears[-1](x)

    def attention(self, query, key, value, mask=None):
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) \
            / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask, -1e9)
        p_attn = F.softmax(scores, dim=-1)
        if self.dropout is not None:
            p_attn = self.dropout(p_attn)
        return torch.matmul(p_attn, value), p_attn


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(F.gelu(self.w_1(x))))

############################################################


class ECC_Transformer(nn.Module):
    def __init__(self, args, dropout=0):
        super(ECC_Transformer, self).__init__()
        code = args.code
        c = copy.deepcopy
        attn = MultiHeadedAttention(args.h, args.d_model)
        ff = PositionwiseFeedForward(args.d_model, args.d_model*4, dropout)

        # ---- timing estimator + equaliser ----
        self.K = getattr(args, 'K', 5)                          # equaliser taps per side
        self.tau_comp_max = getattr(args, 'tau_comp_max', 0.5)  # max |tau_hat|
        self.w_eq = getattr(args, 'w_eq', 0.1)                  # MSE(y_eq, s) aux weight (0 disables)
        self.est_conv = nn.Sequential(
            nn.Conv1d(1, 16, 7, padding=3), nn.GELU(),
            nn.Conv1d(16, 16, 7, padding=3), nn.GELU())
        self.est_out = nn.Sequential(
            nn.Linear(16 + 3, 32), nn.GELU(), nn.Linear(32, 2))   # [sign logit, magnitude]
        self.eq_base = nn.Parameter(torch.zeros(2 * self.K + 1))  # learned tap correction
        self.eq_delta = nn.Sequential(
            nn.Linear(1, 32), nn.GELU(), nn.Linear(32, 2 * self.K + 1))
        self.register_buffer('H', code.pc_matrix.float())

        # ---- original ECCT ----
        self.src_embed = torch.nn.Parameter(torch.empty(
            (code.n + code.pc_matrix.size(0), args.d_model)))
        self.decoder = Encoder(EncoderLayer(
            args.d_model, c(attn), c(ff), dropout), args.N_dec)
        self.oned_final_embed = torch.nn.Sequential(
            *[nn.Linear(args.d_model, 1)])
        self.out_fc = nn.Linear(code.n + code.pc_matrix.size(0), code.n)

        self.get_mask(code)
        logging.info(f'Mask:\n {self.src_mask}')

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        # re-zero AFTER the xavier loop so the learned correction starts at 0
        # (equaliser = analytic sinc fractional-delay compensator at init)
        nn.init.zeros_(self.eq_delta[-1].weight)
        nn.init.zeros_(self.eq_delta[-1].bias)

    def equalise(self, y, tau_hat):
        """y: (B,n); tau_hat: (B,1) signed estimate.
        Channel model: y_i = x(i + tau). Ideal compensator: h_m = sinc(-m - tau_hat),
        which is the identity at tau_hat = 0. A learned tap correction is added on top."""
        K = self.K
        ms = torch.arange(-K, K + 1, device=y.device, dtype=y.dtype).view(1, -1)
        h = torch.sinc(-ms - tau_hat)                                    # (B,2K+1)
        h = h + self.eq_base + self.eq_delta(tau_hat / self.tau_comp_max)
        win = F.pad(y, (K, K)).unfold(1, 2 * K + 1, 1)                   # (B,n,2K+1)
        return (win * h.unsqueeze(1)).sum(-1)

    def forward(self, y, tau_sign=None, tf_prob=0.0):
        B, n = y.shape
        # ---- estimate offset (sign logit + magnitude) from the raw frame ----
        raw_syn = torch.remainder((y < 0).float() @ self.H.T, 2)         # raw syndrome
        feats = torch.cat([self.est_conv(y.unsqueeze(1)).mean(-1),
                           raw_syn.mean(-1, keepdim=True),
                           (y ** 2).mean(-1, keepdim=True),
                           y.abs().mean(-1, keepdim=True)], -1)
        est = self.est_out(feats)
        sign_logit = est[:, 0]
        mag = self.tau_comp_max * torch.sigmoid(est[:, 1])
        s = torch.tanh(sign_logit / 2)                                   # soft sign in (-1,1)
        if tau_sign is not None and tf_prob > 0:                         # teacher forcing
            use_true = (torch.rand(B, device=y.device) < tf_prob).float()
            s = use_true * tau_sign.reshape(B).float() + (1 - use_true) * s
        tau_hat = (s * mag).unsqueeze(-1)                                # (B,1)

        # ---- equalise, then standard ECCT on the equalised signal ----
        y_eq = self.equalise(y, tau_hat)
        syndrome = 1 - 2 * torch.remainder((y_eq < 0).float() @ self.H.T, 2)
        emb = torch.cat([y_eq.abs(), syndrome], -1).unsqueeze(-1)
        emb = self.src_embed.unsqueeze(0) * emb
        emb = self.decoder(emb, self.src_mask)
        z_pred = self.out_fc(self.oned_final_embed(emb).squeeze(-1))     # logit: hard decision is wrong
        aux = torch.stack([sign_logit, mag], dim=-1)                     # (B,2)
        return z_pred, y_eq, aux

    def loss(self, z_pred, y_eq, x, aux=None, tau=None, w_aux=1.0, w_tau=0.1):
        """x: transmitted bits {0,1}. Returns (loss, x_pred bits {0,1})."""
        hard = (y_eq < 0).float()
        err = (hard != x).float()                                        # flip target
        loss = F.binary_cross_entropy_with_logits(z_pred, err)
        if self.w_eq > 0:                                                # trains the equaliser directly
            loss = loss + self.w_eq * F.mse_loss(y_eq, 1 - 2 * x)
        if aux is not None and tau is not None:
            tau = tau.reshape(-1)
            nz = tau != 0
            if nz.any():                                                 # direction (skip tau == 0)
                loss = loss + w_aux * F.binary_cross_entropy_with_logits(
                    aux[nz, 0], (tau[nz] > 0).float())
            loss = loss + w_tau * F.mse_loss(aux[:, 1], tau.abs())       # magnitude
        x_pred = torch.remainder(hard + (z_pred > 0).float(), 2)
        return loss, x_pred

    def get_mask(self, code, no_mask=False):
        if no_mask:
            self.src_mask = None
            return

        def build_mask(code):
            mask_size = code.n + code.pc_matrix.size(0)
            mask = torch.eye(mask_size, mask_size)
            for ii in range(code.pc_matrix.size(0)):
                idx = torch.where(code.pc_matrix[ii] > 0)[0]
                for jj in idx:
                    for kk in idx:
                        if jj != kk:
                            mask[jj, kk] += 1
                            mask[kk, jj] += 1
                            mask[code.n + ii, jj] += 1
                            mask[jj, code.n + ii] += 1
            src_mask = ~ (mask > 0).unsqueeze(0).unsqueeze(0)
            return src_mask
        src_mask = build_mask(code)
        mask_size = code.n + code.pc_matrix.size(0)
        a = mask_size ** 2
        logging.info(
            f'Self-Attention Sparsity Ratio={100 * torch.sum((src_mask).int()) / a:0.2f}%, Self-Attention Complexity Ratio={100 * torch.sum((~src_mask).int())//2 / a:0.2f}%')
        self.register_buffer('src_mask', src_mask)


############################################################
if __name__ == '__main__':
    pass