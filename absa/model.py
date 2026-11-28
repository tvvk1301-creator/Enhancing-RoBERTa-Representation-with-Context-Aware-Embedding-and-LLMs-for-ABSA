"""RoBERTa-large + frozen-LLaMA hybrid ABSA model (Sec. 3 of the paper).

Equations implemented
  (1)-(2) token encoding and aspect-masked mean pooling         -> h_A
  (4)     cross-attention, query = h_A, keys/values = H          -> h_cross
  Sec3.2  self-attention refinement over the sequence            -> H', h_global
  (5)-(6) distance-decayed local pooling w_i = exp(-d_i / tau)   -> h_local
  (7)     sigmoid gate over {local, global, cross}               -> h_f
  (8)     h_hybrid = h_f + sigmoid(alpha) * W_L h_L              (h_L: frozen LLaMA vector)
  (9)     RMSNorm -> gated (GLU) head -> dropout -> linear -> softmax
  (3)     focal loss (see FocalLoss)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, RobertaConfig, RobertaModel


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps, self.w = eps, nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


class FocalLoss(nn.Module):
    """L = -alpha_t (1 - p_t)^gamma log p_t, mean over batch."""

    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("alpha", alpha if alpha is not None else torch.empty(0))

    def forward(self, logits, target):
        logp = F.log_softmax(logits.float(), -1).gather(1, target[:, None]).squeeze(1)
        pt = logp.exp()
        loss = -((1 - pt) ** self.gamma) * logp
        if self.alpha.numel():
            loss = loss * self.alpha[target]
        return loss.mean()


def masked_mean(x, mask):
    m = mask.unsqueeze(-1).to(x.dtype)
    return (x * m).sum(1) / m.sum(1).clamp(min=1.0)


class HybridABSA(nn.Module):
    def __init__(self, cfg, n_classes=3):
        super().__init__()
        mc = cfg["model"]
        self.mc = mc
        if mc.get("tiny"):                                   # CPU smoke test only
            self.encoder = RobertaModel(RobertaConfig(
                vocab_size=50265, hidden_size=32, num_hidden_layers=2,
                num_attention_heads=2, intermediate_size=64, max_position_embeddings=258))
        else:
            self.encoder = AutoModel.from_pretrained(mc["encoder"], add_pooling_layer=False)
        d = self.encoder.config.hidden_size
        self.d = d
        heads = 2 if mc.get("tiny") else mc["heads"]
        self.tau = mc["tau"]
        if mc.get("variant", "full") == "full":   # baselines do not create (and so do not count) these layers
            self.cross = nn.MultiheadAttention(d, heads, dropout=mc["dropout"], batch_first=True)
            self.self_attn = nn.MultiheadAttention(d, heads, dropout=mc["dropout"], batch_first=True)
            self.self_norm = nn.LayerNorm(d)
            self.gate = nn.Linear(4 * d, 3)                  # g1 (local), g2 (global), g3 (cross)
        if mc["use_llama"]:
            self.llama_proj = nn.Linear(cfg["llama"]["dim"], d)
            self.alpha = nn.Parameter(torch.zeros(1))
        self.norm = RMSNorm(d)
        self.glu = nn.Linear(d, 2 * d)
        self.drop = nn.Dropout(mc["dropout"])
        self.out = nn.Linear(d, n_classes)

    @staticmethod
    def _aspect_distance(aspect_mask):
        """d_i = 0 inside the aspect span, else token distance to the nearest aspect token."""
        L = aspect_mask.size(1)
        pos = torch.arange(L, device=aspect_mask.device)
        dist = (pos[None, :, None] - pos[None, None, :]).abs().float()      # (1, L, L)
        dist = dist.masked_fill(aspect_mask[:, None, :] == 0, 1e4)           # (B, L, L)
        return dist.min(-1).values                                           # (B, L)

    def forward(self, input_ids, attention_mask, aspect_mask, llama=None, **_):
        mc = self.mc
        variant = mc.get("variant", "full")
        H = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        pad = attention_mask == 0
        hA = masked_mean(H, aspect_mask)                                      # Eq. 2
        if variant == "roberta_only":      # matched baseline: aspect pooling -> same head
            return self._head(hA)
        if variant == "simple_fusion":     # matched baseline: no attention views, no gate
            hf = hA
            if mc["use_llama"]:
                hf = hf + torch.sigmoid(self.alpha) * self.llama_proj(llama)
            return self._head(hf)

        if mc["use_cross"]:                                                   # Eq. 4
            h_cross = self.cross(hA[:, None], H, H, key_padding_mask=pad)[0].squeeze(1)
        else:
            h_cross = torch.zeros_like(hA)

        if mc["use_self_attn"]:                                               # Sec. 3.2
            Hp = self.self_norm(H + self.self_attn(H, H, H, key_padding_mask=pad)[0])
        else:
            Hp = H
        h_global = masked_mean(Hp, attention_mask)

        if mc["use_local"]:                                                   # Eqs. 5-6
            w = torch.exp(-self._aspect_distance(aspect_mask) / self.tau) * attention_mask
            h_local = (w.unsqueeze(-1) * Hp).sum(1) / w.sum(1, keepdim=True).clamp(min=1e-6)
        else:
            h_local = torch.zeros_like(hA)

        if mc.get("use_gate", True):       # Eq. 7, input-dependent gates
            g = torch.sigmoid(self.gate(torch.cat([hA, h_local, h_global, h_cross], -1)))
        else:                              # gate ablation: fixed equal weights
            g = torch.full((hA.size(0), 3), 1.0 / 3, device=hA.device, dtype=hA.dtype)
        hf = g[:, 0:1] * h_local + g[:, 1:2] * h_global + g[:, 2:3] * h_cross

        if mc["use_llama"]:                                                   # Eq. 8
            hf = hf + torch.sigmoid(self.alpha) * self.llama_proj(llama)

        return self._head(hf)

    def _head(self, hf):
        x = self.norm(hf)                                                     # Eq. 9
        x = F.glu(self.glu(x), dim=-1)
        return self.out(self.drop(x))
