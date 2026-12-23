from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.preprocessing.marker_ontology import (
    K_MAX_V12,
    MARKER_BIO_PRIORS_V12,
    NUM_V12_EXPERTS,
    PAD_TOKEN_ID_V12,
    V12_VOCAB_SIZE,
    compute_panel_identifiability_mask_v12,
    couple_hierarchical_logits_v12,
    route_panel_to_expert_id_v12,
)

CORE_SCAT_INDICES: Tuple[int, ...] = (0, 1, 3, 4, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17)
WIDTH_SCAT_INDICES: Tuple[int, ...] = (2, 5, 8, 9)


def _rollup_t3_to_t3m_logits(t3_logits: torch.Tensor) -> torch.Tensor:
    t3_f = t3_logits.float()
    pan_t = torch.logaddexp(t3_f[..., 0:1], t3_f[..., 1:2])
    return torch.cat([pan_t, t3_f[..., 2:]], dim=-1).to(t3_logits.dtype)


def _interleave_morton_16bit_torch(qx: torch.Tensor, qy: torch.Tensor) -> torch.Tensor:
    def _part1by1(v: torch.Tensor) -> torch.Tensor:
        x = v & 0x0000FFFF
        x = (x | (x << 8)) & 0x00FF00FF
        x = (x | (x << 4)) & 0x0F0F0F0F
        x = (x | (x << 2)) & 0x33333333
        x = (x | (x << 1)) & 0x55555555
        return x

    return _part1by1(qx) | (_part1by1(qy) << 1)


def compute_canonical_morton_order(
    scatter_18d: torch.Tensor,
    fl_sum: torch.Tensor,
    valid: Optional[torch.Tensor] = None,
    fl_vals: Optional[torch.Tensor] = None,
    fl_ids: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    b, n, _ = scatter_18d.shape
    dev = scatter_18d.device

    fsc = scatter_18d[:, :, 0].float()
    ssc = scatter_18d[:, :, 3].float()
    qx = torch.clamp(torch.round((fsc + 16.0) * 2047.9375), 0.0, 65535.0).to(torch.int64)
    qy = torch.clamp(torch.round((ssc + 16.0) * 2047.9375), 0.0, 65535.0).to(torch.int64)
    morton32 = _interleave_morton_16bit_torch(qx, qy)

    fl_l2 = torch.linalg.vector_norm(fl_sum.float(), dim=-1)
    c1 = torch.clamp(torch.round((fsc + 16.0) * 32767.0), 0.0, 1048575.0).to(torch.int64) & 0x3FF
    c2 = torch.clamp(torch.round((ssc + 16.0) * 32767.0), 0.0, 1048575.0).to(torch.int64) & 0x3FF
    c3 = torch.clamp(torch.round(fl_l2 * 4096.0), 0.0, 1048575.0).to(torch.int64) & 0x3FF
    tie30 = (c1 << 20) | (c2 << 10) | c3

    key62 = (morton32 << 30) | tie30
    if valid is not None:
        key62 = torch.where(valid, key62, torch.full_like(key62, (1 << 62)))

    perms: List[torch.Tensor] = []
    inv_perms: List[torch.Tensor] = []
    sc_cpu = scatter_18d.detach().float().cpu().numpy()
    fl_l2_cpu = fl_l2.detach().cpu().numpy()
    k_cpu = key62.detach().cpu().numpy()

    for bi in range(b):
        kb = k_cpu[bi]
        if len(np.unique(kb)) == n:
            order_np = np.argsort(kb, kind="mergesort")
        else:
            s_b = sc_cpu[bi]
            lex_keys: List[np.ndarray] = [fl_l2_cpu[bi]]
            if fl_vals is not None and fl_ids is not None and fl_ids.shape[-1] > 0:
                ids_row = (fl_ids[bi, 0] if fl_ids.dim() == 3 else fl_ids[bi]).detach().cpu().numpy()
                act_pos = [j for j, mid in enumerate(ids_row) if 0 <= int(mid) < PAD_TOKEN_ID_V12]
                if act_pos:
                    act_pos.sort(key=lambda j: int(ids_row[j]))
                    fv_b = fl_vals[bi].detach().float().cpu().numpy()
                    if fv_b.ndim == 3:
                        for j in reversed(act_pos):
                            for d_c in (3, 2, 1, 0):
                                lex_keys.append(fv_b[:, j, d_c])
                    else:
                        for j in reversed(act_pos):
                            lex_keys.append(fv_b[:, j])
            for s_col in range(17, -1, -1):
                lex_keys.append(s_b[:, s_col])
            lex_keys.append(kb)
            order_np = np.lexsort(tuple(lex_keys))
        p_t = torch.from_numpy(order_np.astype(np.int64)).to(dev)
        inv_t = torch.empty_like(p_t)
        inv_t[p_t] = torch.arange(n, device=dev, dtype=torch.int64)
        perms.append(p_t)
        inv_perms.append(inv_t)

    return torch.stack(perms, dim=0), torch.stack(inv_perms, dim=0)


class FlashMABV12(nn.Module):

    def __init__(
        self,
        d_model: int = 384,
        nhead: int = 6,
        dim_feedforward: int = 768,
        dropout: float = 0.05,
    ):
        super().__init__()
        assert d_model % nhead == 0
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout_p = dropout

        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_model, 2 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        key_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, nx, d = x.shape
        ny = y.shape[1]
        qn = self.norm_q(x)
        kvn = self.norm_kv(y)

        q = self.q_proj(qn).view(b, nx, self.nhead, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(kvn).view(b, ny, 2, self.nhead, self.head_dim)
        k = kv[:, :, 0].transpose(1, 2)
        v = kv[:, :, 1].transpose(1, 2)

        attn_mask = None
        if key_valid_mask is not None and not bool(torch.all(key_valid_mask.bool())):
            valid_b = key_valid_mask.bool()
            has_any = valid_b.any(dim=1, keepdim=True)
            safe_valid = torch.where(has_any, valid_b, torch.ones_like(valid_b))
            attn_mask = safe_valid[:, None, None, :]

        dp = self.dropout_p if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dp)
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, nx, d)
        h = x + self.out_proj(attn_out)
        return h + self.ffn(self.norm2(h))


class ISABV12(nn.Module):

    def __init__(
        self,
        num_inducing: int,
        d_model: int = 384,
        nhead: int = 6,
        dim_feedforward: int = 768,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.num_inducing = num_inducing
        self.inducing_points = nn.Parameter(torch.randn(1, num_inducing, d_model) * 0.02)
        self.mab1 = FlashMABV12(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout)
        self.mab2 = FlashMABV12(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b = x.size(0)
        ind = self.inducing_points.expand(b, -1, -1)
        if attention_mask is None:
            h = self.mab1(ind, x)
            out = self.mab2(x, h)
            return out, h

        valid = attention_mask.bool()
        h = self.mab1(ind, x, key_valid_mask=valid)
        has_real = valid.any(dim=1)
        if not bool(torch.all(has_real)):
            h = torch.where(has_real[:, None, None], h, torch.zeros_like(h))
        out = self.mab2(x, h)
        out = torch.where(valid.unsqueeze(-1), out, torch.zeros_like(out))
        return out, h


class TiledKNNDensityAttentionV12(nn.Module):

    def __init__(
        self,
        k_neighbors: int = 16,
        d_model: int = 384,
        tile_size: int = 2048,
    ):
        super().__init__()
        self.k = k_neighbors
        self.tile_size = tile_size
        self.msg_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.gate = nn.Linear(2 * d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def _tiled_topk_indices(self, coords_2d: torch.Tensor, k_eff: int) -> torch.Tensor:
        b, n, _ = coords_2d.shape
        if n <= self.tile_size:
            dists = torch.cdist(coords_2d, coords_2d)
            _, idx = torch.topk(dists, k=k_eff, largest=False, dim=-1)
            return idx

        out_idx = torch.empty((b, n, k_eff), dtype=torch.long, device=coords_2d.device)
        for q_start in range(0, n, self.tile_size):
            q_end = min(q_start + self.tile_size, n)
            d_tile = torch.cdist(coords_2d[:, q_start:q_end, :], coords_2d)
            _, idx_tile = torch.topk(d_tile, k=k_eff, largest=False, dim=-1)
            out_idx[:, q_start:q_end, :] = idx_tile
        return out_idx

    def forward(
        self,
        cell_embeds: torch.Tensor,
        coords: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, n, _ = cell_embeds.shape
        if n == 0:
            return cell_embeds

        if attention_mask is None or bool(torch.all(attention_mask.bool())):
            k_eff = max(1, min(self.k, n))
            topk_idx = self._tiled_topk_indices(coords.float(), k_eff)
            msg_all = torch.empty_like(cell_embeds)
            batch_arange = torch.arange(b, device=cell_embeds.device)[:, None, None]
            proj_embeds = self.msg_proj(cell_embeds)
            for q_start in range(0, n, self.tile_size):
                q_end = min(q_start + self.tile_size, n)
                idx_t = topk_idx[:, q_start:q_end, :]
                msg_all[:, q_start:q_end, :] = proj_embeds[batch_arange, idx_t].mean(dim=2)
            g = torch.sigmoid(self.gate(torch.cat([cell_embeds, msg_all], dim=-1)))
            return self.norm(cell_embeds + g * msg_all)

        valid_b = attention_mask.bool()
        proj_embeds = self.msg_proj(cell_embeds)
        out_list: List[torch.Tensor] = []
        for bi in range(b):
            real_idx = torch.where(valid_b[bi])[0]
            nr = int(real_idx.numel())
            if nr == 0:
                out_list.append(torch.zeros_like(cell_embeds[bi]))
                continue
            k_eff = max(1, min(self.k, nr))
            rc = coords[bi, real_idx].float().unsqueeze(0)
            t_idx = self._tiled_topk_indices(rc, k_eff).squeeze(0)
            rp = proj_embeds[bi, real_idx]
            re = cell_embeds[bi, real_idx]
            msg_r = torch.empty_like(re)
            for qs in range(0, nr, self.tile_size):
                qe = min(qs + self.tile_size, nr)
                msg_r[qs:qe] = rp[t_idx[qs:qe]].mean(dim=1)
            g_r = torch.sigmoid(self.gate(torch.cat([re, msg_r], dim=-1)))
            upd = self.norm(re + g_r * msg_r)
            full_b = torch.zeros_like(cell_embeds[bi])
            full_b[real_idx] = upd
            out_list.append(full_b)
        return torch.stack(out_list, dim=0)


class ExpertLoRAAdapterV12(nn.Module):

    def __init__(self, in_dim: int, out_dim: int, rank: int = 32, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.scale = alpha / float(max(1, rank))
        self.norm = nn.LayerNorm(in_dim)
        self.down = nn.Linear(in_dim, rank, bias=False)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.up = nn.Linear(rank, out_dim, bias=True)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return self.scale * self.up(self.drop(self.act(self.down(self.norm(inp)))))


class MultiScaleOpenVocabTokenizerV12(nn.Module):

    def __init__(
        self,
        num_scatter: int = 18,
        num_frequencies: int = 32,
        num_ms_frequencies: int = 16,
        vocab_size: int = V12_VOCAB_SIZE,
        bio_prior_dim: int = 32,
        d_model: int = 384,
    ):
        super().__init__()
        self.num_scatter = num_scatter
        self.num_frequencies = num_frequencies
        self.num_ms_frequencies = num_ms_frequencies
        self.vocab_size = vocab_size
        self.bio_prior_dim = bio_prior_dim
        self.d_model = d_model

        self.scatter_freqs = nn.Parameter(torch.randn(num_scatter, num_frequencies) * 0.1)
        self.scatter_weight = nn.Parameter(
            torch.randn(num_scatter, d_model, 1 + 2 * num_frequencies) / math.sqrt(1 + 2 * num_frequencies)
        )
        self.scatter_bias = nn.Parameter(torch.zeros(num_scatter, d_model))
        self.scatter_chan_embed = nn.Parameter(torch.randn(num_scatter, d_model) * 0.02)
        self.unmeasured_scatter_embed = nn.Parameter(torch.randn(d_model) * 0.02)

        self.fl_freqs = nn.Parameter(torch.randn(num_frequencies) * 0.12)
        self.fl_val_proj = nn.Linear(1 + 2 * num_frequencies, d_model)

        self.fl_ms_freqs = nn.Parameter(torch.randn(4, num_ms_frequencies) * 0.12)
        ms_in_dim = 4 + 2 * 4 * num_ms_frequencies
        self.fl_ms_proj = nn.Sequential(
            nn.Linear(ms_in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        self.marker_embed = nn.Embedding(vocab_size + 1, d_model, padding_idx=PAD_TOKEN_ID_V12)
        nn.init.normal_(self.marker_embed.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.marker_embed.weight[PAD_TOKEN_ID_V12].zero_()

        self.marker_film_gamma = nn.Embedding(vocab_size + 1, d_model, padding_idx=PAD_TOKEN_ID_V12)
        nn.init.zeros_(self.marker_film_gamma.weight)

        self.register_buffer("bio_priors", torch.from_numpy(MARKER_BIO_PRIORS_V12.copy()), persistent=True)
        self.bio_prior_proj = nn.Linear(bio_prior_dim, d_model, bias=False)

        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

    @staticmethod
    def ensure_4d_fl(fl_flat: torch.Tensor) -> torch.Tensor:
        if fl_flat.dim() == 3 and fl_flat.shape[-1] == 4:
            return fl_flat
        if fl_flat.dim() == 2:
            v = fl_flat
            p_approx = torch.sigmoid(2.2 * (v - 0.95))
            r_approx = (v * 0.85).clamp(-3.5, 3.5)
            return torch.stack([v, v, p_approx, r_approx], dim=-1)
        raise ValueError(f"Unexpected fl_flat shape: {tuple(fl_flat.shape)}")

    def encode_scatter(
        self,
        scatter_flat: torch.Tensor,
        scatter_obs_flat: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if scatter_obs_flat is not None:
            obs = scatter_obs_flat.bool()
            x_clean = torch.where(obs, scatter_flat, torch.zeros_like(scatter_flat))
        else:
            obs = None
            x_clean = scatter_flat

        x_exp = x_clean.unsqueeze(-1)
        ang = (2.0 * math.pi) * (x_exp * self.scatter_freqs.unsqueeze(0))
        feat = torch.cat([x_exp, torch.sin(ang), torch.cos(ang)], dim=-1)

        tokens_t = torch.bmm(feat.permute(1, 0, 2), self.scatter_weight.transpose(1, 2))
        tokens = tokens_t.permute(1, 0, 2) + self.scatter_bias.unsqueeze(0) + self.scatter_chan_embed.unsqueeze(0)

        if obs is not None:
            unmeas_tok = (self.unmeasured_scatter_embed.unsqueeze(0) + self.scatter_chan_embed).unsqueeze(0)
            tokens = torch.where(obs.unsqueeze(-1), tokens, unmeas_tok.to(tokens.dtype))
        return tokens

    def encode_fluorescence(
        self,
        fl_flat: torch.Tensor,
        fl_ids_flat: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ids_clamped = fl_ids_flat.clamp(0, PAD_TOKEN_ID_V12).long()
        pad_mask = ids_clamped == PAD_TOKEN_ID_V12

        u4 = self.ensure_4d_fl(fl_flat)
        u4_clean = torch.where(pad_mask.unsqueeze(-1), torch.zeros_like(u4), u4)

        v_anc = u4_clean[..., 1:2]
        ang_a = (2.0 * math.pi) * (v_anc * self.fl_freqs.view(1, 1, -1))
        feat_a = torch.cat([v_anc, torch.sin(ang_a), torch.cos(ang_a)], dim=-1)
        val_anc = self.fl_val_proj(feat_a)

        m_sz, k_sz, _ = u4_clean.shape
        ang_ms = (2.0 * math.pi) * (u4_clean.unsqueeze(-1) * self.fl_ms_freqs.view(1, 1, 4, -1))
        ang_ms_flat = ang_ms.reshape(m_sz, k_sz, 4 * self.num_ms_frequencies)
        feat_ms = torch.cat([u4_clean, torch.sin(ang_ms_flat), torch.cos(ang_ms_flat)], dim=-1)
        val_ms = self.fl_ms_proj(feat_ms)

        val_h = val_anc + val_ms
        m_emb = self.marker_embed(ids_clamped)
        bio_emb = self.bio_prior_proj(self.bio_priors[ids_clamped].to(val_h.dtype))
        gamma = self.marker_film_gamma(ids_clamped)

        tokens_fl = (1.0 + gamma) * val_h + m_emb + bio_emb
        tokens_fl = torch.where(pad_mask.unsqueeze(-1), torch.zeros_like(tokens_fl), tokens_fl)
        return tokens_fl, pad_mask


class OntologyAlignedAntigenSkipV12(nn.Module):

    def __init__(self, vocab_size: int = V12_VOCAB_SIZE, d_model: int = 384):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.proj = nn.Sequential(
            nn.Linear(vocab_size * 5, d_model, bias=False),
            nn.GELU(),
            nn.Linear(d_model, d_model, bias=False),
        )

    def encode_flat_chunk(
        self,
        fv_c: Optional[torch.Tensor],
        fi_c: Optional[torch.Tensor],
        mc: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        if fv_c is None or fi_c is None or fi_c.shape[-1] == 0:
            return torch.zeros((mc, self.d_model), dtype=dtype, device=device)

        ids_clamped = fi_c.clamp(0, PAD_TOKEN_ID_V12).long()
        act = ids_clamped < self.vocab_size
        if not bool(act.any()):
            return torch.zeros((mc, self.d_model), dtype=dtype, device=device)

        u4 = MultiScaleOpenVocabTokenizerV12.ensure_4d_fl(fv_c)
        pres = act.to(u4.dtype).unsqueeze(-1)
        desc5 = torch.cat(
            [
                pres,
                u4[..., 0:2] * pres,
                (2.0 * u4[..., 2:3] - 1.0) * pres,
                u4[..., 3:4] * pres,
            ],
            dim=-1,
        )

        bank = torch.zeros((mc, self.vocab_size + 1, 5), dtype=u4.dtype, device=device)
        idx_exp = ids_clamped.unsqueeze(-1).expand(-1, -1, 5)
        bank.scatter_reduce_(1, idx_exp, desc5, reduce="amax", include_self=False)
        flat800 = bank[:, : self.vocab_size, :].reshape(mc, self.vocab_size * 5)
        return self.proj(flat800).to(dtype)


class Expert7TierHeadBankV12(nn.Module):

    def __init__(self, d_model: int = 384, init_couple_logit: float = 1.60, dropout: float = 0.05):
        super().__init__()
        self.ant_gate_logit = nn.Parameter(torch.tensor(0.85))
        self.conjunction_mlp = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.head_tier1 = nn.Linear(d_model, 3)
        self.head_tier2 = nn.Linear(d_model, 3)
        self.head_tier2_5part = nn.Linear(d_model, 5)
        self.head_tier3_merged = nn.Linear(d_model, 5)
        self.head_tier3 = nn.Linear(d_model, 6)
        self.head_tier4_extended = nn.Linear(d_model, 18)
        self.head_tier5_granular = nn.Linear(d_model, 50)

        self.couple_t4_logit = nn.Parameter(torch.tensor(float(init_couple_logit)))
        self.couple_t5_logit = nn.Parameter(torch.tensor(8.0))

    def forward(
        self,
        z: torch.Tensor,
        ant_skip: Optional[torch.Tensor] = None,
        apply_coupling: bool = True,
        panel_id_mask_50: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if ant_skip is not None:
            g_ant = torch.sigmoid(self.ant_gate_logit).to(z.dtype)
            z_in = z + g_ant * ant_skip
        else:
            z_in = z
        h = z_in + self.conjunction_mlp(z_in)

        l_t1 = self.head_tier1(h)
        l_t2 = self.head_tier2(h)
        l_5p = self.head_tier2_5part(h)
        l_t3m = self.head_tier3_merged(h)
        l_t3 = self.head_tier3(h)
        raw_t4 = self.head_tier4_extended(h)
        raw_t5 = self.head_tier5_granular(h)

        if apply_coupling:
            a4 = float(torch.sigmoid(self.couple_t4_logit).item()) if not self.training else torch.sigmoid(self.couple_t4_logit)
            a5 = float(torch.sigmoid(self.couple_t5_logit).item()) if not self.training else torch.sigmoid(self.couple_t5_logit)
            coupled_t4, coupled_t5 = couple_hierarchical_logits_v12(
                l_5p,
                l_t3,
                raw_t4,
                logits_t5gran=raw_t5,
                alpha_parent=a4,
                alpha_t5_parent=a5,
                panel_id_mask_50=panel_id_mask_50,
            )
            assert coupled_t5 is not None
        else:
            coupled_t4 = raw_t4
            coupled_t5 = raw_t5

        return {
            "tier1": l_t1,
            "tier2": l_t2,
            "tier2_5part": l_5p,
            "tier3_merged": l_t3m,
            "tier3": l_t3,
            "tier4_extended": coupled_t4,
            "tier4_raw": raw_t4,
            "tier5_granular": coupled_t5,
            "tier5_raw": raw_t5,
        }


class SlicedWassersteinFluidicsLoss(nn.Module):

    def __init__(self, d_model: int = 384, num_projections: int = 64, quantile_pts: int = 64):
        super().__init__()
        self.d_model = d_model
        self.num_projections = num_projections
        self.register_buffer("q_grid", torch.linspace(0.02, 0.98, quantile_pts), persistent=False)

    def forward(
        self,
        embeddings: torch.Tensor,
        tier2_labels: torch.Tensor,
        instrument_group_ids: torch.Tensor,
    ) -> torch.Tensor:
        b = embeddings.shape[0]
        if b < 2:
            return embeddings.sum() * 0.0

        with torch.amp.autocast("cuda", enabled=False):
            dirs = F.normalize(
                torch.randn((self.d_model, self.num_projections), device=embeddings.device, dtype=torch.float32),
                dim=0,
            )
            emb_norm = F.layer_norm(embeddings.float(), (self.d_model,))
            q_grid = self.q_grid.to(device=embeddings.device, dtype=torch.float32)

            losses: List[torch.Tensor] = []
            uniq_inst = [int(g.item()) for g in torch.unique(instrument_group_ids) if int(g.item()) >= 0]
            if len(uniq_inst) < 2:
                return embeddings.float().sum() * 0.0

            for lin_c in (0, 1, 2):
                inst_quantiles: List[torch.Tensor] = []
                for ig in uniq_inst:
                    tube_m = (instrument_group_ids == ig)[:, None]
                    cell_m = tube_m & (tier2_labels == lin_c)
                    if int(cell_m.sum().item()) >= 32:
                        pts = emb_norm[cell_m]
                        if pts.shape[0] > 1024:
                            pts = pts[:1024]
                        proj = (pts @ dirs).float()
                        qs = torch.quantile(proj, q_grid, dim=0)
                        inst_quantiles.append(qs)
                if len(inst_quantiles) >= 2:
                    mean_q = torch.stack(inst_quantiles, dim=0).mean(dim=0)
                    for qs in inst_quantiles:
                        losses.append(F.smooth_l1_loss(qs, mean_q, beta=0.1))

            if not losses:
                return embeddings.float().sum() * 0.0
            return torch.stack(losses).mean()


class LeonoreV12(nn.Module):

    def __init__(
        self,
        d_model: int = 384,
        nhead: int = 6,
        num_intra_layers: int = 4,
        dim_feedforward: Optional[int] = None,
        dropout: float = 0.06,
        num_frequencies: int = 32,
        m_local: int = 32,
        m1: int = 16,
        m2: int = 64,
        m3: int = 256,
        k_neighbors: int = 16,
        local_window_size: int = 512,
        max_global_cover_cells: int = 32768,
        lora_rank: int = 32,
        width_dropout_p: float = 0.30,
        intra_chunk_cells: int = 4096,
        num_experts: int = NUM_V12_EXPERTS,
        use_morton_equivariance: bool = True,
        apply_hierarchical_coupling: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.num_intra_layers = num_intra_layers
        self.dim_feedforward = dim_feedforward or (d_model * 2)
        self.m_local = m_local
        self.m1 = m1
        self.m2 = m2
        self.m3 = m3
        self.k_neighbors = k_neighbors
        self.local_window_size = local_window_size
        self.max_global_cover_cells = max_global_cover_cells
        self.lora_rank = lora_rank
        self.width_dropout_p = width_dropout_p
        self.intra_chunk_cells = intra_chunk_cells
        self.num_experts = num_experts
        self.use_morton_equivariance = use_morton_equivariance
        self.apply_hierarchical_coupling = apply_hierarchical_coupling

        self.register_buffer("core_scat_idx", torch.tensor(CORE_SCAT_INDICES, dtype=torch.long), persistent=False)
        self.register_buffer("width_scat_idx", torch.tensor(WIDTH_SCAT_INDICES, dtype=torch.long), persistent=False)

        self.tokenizer = MultiScaleOpenVocabTokenizerV12(
            num_scatter=18,
            num_frequencies=num_frequencies,
            num_ms_frequencies=16,
            vocab_size=V12_VOCAB_SIZE,
            bio_prior_dim=32,
            d_model=d_model,
        )
        self.antigen_skip = OntologyAlignedAntigenSkipV12(vocab_size=V12_VOCAB_SIZE, d_model=d_model)

        self.scatter_core_skip = nn.Linear(2 * len(CORE_SCAT_INDICES), d_model)
        self.scatter_width_skip = nn.Linear(2 * len(WIDTH_SCAT_INDICES), d_model)
        self.width_gate_logit = nn.Parameter(torch.tensor(-1.5))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=self.dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.intra_encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_intra_layers,
            enable_nested_tensor=False,
        )
        self.intra_norm = nn.LayerNorm(d_model)

        self.local_isab = ISABV12(
            m_local, d_model=d_model, nhead=nhead, dim_feedforward=self.dim_feedforward, dropout=dropout
        )
        self.local_knn_attn = TiledKNNDensityAttentionV12(k_neighbors=12, d_model=d_model, tile_size=512)

        self.isab_tier1 = ISABV12(m1, d_model=d_model, nhead=nhead, dim_feedforward=self.dim_feedforward, dropout=dropout)
        self.isab_tier2 = ISABV12(m2, d_model=d_model, nhead=nhead, dim_feedforward=self.dim_feedforward, dropout=dropout)
        self.isab_tier3 = ISABV12(m3, d_model=d_model, nhead=nhead, dim_feedforward=self.dim_feedforward, dropout=dropout)
        self.knn_attn = TiledKNNDensityAttentionV12(k_neighbors=k_neighbors, d_model=d_model, tile_size=2048)

        self.expert_cell_lora = nn.ModuleList([
            ExpertLoRAAdapterV12(2 * d_model, d_model, rank=lora_rank, alpha=float(lora_rank), dropout=dropout)
            for _ in range(num_experts)
        ])
        self.expert_ctx_lora = nn.ModuleList([
            ExpertLoRAAdapterV12(3 * d_model, d_model, rank=lora_rank, alpha=float(lora_rank), dropout=dropout)
            for _ in range(num_experts)
        ])
        self.expert_global_gate = nn.ModuleList([
            nn.Linear(3 * d_model, d_model) for _ in range(num_experts)
        ])
        for e_idx, g_lin in enumerate(self.expert_global_gate):
            nn.init.zeros_(g_lin.weight)
            init_b = 1.6 if e_idx == 12 else (-0.8 if e_idx in (4, 6, 8, 10, 11) else -3.5)
            nn.init.constant_(g_lin.bias, init_b)

        self.expert_heads = nn.ModuleList([
            Expert7TierHeadBankV12(d_model=d_model, init_couple_logit=(1.60 if e_idx == 12 else -4.0), dropout=dropout)
            for e_idx in range(num_experts)
        ])

        self.e2_2ch_cell_lora = ExpertLoRAAdapterV12(2 * d_model, d_model, rank=lora_rank, alpha=float(lora_rank), dropout=dropout)
        self.e2_2ch_ctx_lora = ExpertLoRAAdapterV12(3 * d_model, d_model, rank=lora_rank, alpha=float(lora_rank), dropout=dropout)
        self.e2_2ch_global_gate = nn.Linear(3 * d_model, d_model)
        nn.init.zeros_(self.e2_2ch_global_gate.weight)
        nn.init.constant_(self.e2_2ch_global_gate.bias, -3.5)
        self.e2_2ch_heads = Expert7TierHeadBankV12(d_model=d_model, init_couple_logit=-4.0, dropout=dropout)

        self.specimen_head = nn.Sequential(
            nn.LayerNorm(3 * d_model),
            nn.Linear(3 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 3),
        )
        self.ssl_scatter_recon_head = nn.Linear(d_model, 18)
        self.apply_heuristic_nk_cd3_rule: bool = False

    def resolve_batch_expert_ids(
        self,
        batch_size: int,
        fl_ids: Optional[torch.Tensor],
        force_expert_id: Optional[int] = None,
    ) -> List[int]:
        if force_expert_id is not None:
            eid = int(max(0, min(self.num_experts - 1, force_expert_id)))
            return [eid] * batch_size
        if fl_ids is None or fl_ids.shape[-1] == 0:
            return [0] * batch_size
        ids_cpu = (fl_ids[:, 0, :] if fl_ids.dim() == 3 else fl_ids).detach().cpu().tolist()
        return [route_panel_to_expert_id_v12(row) for row in ids_cpu]

    def _encode_single_cells_chunked(
        self,
        scatter_18d: torch.Tensor,
        scatter_obs_mask: Optional[torch.Tensor],
        fl_vals: Optional[torch.Tensor],
        fl_ids: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n, _ = scatter_18d.shape
        total_m = b * n
        scat_flat = scatter_18d.reshape(total_m, 18)

        if scatter_obs_mask is not None:
            if scatter_obs_mask.dim() == 2:
                obs_b = scatter_obs_mask.bool().clone()
            else:
                obs_b = scatter_obs_mask[:, 0, :].bool().clone()
        else:
            obs_b = torch.ones((b, 18), dtype=torch.bool, device=scatter_18d.device)

        if self.training and self.width_dropout_p > 0.0:
            drop_w = torch.rand((b,), device=scatter_18d.device) < self.width_dropout_p
            if bool(drop_w.any()):
                drop_rows = torch.where(drop_w)[0].unsqueeze(1)
                obs_b[drop_rows, self.width_scat_idx.unsqueeze(0)] = False

        if scatter_obs_mask is not None and scatter_obs_mask.dim() == 3:
            obs_3d = scatter_obs_mask.bool() & obs_b.unsqueeze(1)
            obs_flat = obs_3d.reshape(total_m, 18)
        else:
            obs_flat = obs_b.unsqueeze(1).expand(b, n, 18).reshape(total_m, 18)

        has_fl = (fl_vals is not None) and (fl_ids is not None) and (fl_ids.shape[-1] > 0)
        if has_fl and fl_vals is not None and fl_ids is not None:
            if fl_ids.dim() == 2:
                act_m = fl_ids < PAD_TOKEN_ID_V12
                k_eff = int(act_m.sum(dim=-1).max().item())
                if k_eff == 0:
                    has_fl = False
                    fl_v_flat = None
                    fl_id_flat = None
                else:
                    id_sort_key = torch.where(act_m, fl_ids.long(), torch.full_like(fl_ids.long(), PAD_TOKEN_ID_V12 + 1))
                    _, perm_idx = torch.sort(id_sort_key, dim=1, stable=True)
                    perm_k = perm_idx[:, :k_eff]
                    fl_ids_c = torch.gather(fl_ids, 1, perm_k)
                    if fl_vals.dim() == 4:
                        p4 = perm_k[:, None, :, None].expand(b, n, k_eff, 4)
                        fl_vals_c = torch.gather(fl_vals, 2, p4)
                    else:
                        p3 = perm_k[:, None, :].expand(b, n, k_eff)
                        fl_vals_c = torch.gather(fl_vals, 2, p3)
                    k = fl_ids_c.shape[1]
                    fl_v_flat = fl_vals_c.reshape(total_m, k, 4) if fl_vals_c.dim() == 4 else fl_vals_c.reshape(total_m, k)
                    fl_id_flat = fl_ids_c.unsqueeze(1).expand(b, n, k).reshape(total_m, k)
            else:
                k = fl_ids.shape[-1]
                fl_v_flat = fl_vals.reshape(total_m, k, 4) if fl_vals.dim() == 4 else fl_vals.reshape(total_m, k)
                fl_id_flat = fl_ids.reshape(total_m, k)
        else:
            fl_v_flat = None
            fl_id_flat = None

        chunk_sz = max(256, self.intra_chunk_cells)
        use_ckpt = self.training and torch.is_grad_enabled()
        rep_chunks: List[torch.Tensor] = []
        fl_chunks: List[torch.Tensor] = []
        ant_chunks: List[torch.Tensor] = []

        def _chunk_fn(
            sc_c: torch.Tensor,
            ob_c: torch.Tensor,
            fv_c: Optional[torch.Tensor],
            fi_c: Optional[torch.Tensor],
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            mc = sc_c.shape[0]
            w_gate = torch.sigmoid(self.width_gate_logit)
            tok_s = self.tokenizer.encode_scatter(sc_c, ob_c)
            cls_c = self.tokenizer.cls_token.expand(mc, 1, self.d_model).to(tok_s.dtype)

            if fv_c is not None and fi_c is not None:
                tok_f, pad_f = self.tokenizer.encode_fluorescence(fv_c, fi_c)
                act_f = (~pad_f).to(tok_f.dtype)
                denom_f = act_f.sum(dim=1, keepdim=True).clamp(min=1.0)
                fl_s_c = ((tok_f * act_f.unsqueeze(-1)).sum(dim=1) / denom_f).to(scatter_18d.dtype)
                ant_c = self.antigen_skip.encode_flat_chunk(fv_c, fi_c, mc, scatter_18d.dtype, sc_c.device)

                seq = torch.cat([cls_c, tok_s, tok_f.to(tok_s.dtype)], dim=1)
                if bool(pad_f.any()):
                    kpm = torch.cat(
                        [torch.zeros((mc, 19), dtype=torch.bool, device=seq.device), pad_f],
                        dim=1,
                    )
                else:
                    kpm = None
            else:
                fl_s_c = torch.zeros((mc, self.d_model), dtype=scatter_18d.dtype, device=sc_c.device)
                ant_c = torch.zeros((mc, self.d_model), dtype=scatter_18d.dtype, device=sc_c.device)
                seq = torch.cat([cls_c, tok_s], dim=1)
                kpm = None

            enc = self.intra_norm(self.intra_encoder(seq, src_key_padding_mask=kpm))

            sc_masked = torch.where(ob_c, sc_c, torch.zeros_like(sc_c))
            ob_f = ob_c.to(sc_c.dtype)
            core_in = torch.cat([sc_masked[:, self.core_scat_idx], ob_f[:, self.core_scat_idx]], dim=-1)
            width_in = torch.cat([sc_masked[:, self.width_scat_idx], ob_f[:, self.width_scat_idx]], dim=-1)

            skip_vec = self.scatter_core_skip(core_in) + w_gate.to(sc_c.dtype) * self.scatter_width_skip(width_in)
            rep_c = (enc[:, 0, :] + 0.25 * skip_vec.to(enc.dtype)).to(scatter_18d.dtype)
            return rep_c, fl_s_c, ant_c

        for st in range(0, total_m, chunk_sz):
            en = min(st + chunk_sz, total_m)
            sc_c = scat_flat[st:en]
            ob_c = obs_flat[st:en]
            fv_c = fl_v_flat[st:en] if (has_fl and fl_v_flat is not None) else None
            fi_c = fl_id_flat[st:en] if (has_fl and fl_id_flat is not None) else None
            if use_ckpt:
                rep_c, fl_s_c, ant_c = checkpoint(_chunk_fn, sc_c, ob_c, fv_c, fi_c, use_reentrant=False)
            else:
                rep_c, fl_s_c, ant_c = _chunk_fn(sc_c, ob_c, fv_c, fi_c)
            rep_chunks.append(rep_c)
            fl_chunks.append(fl_s_c)
            ant_chunks.append(ant_c)

        cell_reps = torch.cat(rep_chunks, dim=0).view(b, n, self.d_model)
        fl_sums = torch.cat(fl_chunks, dim=0).view(b, n, self.d_model)
        ant_skips = torch.cat(ant_chunks, dim=0).view(b, n, self.d_model)
        return cell_reps, fl_sums, ant_skips

    def _compute_local_window_context(
        self,
        h0: torch.Tensor,
        coords: torch.Tensor,
        valid: Optional[torch.Tensor],
    ) -> torch.Tensor:
        b, n, d = h0.shape
        w = self.local_window_size
        if n <= w:
            h_loc, _ = self.local_isab(h0, attention_mask=valid)
            return self.local_knn_attn(h_loc, coords, attention_mask=valid)

        n_pad = ((n + w - 1) // w) * w
        pad_len = n_pad - n
        if pad_len > 0:
            h_p = F.pad(h0, (0, 0, 0, pad_len))
            c_p = F.pad(coords, (0, 0, 0, pad_len))
            v_p = F.pad(
                valid if valid is not None else torch.ones((b, n), dtype=torch.bool, device=h0.device),
                (0, pad_len),
                value=False,
            )
        else:
            h_p = h0
            c_p = coords
            v_p = valid

        num_win = n_pad // w
        bw = b * num_win
        h_win = h_p.view(b, w, num_win, d).transpose(1, 2).contiguous().view(bw, w, d)
        c_win = c_p.view(b, w, num_win, coords.shape[-1]).transpose(1, 2).contiguous().view(bw, w, coords.shape[-1])
        v_win = (
            v_p.view(b, w, num_win).transpose(1, 2).contiguous().view(bw, w)
            if v_p is not None
            else None
        )

        hl_w, _ = self.local_isab(h_win, attention_mask=v_win)
        hl_w = self.local_knn_attn(hl_w, c_win, attention_mask=v_win)
        hl = hl_w.view(b, num_win, w, d).transpose(1, 2).contiguous().view(b, n_pad, d)[:, :n, :]
        if valid is not None:
            hl = torch.where(valid.unsqueeze(-1), hl, torch.zeros_like(hl))
        return hl

    def _compute_global_context_scalable(
        self,
        h0: torch.Tensor,
        coords: torch.Tensor,
        valid: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n, _ = h0.shape
        c_max = self.max_global_cover_cells
        if n <= c_max:
            g1, anc1 = self.isab_tier1(h0, attention_mask=valid)
            g2, anc2 = self.isab_tier2(g1, attention_mask=valid)
            g3, _ = self.isab_tier3(g2, attention_mask=valid)
            h_glob = self.knn_attn(g3, coords, attention_mask=valid)
            return h_glob, anc1, anc2

        h_glob_out = torch.zeros_like(h0)
        anc1_list: List[torch.Tensor] = []
        anc2_list: List[torch.Tensor] = []
        q_tile = 4096

        for bi in range(b):
            n_val = int(valid[bi].sum().item()) if valid is not None else n
            n_eff = max(1, n_val)
            if n_eff <= c_max:
                sub_h = h0[bi : bi + 1, :n_eff]
                sub_c = coords[bi : bi + 1, :n_eff]
                g1_b, a1_b = self.isab_tier1(sub_h, attention_mask=None)
                g2_b, a2_b = self.isab_tier2(g1_b, attention_mask=None)
                g3_b, _ = self.isab_tier3(g2_b, attention_mask=None)
                hg_b = self.knn_attn(g3_b, sub_c, attention_mask=None)
                h_glob_out[bi, :n_eff] = hg_b[0]
                anc1_list.append(a1_b[0])
                anc2_list.append(a2_b[0])
                continue

            cover_np = np.linspace(0, n_eff - 1, c_max, dtype=np.float64).round().astype(np.int64)
            cover_idx = torch.from_numpy(cover_np).to(h0.device)
            h_cov = h0[bi, cover_idx].unsqueeze(0)
            c_cov = coords[bi, cover_idx].unsqueeze(0)

            g1_cov, a1_b = self.isab_tier1(h_cov, attention_mask=None)
            g2_cov, a2_b = self.isab_tier2(g1_cov, attention_mask=None)
            g3_cov, a3_b = self.isab_tier3(g2_cov, attention_mask=None)

            anc1_list.append(a1_b[0])
            anc2_list.append(a2_b[0])

            knn_mod = self.knn_attn
            k_eff = max(1, min(knn_mod.k, c_max))
            proj_cov = knn_mod.msg_proj(g3_cov)
            c_cov_f = c_cov.float()

            for st in range(0, n_eff, q_tile):
                en = min(st + q_tile, n_eff)
                q_h = h0[bi : bi + 1, st:en]
                q_c = coords[bi : bi + 1, st:en]
                u1 = self.isab_tier1.mab2(q_h, a1_b)
                u2 = self.isab_tier2.mab2(u1, a2_b)
                u3 = self.isab_tier3.mab2(u2, a3_b)
                d_tile = torch.cdist(q_c.float(), c_cov_f)
                _, idx_tile = torch.topk(d_tile, k=k_eff, largest=False, dim=-1)
                msg_tile = proj_cov[0, idx_tile[0]].mean(dim=1).unsqueeze(0)
                g_t = torch.sigmoid(knn_mod.gate(torch.cat([u3, msg_tile], dim=-1)))
                out_tile = knn_mod.norm(u3 + g_t * msg_tile)
                h_glob_out[bi, st:en] = out_tile[0].to(h0.dtype)

        return h_glob_out, torch.stack(anc1_list, dim=0), torch.stack(anc2_list, dim=0)

    def forward(
        self,
        scatter_18d: torch.Tensor,
        fl_vals: Optional[torch.Tensor] = None,
        fl_ids: Optional[torch.Tensor] = None,
        scatter_obs_mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        coords: Optional[torch.Tensor] = None,
        force_expert_id: Optional[int] = None,
        mask_unidentifiable_t5: bool = True,
        return_ssl_recon: bool = False,
        apply_heuristic_nk_cd3_rule: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        has_bag = scatter_18d.dim() == 3
        if not has_bag:
            scatter_18d = scatter_18d.unsqueeze(0)
            if fl_vals is not None and fl_vals.dim() in (2, 3):
                fl_vals = fl_vals.unsqueeze(0)
            if fl_ids is not None and fl_ids.dim() == 1:
                fl_ids = fl_ids.unsqueeze(0)
            if scatter_obs_mask is not None and scatter_obs_mask.dim() == 1:
                scatter_obs_mask = scatter_obs_mask.unsqueeze(0)
            if attention_mask is not None and attention_mask.dim() == 1:
                attention_mask = attention_mask.unsqueeze(0)

        b, n, _ = scatter_18d.shape
        if attention_mask is not None:
            valid = attention_mask.bool()
            scatter_18d = torch.where(valid.unsqueeze(-1), scatter_18d, torch.zeros_like(scatter_18d))
            if fl_vals is not None:
                m_fl = valid.view(b, n, *([1] * (fl_vals.dim() - 2)))
                fl_vals = torch.where(m_fl, fl_vals, torch.zeros_like(fl_vals))
        else:
            valid = None

        h0_trunk, fl_sum, ant_skip = self._encode_single_cells_chunked(
            scatter_18d, scatter_obs_mask, fl_vals, fl_ids
        )

        expert_ids = self.resolve_batch_expert_ids(b, fl_ids, force_expert_id=force_expert_id)
        if scatter_obs_mask is not None:
            obs_tube = scatter_obs_mask[:, 0, :].bool() if scatter_obs_mask.dim() == 3 else scatter_obs_mask.bool()
            use_e2_2ch = [(expert_ids[bi] == 2 and not bool(obs_tube[bi, [1, 2, 4, 5]].any().item())) for bi in range(b)]
        else:
            use_e2_2ch = [False] * b

        cell_lora_in = torch.cat([h0_trunk, fl_sum], dim=-1)

        if len(set(expert_ids)) == 1 and not any(use_e2_2ch):
            e0 = expert_ids[0]
            h0 = h0_trunk + self.expert_cell_lora[e0](cell_lora_in)
        elif len(set(expert_ids)) == 1 and all(use_e2_2ch):
            h0 = h0_trunk + self.e2_2ch_cell_lora(cell_lora_in)
        else:
            h0 = torch.stack(
                [
                    h0_trunk[bi] + (
                        self.e2_2ch_cell_lora(cell_lora_in[bi])
                        if use_e2_2ch[bi]
                        else self.expert_cell_lora[expert_ids[bi]](cell_lora_in[bi])
                    )
                    for bi in range(b)
                ],
                dim=0,
            )

        if valid is not None:
            h0 = torch.where(valid.unsqueeze(-1), h0, torch.zeros_like(h0))
            ant_skip = torch.where(valid.unsqueeze(-1), ant_skip, torch.zeros_like(ant_skip))

        if coords is None:
            coords = scatter_18d[:, :, [0, 3]]

        if self.use_morton_equivariance and n > 1:
            perm, inv_perm = compute_canonical_morton_order(scatter_18d, fl_sum, valid, fl_vals=fl_vals, fl_ids=fl_ids)
            p_d = perm.unsqueeze(-1).expand(b, n, self.d_model)
            p_c = perm.unsqueeze(-1).expand(b, n, coords.shape[-1])
            h0_ord = torch.gather(h0, 1, p_d)
            coords_ord = torch.gather(coords, 1, p_c)
            valid_ord = torch.gather(valid, 1, perm) if valid is not None else None
        else:
            perm, inv_perm = None, None
            h0_ord, coords_ord, valid_ord = h0, coords, valid

        h_local_ord = self._compute_local_window_context(h0_ord, coords_ord, valid_ord)
        h_global_ord, anc1, anc2 = self._compute_global_context_scalable(h0_ord, coords_ord, valid_ord)
        if valid_ord is not None:
            h_global_ord = torch.where(valid_ord.unsqueeze(-1), h_global_ord, torch.zeros_like(h_global_ord))

        triple_ord = torch.cat([h0_ord, h_local_ord, h_global_ord], dim=-1)
        if len(set(expert_ids)) == 1 and not any(use_e2_2ch):
            e0 = expert_ids[0]
            beta_ord = torch.sigmoid(self.expert_global_gate[e0](triple_ord))
            z_ord = (1.0 - beta_ord) * h_local_ord + beta_ord * h_global_ord + self.expert_ctx_lora[e0](triple_ord)
        elif len(set(expert_ids)) == 1 and all(use_e2_2ch):
            beta_ord = torch.sigmoid(self.e2_2ch_global_gate(triple_ord))
            z_ord = (1.0 - beta_ord) * h_local_ord + beta_ord * h_global_ord + self.e2_2ch_ctx_lora(triple_ord)
        else:
            z_ord_list: List[torch.Tensor] = []
            for bi in range(b):
                ei = expert_ids[bi]
                tc_i = triple_ord[bi]
                if use_e2_2ch[bi]:
                    beta_i = torch.sigmoid(self.e2_2ch_global_gate(tc_i))
                    z_ord_list.append((1.0 - beta_i) * h_local_ord[bi] + beta_i * h_global_ord[bi] + self.e2_2ch_ctx_lora(tc_i))
                else:
                    beta_i = torch.sigmoid(self.expert_global_gate[ei](tc_i))
                    z_ord_list.append((1.0 - beta_i) * h_local_ord[bi] + beta_i * h_global_ord[bi] + self.expert_ctx_lora[ei](tc_i))
            z_ord = torch.stack(z_ord_list, dim=0)

        if valid_ord is not None:
            z_ord = torch.where(valid_ord.unsqueeze(-1), z_ord, torch.zeros_like(z_ord))
            denom = valid_ord.sum(dim=1, keepdim=True).clamp(min=1).to(z_ord.dtype)
            z_mean = z_ord.sum(dim=1) / denom
        else:
            z_mean = z_ord.mean(dim=1)

        if inv_perm is not None:
            ip_d = inv_perm.unsqueeze(-1).expand(b, n, self.d_model)
            z = torch.gather(z_ord, 1, ip_d)
            h_local = torch.gather(h_local_ord, 1, ip_d)
            h_global = torch.gather(h_global_ord, 1, ip_d)
        else:
            z, h_local, h_global = z_ord, h_local_ord, h_global_ord

        head_keys = ("tier1", "tier2", "tier2_5part", "tier3_merged", "tier3", "tier4_extended", "tier5_granular")
        h_dicts: List[Dict[str, torch.Tensor]] = []
        for bi in range(b):
            ei = expert_ids[bi]
            do_couple = self.apply_hierarchical_coupling and (ei == 12)
            id50_bi: Optional[torch.Tensor] = None
            if do_couple and mask_unidentifiable_t5 and fl_ids is not None:
                mset_bi = {
                    int(x)
                    for x in fl_ids[bi].reshape(-1).detach().cpu().tolist()
                    if 0 <= int(x) < PAD_TOKEN_ID_V12
                }
                if mset_bi:
                    id50_bi = compute_panel_identifiability_mask_v12(mset_bi)
            head_mod = self.e2_2ch_heads if use_e2_2ch[bi] else self.expert_heads[ei]
            hd_i = head_mod(
                z[bi], ant_skip=ant_skip[bi], apply_coupling=do_couple, panel_id_mask_50=id50_bi
            )
            use_nk_rule = self.apply_heuristic_nk_cd3_rule if apply_heuristic_nk_cd3_rule is None else bool(apply_heuristic_nk_cd3_rule)
            if use_nk_rule and do_couple and fl_vals is not None and fl_ids is not None and fl_vals.dim() == 4 and fl_vals.shape[-1] == 4 and n >= 32:
                ids_row_t = fl_ids[bi, 0] if fl_ids.dim() == 3 else fl_ids[bi]
                ids_bi = ids_row_t.reshape(-1).detach().cpu().tolist()
                jm_bi = {int(m): j for j, m in enumerate(ids_bi) if 0 <= int(m) < PAD_TOKEN_ID_V12}
                if 2 in jm_bi and 7 in jm_bi:
                    u_bi = fl_vals[bi].float()
                    if valid is not None:
                        val_bi = valid[bi]
                        p3_valid = u_bi[val_bi, jm_bi[2], 2] if bool(val_bi.any().item()) else u_bi[:, jm_bi[2], 2]
                    else:
                        p3_valid = u_bi[:, jm_bi[2], 2]
                    p3_bi = u_bi[:, jm_bi[2], 2]
                    if p3_valid.numel() >= 32 and float((p3_valid > 0.55).float().mean().item()) > 0.04 and float((p3_valid < 0.25).float().mean().item()) > 0.04:
                        p56_bi, z56_bi = u_bi[:, jm_bi[7], 2], u_bi[:, jm_bi[7], 0]
                        p16_bi = u_bi[:, jm_bi[10], 2] if 10 in jm_bi else torch.zeros_like(p3_bi)
                        p19_bi = torch.maximum(
                            u_bi[:, jm_bi[6], 2] if 6 in jm_bi else torch.zeros_like(p3_bi),
                            u_bi[:, jm_bi[9], 2] if 9 in jm_bi else torch.zeros_like(p3_bi),
                        )
                        p14_bi = u_bi[:, jm_bi[5], 2] if 5 in jm_bi else torch.zeros_like(p3_bi)
                        z15_bi = u_bi[:, jm_bi[11], 0] if 11 in jm_bi else torch.full_like(p3_bi, -2.0)
                        ssc_bi = scatter_18d[bi, :, 3].float()
                        w_neg3 = torch.sigmoid(10.0 * (0.22 - p3_bi))
                        w_56p = torch.maximum(
                            torch.maximum(torch.sigmoid(10.0 * (p56_bi - 0.45)), torch.sigmoid(3.5 * (z56_bi - 1.65))),
                            torch.sigmoid(10.0 * (p16_bi - 0.65)) * torch.sigmoid(4.0 * (0.65 - ssc_bi)),
                        )
                        w_nk = (
                            w_neg3
                            * w_56p
                            * torch.sigmoid(10.0 * (0.24 - p19_bi))
                            * torch.sigmoid(10.0 * (0.24 - p14_bi))
                            * torch.sigmoid(2.5 * (1.6 - z15_bi))
                            * torch.sigmoid(3.5 * (0.95 - ssc_bi))
                        )
                        l3_adj = hd_i["tier3"].clone()
                        dt_l = l3_adj.dtype
                        l3_adj[:, 0] = l3_adj[:, 0] - (6.0 * w_neg3).to(dt_l)
                        l3_adj[:, 1] = l3_adj[:, 1] - (6.0 * w_neg3).to(dt_l)
                        l3_adj[:, 3] = l3_adj[:, 3] + (7.5 * w_nk).to(dt_l)
                        l3_adj[:, 4] = l3_adj[:, 4] - (4.5 * w_nk).to(dt_l)
                        hd_i["tier3"] = l3_adj
                        a4_bi = float(torch.sigmoid(head_mod.couple_t4_logit).item()) if not self.training else torch.sigmoid(head_mod.couple_t4_logit)
                        a5_bi = float(torch.sigmoid(head_mod.couple_t5_logit).item()) if not self.training else torch.sigmoid(head_mod.couple_t5_logit)
                        c_t4, c_t5 = couple_hierarchical_logits_v12(
                            hd_i["tier2_5part"], l3_adj, hd_i["tier4_raw"],
                            logits_t5gran=hd_i["tier5_raw"], alpha_parent=a4_bi, alpha_t5_parent=a5_bi, panel_id_mask_50=id50_bi,
                        )
                        hd_i["tier4_extended"] = c_t4
                        if c_t5 is not None:
                            hd_i["tier5_granular"] = c_t5
            if ei == 12:
                hd_i["tier3_merged"] = _rollup_t3_to_t3m_logits(hd_i["tier3"])
            h_dicts.append(hd_i)
        heads_out = {k: torch.stack([hd[k] for hd in h_dicts], dim=0) for k in head_keys}

        if valid is not None:
            m3_mask = valid.unsqueeze(-1)
            for k in head_keys:
                heads_out[k] = torch.where(m3_mask, heads_out[k], torch.zeros_like(heads_out[k]))

        tube_ctx = torch.cat([anc1.mean(dim=1), anc2.mean(dim=1), z_mean], dim=-1)
        spec_out = self.specimen_head(tube_ctx)
        specimen_logits = spec_out[:, :2]
        qc_anomaly_logit = spec_out[:, 2:]
        routed_tensor = torch.tensor(expert_ids, dtype=torch.long, device=scatter_18d.device)

        extra_ret: Dict[str, torch.Tensor] = {}
        if return_ssl_recon:
            recon = self.ssl_scatter_recon_head(z)
            extra_ret["ssl_scatter_recon"] = recon.squeeze(0) if not has_bag else recon

        if not has_bag:
            return {
                **{k: heads_out[k].squeeze(0) for k in head_keys},
                "embeddings": z.squeeze(0),
                "h0": h0.squeeze(0),
                "ant_skip": ant_skip.squeeze(0),
                "h_local": h_local.squeeze(0),
                "h_global": h_global.squeeze(0),
                "specimen_logits": specimen_logits.squeeze(0),
                "qc_anomaly_logit": qc_anomaly_logit.squeeze(0),
                "routed_expert_id": routed_tensor.squeeze(0),
                **extra_ret,
            }

        return {
            **{k: heads_out[k] for k in head_keys},
            "embeddings": z,
            "h0": h0,
            "ant_skip": ant_skip,
            "h_local": h_local,
            "h_global": h_global,
            "specimen_logits": specimen_logits,
            "qc_anomaly_logit": qc_anomaly_logit,
            "routed_expert_id": routed_tensor,
            **extra_ret,
        }
