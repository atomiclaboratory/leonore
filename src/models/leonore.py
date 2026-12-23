from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.models.set_transformer import (
    CORE_SCAT_INDICES,
    ExpertLoRAAdapterV12,
    ISABV12,
    TiledKNNDensityAttentionV12,
    WIDTH_SCAT_INDICES,
    _rollup_t3_to_t3m_logits,
    compute_canonical_morton_order,
)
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

CORE_LINEAGE_GRAN_IDS_R2: Tuple[int, ...] = tuple(list(range(21)) + [30, 54, 55, 56, 58, 59])
_DEFAULT_SEM_EMB_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "v12_r2" / "manifests" / "marker_semantic_embeddings_r2.pt"


def _load_default_semantic_table(sem_dim: int = 64, sem_path: Optional[Path] = None) -> torch.Tensor:
    p = sem_path or _DEFAULT_SEM_EMB_PATH
    if p.is_file():
        payload = torch.load(p, map_location="cpu", weights_only=False)
        tab = payload.get("semantic_table")
        if isinstance(tab, torch.Tensor) and tab.shape == (V12_VOCAB_SIZE + 1, sem_dim):
            return tab.float().clone()
    return torch.zeros((V12_VOCAB_SIZE + 1, sem_dim), dtype=torch.float32)


class MultiScaleSemanticTokenizerR2(nn.Module):

    def __init__(
        self,
        num_scatter: int = 18,
        num_frequencies: int = 32,
        num_ms_frequencies: int = 16,
        fl_dim: int = 5,
        vocab_size: int = V12_VOCAB_SIZE,
        bio_prior_dim: int = 32,
        sem_prior_dim: int = 64,
        d_model: int = 384,
        sem_emb_path: Optional[Path] = None,
    ):
        super().__init__()
        self.num_scatter = num_scatter
        self.num_frequencies = num_frequencies
        self.num_ms_frequencies = num_ms_frequencies
        self.fl_dim = fl_dim
        self.vocab_size = vocab_size
        self.bio_prior_dim = bio_prior_dim
        self.sem_prior_dim = sem_prior_dim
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

        self.fl_ms_freqs = nn.Parameter(torch.randn(fl_dim, num_ms_frequencies) * 0.12)
        ms_in_dim = fl_dim + 2 * fl_dim * num_ms_frequencies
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

        sem_tab = _load_default_semantic_table(sem_dim=sem_prior_dim, sem_path=sem_emb_path)
        self.register_buffer("sem_priors", sem_tab, persistent=True)
        self.sem_prior_proj = nn.Linear(sem_prior_dim, d_model, bias=False)
        nn.init.normal_(self.sem_prior_proj.weight, std=0.02)

        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.token_attn_scorer = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
        )

    @staticmethod
    def ensure_5d_fl(fl_flat: torch.Tensor) -> torch.Tensor:
        if fl_flat.dim() == 3 and fl_flat.shape[-1] == 5:
            return fl_flat
        if fl_flat.dim() == 3 and fl_flat.shape[-1] == 4:
            hw = ((fl_flat[..., 1:2] - 0.45) / 1.25).clamp(-2.0, 4.5)
            return torch.cat([fl_flat, hw], dim=-1)
        if fl_flat.dim() == 2:
            v = fl_flat
            p_approx = torch.sigmoid(2.2 * (v - 0.95))
            r_approx = (v * 0.85).clamp(-3.5, 3.5)
            hw = ((v - 0.45) / 1.25).clamp(-2.0, 4.5)
            return torch.stack([v, v, p_approx, r_approx, hw], dim=-1)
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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ids_clamped = fl_ids_flat.clamp(0, PAD_TOKEN_ID_V12).long()
        pad_mask = ids_clamped == PAD_TOKEN_ID_V12

        u5 = self.ensure_5d_fl(fl_flat)
        u5_clean = torch.where(pad_mask.unsqueeze(-1), torch.zeros_like(u5), u5)

        v_anc = u5_clean[..., 1:2]
        ang_a = (2.0 * math.pi) * (v_anc * self.fl_freqs.view(1, 1, -1))
        feat_a = torch.cat([v_anc, torch.sin(ang_a), torch.cos(ang_a)], dim=-1)
        val_anc = self.fl_val_proj(feat_a)

        m_sz, k_sz, _ = u5_clean.shape
        ang_ms = (2.0 * math.pi) * (u5_clean.unsqueeze(-1) * self.fl_ms_freqs.view(1, 1, self.fl_dim, -1))
        ang_ms_flat = ang_ms.reshape(m_sz, k_sz, self.fl_dim * self.num_ms_frequencies)
        feat_ms = torch.cat([u5_clean, torch.sin(ang_ms_flat), torch.cos(ang_ms_flat)], dim=-1)
        val_ms = self.fl_ms_proj(feat_ms)

        val_h = val_anc + val_ms
        m_emb = self.marker_embed(ids_clamped)
        bio_emb = self.bio_prior_proj(self.bio_priors[ids_clamped].to(val_h.dtype))
        sem_emb = self.sem_prior_proj(self.sem_priors[ids_clamped].to(val_h.dtype))
        gamma = self.marker_film_gamma(ids_clamped)

        tokens_fl = (1.0 + gamma) * val_h + m_emb + bio_emb + sem_emb
        tokens_fl = torch.where(pad_mask.unsqueeze(-1), torch.zeros_like(tokens_fl), tokens_fl)

        scores = self.token_attn_scorer(tokens_fl).squeeze(-1)
        scores = scores.masked_fill(pad_mask, -1e4)
        has_any = (~pad_mask).any(dim=1, keepdim=True)
        attn_w = torch.where(has_any, F.softmax(scores.float(), dim=1), torch.zeros_like(scores.float())).to(tokens_fl.dtype)
        fl_pooled = (tokens_fl * attn_w.unsqueeze(-1)).sum(dim=1)
        return tokens_fl, pad_mask, fl_pooled


class SplitCoreExtendedAntigenSkipR2(nn.Module):

    def __init__(self, vocab_size: int = V12_VOCAB_SIZE, d_model: int = 384):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.register_buffer("core_ids", torch.tensor(CORE_LINEAGE_GRAN_IDS_R2, dtype=torch.long), persistent=False)
        self.n_core = len(CORE_LINEAGE_GRAN_IDS_R2)

        self.core_proj = nn.Sequential(
            nn.Linear(self.n_core * 6, d_model, bias=False),
            nn.GELU(),
            nn.Linear(d_model, d_model, bias=False),
        )
        self.ext_proj = nn.Sequential(
            nn.Linear(vocab_size * 6, d_model, bias=False),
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
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if fv_c is None or fi_c is None or fi_c.shape[-1] == 0:
            z0 = torch.zeros((mc, self.d_model), dtype=dtype, device=device)
            return z0, z0

        ids_clamped = fi_c.clamp(0, PAD_TOKEN_ID_V12).long()
        act = ids_clamped < self.vocab_size
        if not bool(act.any()):
            z0 = torch.zeros((mc, self.d_model), dtype=dtype, device=device)
            return z0, z0

        u5 = MultiScaleSemanticTokenizerR2.ensure_5d_fl(fv_c)
        pres = act.to(u5.dtype).unsqueeze(-1)
        desc6 = torch.cat(
            [
                pres,
                u5[..., 0:2] * pres,
                (2.0 * u5[..., 2:3] - 1.0) * pres,
                u5[..., 3:5] * pres,
            ],
            dim=-1,
        )

        bank = torch.zeros((mc, self.vocab_size + 1, 6), dtype=u5.dtype, device=device)
        idx_exp = ids_clamped.unsqueeze(-1).expand(-1, -1, 6)
        bank.scatter_reduce_(1, idx_exp, desc6, reduce="amax", include_self=False)

        core_flat = bank[:, self.core_ids, :].reshape(mc, self.n_core * 6)
        ext_flat = bank[:, : self.vocab_size, :].reshape(mc, self.vocab_size * 6)
        return self.core_proj(core_flat).to(dtype), self.ext_proj(ext_flat).to(dtype)


class DualResExpert7TierHeadBankR2(nn.Module):

    def __init__(self, d_model: int = 384, init_couple_logit: float = 1.60, dropout: float = 0.05):
        super().__init__()
        self.core_gate_logit = nn.Parameter(torch.tensor(0.85))
        self.ext_gate_coarse = nn.Parameter(torch.tensor(0.0))
        self.ext_gate_fine_logit = nn.Parameter(torch.tensor(0.85))

        self.conjunction_mlp = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.fine_norm = nn.LayerNorm(3 * d_model)
        self.fine_swiglu_v = nn.Linear(3 * d_model, d_model)
        self.fine_swiglu_g = nn.Linear(3 * d_model, d_model)
        self.fine_drop = nn.Dropout(dropout)
        self.fine_out = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.fine_out.weight)
        nn.init.zeros_(self.fine_out.bias)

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
        ant_core: Optional[torch.Tensor] = None,
        ant_ext: Optional[torch.Tensor] = None,
        apply_coupling: bool = True,
        panel_id_mask_50: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        g_core = torch.sigmoid(self.core_gate_logit).to(z.dtype)
        g_ext_c = torch.tanh(self.ext_gate_coarse).to(z.dtype)
        g_ext_f = torch.sigmoid(self.ext_gate_fine_logit).to(z.dtype)

        ac = ant_core if ant_core is not None else torch.zeros_like(z)
        ae = ant_ext if ant_ext is not None else torch.zeros_like(z)

        z_coarse = z + g_core * ac + g_ext_c * ae
        h_coarse = z_coarse + self.conjunction_mlp(z_coarse)

        fine_cat = self.fine_norm(torch.cat([h_coarse, ac, g_ext_f * ae], dim=-1))
        h_fine = h_coarse + self.fine_out(self.fine_drop(F.silu(self.fine_swiglu_g(fine_cat)) * self.fine_swiglu_v(fine_cat)))

        l_t1 = self.head_tier1(h_coarse)
        l_t2 = self.head_tier2(h_coarse)
        l_5p = self.head_tier2_5part(h_coarse)
        l_t3m = self.head_tier3_merged(h_coarse)
        l_t3 = self.head_tier3(h_coarse)
        raw_t4 = self.head_tier4_extended(h_fine)
        raw_t5 = self.head_tier5_granular(h_fine)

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


class LeonoreV12R2(nn.Module):

    def __init__(
        self,
        d_model: int = 384,
        nhead: int = 6,
        num_intra_layers: int = 4,
        dim_feedforward: Optional[int] = None,
        dropout: float = 0.06,
        num_frequencies: int = 32,
        fl_dim: int = 5,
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
        sem_emb_path: Optional[Path] = None,
    ):
        super().__init__()
        self.arch_version = "v12_r2"
        self.d_model = d_model
        self.nhead = nhead
        self.num_intra_layers = num_intra_layers
        self.dim_feedforward = dim_feedforward or (d_model * 2)
        self.fl_dim = fl_dim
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

        self.tokenizer = MultiScaleSemanticTokenizerR2(
            num_scatter=18,
            num_frequencies=num_frequencies,
            num_ms_frequencies=16,
            fl_dim=fl_dim,
            vocab_size=V12_VOCAB_SIZE,
            bio_prior_dim=32,
            sem_prior_dim=64,
            d_model=d_model,
            sem_emb_path=sem_emb_path,
        )
        self.antigen_skip = SplitCoreExtendedAntigenSkipR2(vocab_size=V12_VOCAB_SIZE, d_model=d_model)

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

        self.local_isab = ISABV12(m_local, d_model=d_model, nhead=nhead, dim_feedforward=self.dim_feedforward, dropout=dropout)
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
        self.expert_global_gate = nn.ModuleList([nn.Linear(3 * d_model, d_model) for _ in range(num_experts)])
        for e_idx, g_lin in enumerate(self.expert_global_gate):
            nn.init.zeros_(g_lin.weight)
            init_b = 1.6 if e_idx == 12 else (-0.8 if e_idx in (4, 6, 8, 10, 11) else -3.5)
            nn.init.constant_(g_lin.bias, init_b)

        self.expert_heads = nn.ModuleList([
            DualResExpert7TierHeadBankR2(d_model=d_model, init_couple_logit=(1.60 if e_idx == 12 else -4.0), dropout=dropout)
            for e_idx in range(num_experts)
        ])

        self.e2_2ch_cell_lora = ExpertLoRAAdapterV12(2 * d_model, d_model, rank=lora_rank, alpha=float(lora_rank), dropout=dropout)
        self.e2_2ch_ctx_lora = ExpertLoRAAdapterV12(3 * d_model, d_model, rank=lora_rank, alpha=float(lora_rank), dropout=dropout)
        self.e2_2ch_global_gate = nn.Linear(3 * d_model, d_model)
        nn.init.zeros_(self.e2_2ch_global_gate.weight)
        nn.init.constant_(self.e2_2ch_global_gate.bias, -3.5)
        self.e2_2ch_heads = DualResExpert7TierHeadBankR2(d_model=d_model, init_couple_logit=-4.0, dropout=dropout)

        self.specimen_head = nn.Sequential(
            nn.LayerNorm(3 * d_model),
            nn.Linear(3 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 3),
        )
        self.specimen_comp_head = nn.Sequential(
            nn.Linear(8, 32),
            nn.GELU(),
            nn.Linear(32, 3),
        )
        nn.init.zeros_(self.specimen_comp_head[-1].weight)
        nn.init.zeros_(self.specimen_comp_head[-1].bias)
        self.e0_specimen_head = nn.Sequential(
            nn.LayerNorm(3 * d_model),
            nn.Linear(3 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 3),
        )
        self.register_buffer(
            "e0_scat_q_grid",
            torch.tensor([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95], dtype=torch.float32),
            persistent=False,
        )
        self.e0_spec_dist_head = nn.Sequential(
            nn.LayerNorm(4 * d_model + 7 * 18 + 18),
            nn.Linear(4 * d_model + 7 * 18 + 18, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 3),
        )
        nn.init.zeros_(self.e0_spec_dist_head[-1].weight)
        nn.init.zeros_(self.e0_spec_dist_head[-1].bias)
        self.e0_tube_cond = nn.Sequential(
            nn.LayerNorm(3 * d_model + 3),
            nn.Linear(3 * d_model + 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        nn.init.zeros_(self.e0_tube_cond[-1].weight)
        nn.init.zeros_(self.e0_tube_cond[-1].bias)
        self.e0_spec_t2_bias = nn.Linear(3, 3, bias=False)
        nn.init.zeros_(self.e0_spec_t2_bias.weight)
        self.e0_spec_5p_bias = nn.Linear(3, 5, bias=False)
        nn.init.zeros_(self.e0_spec_5p_bias.weight)
        self.e0_pbmc_heads = DualResExpert7TierHeadBankR2(d_model=d_model, init_couple_logit=-4.0, dropout=dropout)

        self.ssl_scatter_recon_head = nn.Linear(d_model, 18)
        self.apply_heuristic_nk_cd3_rule: bool = False

    def load_warmstart_from_v12(self, v12_sd: Dict[str, torch.Tensor]) -> Dict[str, int]:
        own = self.state_dict()
        loaded = 0
        partial = 0
        for k, v in v12_sd.items():
            if k in own and own[k].shape == v.shape:
                own[k].copy_(v)
                loaded += 1
            elif k == "tokenizer.fl_ms_freqs" and "tokenizer.fl_ms_freqs" in own:
                own[k][:4].copy_(v)
                partial += 1
            elif k.endswith(".ant_gate_logit"):
                k_new = k.replace(".ant_gate_logit", ".core_gate_logit")
                if k_new in own:
                    own[k_new].copy_(v)
                    partial += 1
            if k.startswith("specimen_head."):
                k_e0 = "e0_" + k
                if k_e0 in own and own[k_e0].shape == v.shape:
                    own[k_e0].copy_(v)
                    partial += 1
        self.load_state_dict(own, strict=True)
        return {"exact_matched_tensors": loaded, "partial_warmstart_tensors": partial, "total_r2_tensors": len(own)}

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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n, _ = scatter_18d.shape
        total_m = b * n
        scat_flat = scatter_18d.reshape(total_m, 18)

        if scatter_obs_mask is not None:
            obs_b = scatter_obs_mask.bool().clone() if scatter_obs_mask.dim() == 2 else scatter_obs_mask[:, 0, :].bool().clone()
        else:
            obs_b = torch.ones((b, 18), dtype=torch.bool, device=scatter_18d.device)

        if self.training and self.width_dropout_p > 0.0:
            drop_w = torch.rand((b,), device=scatter_18d.device) < self.width_dropout_p
            if bool(drop_w.any()):
                drop_rows = torch.where(drop_w)[0].unsqueeze(1)
                obs_b[drop_rows, self.width_scat_idx.unsqueeze(0)] = False

        if scatter_obs_mask is not None and scatter_obs_mask.dim() == 3:
            obs_flat = (scatter_obs_mask.bool() & obs_b.unsqueeze(1)).reshape(total_m, 18)
        else:
            obs_flat = obs_b.unsqueeze(1).expand(b, n, 18).reshape(total_m, 18)

        has_fl = (fl_vals is not None) and (fl_ids is not None) and (fl_ids.shape[-1] > 0)
        if has_fl and fl_vals is not None and fl_ids is not None:
            if fl_ids.dim() == 2:
                act_m = fl_ids < PAD_TOKEN_ID_V12
                k_eff = int(act_m.sum(dim=-1).max().item())
                if k_eff == 0:
                    has_fl = False
                    fl_v_flat, fl_id_flat = None, None
                else:
                    id_sort_key = torch.where(act_m, fl_ids.long(), torch.full_like(fl_ids.long(), PAD_TOKEN_ID_V12 + 1))
                    _, perm_idx = torch.sort(id_sort_key, dim=1, stable=True)
                    perm_k = perm_idx[:, :k_eff]
                    fl_ids_c = torch.gather(fl_ids, 1, perm_k)
                    if fl_vals.dim() == 4:
                        d_fl = fl_vals.shape[-1]
                        p4 = perm_k[:, None, :, None].expand(b, n, k_eff, d_fl)
                        fl_vals_c = torch.gather(fl_vals, 2, p4)
                        fl_v_flat = fl_vals_c.reshape(total_m, k_eff, d_fl)
                    else:
                        p3 = perm_k[:, None, :].expand(b, n, k_eff)
                        fl_vals_c = torch.gather(fl_vals, 2, p3)
                        fl_v_flat = fl_vals_c.reshape(total_m, k_eff)
                    fl_id_flat = fl_ids_c.unsqueeze(1).expand(b, n, k_eff).reshape(total_m, k_eff)
            else:
                k = fl_ids.shape[-1]
                fl_v_flat = fl_vals.reshape(total_m, k, fl_vals.shape[-1]) if fl_vals.dim() == 4 else fl_vals.reshape(total_m, k)
                fl_id_flat = fl_ids.reshape(total_m, k)
        else:
            fl_v_flat, fl_id_flat = None, None

        chunk_sz = max(256, self.intra_chunk_cells)
        use_ckpt = self.training and torch.is_grad_enabled()
        rep_chunks, fl_chunks, core_chunks, ext_chunks = [], [], [], []

        def _chunk_fn(
            sc_c: torch.Tensor,
            ob_c: torch.Tensor,
            fv_c: Optional[torch.Tensor],
            fi_c: Optional[torch.Tensor],
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            mc = sc_c.shape[0]
            w_gate = torch.sigmoid(self.width_gate_logit)
            tok_s = self.tokenizer.encode_scatter(sc_c, ob_c)
            cls_c = self.tokenizer.cls_token.expand(mc, 1, self.d_model).to(tok_s.dtype)

            if fv_c is not None and fi_c is not None:
                tok_f, pad_f, fl_pool_c = self.tokenizer.encode_fluorescence(fv_c, fi_c)
                fl_s_c = fl_pool_c.to(scatter_18d.dtype)
                ant_core_c, ant_ext_c = self.antigen_skip.encode_flat_chunk(fv_c, fi_c, mc, scatter_18d.dtype, sc_c.device)

                seq = torch.cat([cls_c, tok_s, tok_f.to(tok_s.dtype)], dim=1)
                if bool(pad_f.any()):
                    kpm = torch.cat([torch.zeros((mc, 19), dtype=torch.bool, device=seq.device), pad_f], dim=1)
                else:
                    kpm = None
            else:
                z0 = torch.zeros((mc, self.d_model), dtype=scatter_18d.dtype, device=sc_c.device)
                fl_s_c, ant_core_c, ant_ext_c = z0, z0, z0
                seq = torch.cat([cls_c, tok_s], dim=1)
                kpm = None

            enc = self.intra_norm(self.intra_encoder(seq, src_key_padding_mask=kpm))

            sc_masked = torch.where(ob_c, sc_c, torch.zeros_like(sc_c))
            ob_f = ob_c.to(sc_c.dtype)
            core_in = torch.cat([sc_masked[:, self.core_scat_idx], ob_f[:, self.core_scat_idx]], dim=-1)
            width_in = torch.cat([sc_masked[:, self.width_scat_idx], ob_f[:, self.width_scat_idx]], dim=-1)

            skip_vec = self.scatter_core_skip(core_in) + w_gate.to(sc_c.dtype) * self.scatter_width_skip(width_in)
            rep_c = (enc[:, 0, :] + 0.25 * skip_vec.to(enc.dtype)).to(scatter_18d.dtype)
            return rep_c, fl_s_c, ant_core_c, ant_ext_c

        for st in range(0, total_m, chunk_sz):
            en = min(st + chunk_sz, total_m)
            sc_c = scat_flat[st:en]
            ob_c = obs_flat[st:en]
            fv_c = fl_v_flat[st:en] if (has_fl and fl_v_flat is not None) else None
            fi_c = fl_id_flat[st:en] if (has_fl and fl_id_flat is not None) else None
            if use_ckpt:
                rep_c, fl_s_c, ac_c, ae_c = checkpoint(_chunk_fn, sc_c, ob_c, fv_c, fi_c, use_reentrant=False)
            else:
                rep_c, fl_s_c, ac_c, ae_c = _chunk_fn(sc_c, ob_c, fv_c, fi_c)
            rep_chunks.append(rep_c)
            fl_chunks.append(fl_s_c)
            core_chunks.append(ac_c)
            ext_chunks.append(ae_c)

        return (
            torch.cat(rep_chunks, dim=0).view(b, n, self.d_model),
            torch.cat(fl_chunks, dim=0).view(b, n, self.d_model),
            torch.cat(core_chunks, dim=0).view(b, n, self.d_model),
            torch.cat(ext_chunks, dim=0).view(b, n, self.d_model),
        )

    def _compute_local_window_context(self, h0: torch.Tensor, coords: torch.Tensor, valid: Optional[torch.Tensor]) -> torch.Tensor:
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
            v_p = F.pad(valid if valid is not None else torch.ones((b, n), dtype=torch.bool, device=h0.device), (0, pad_len), value=False)
        else:
            h_p, c_p, v_p = h0, coords, valid

        num_win = n_pad // w
        bw = b * num_win
        h_win = h_p.view(b, w, num_win, d).transpose(1, 2).contiguous().view(bw, w, d)
        c_win = c_p.view(b, w, num_win, coords.shape[-1]).transpose(1, 2).contiguous().view(bw, w, coords.shape[-1])
        v_win = v_p.view(b, w, num_win).transpose(1, 2).contiguous().view(bw, w) if v_p is not None else None

        if (not torch.is_grad_enabled()) and bw > 32:
            hl_w = torch.empty_like(h_win)
            for ws in range(0, bw, 32):
                we = min(ws + 32, bw)
                vw_c = v_win[ws:we] if v_win is not None else None
                hw_c, _ = self.local_isab(h_win[ws:we], attention_mask=vw_c)
                hl_w[ws:we] = self.local_knn_attn(hw_c, c_win[ws:we], attention_mask=vw_c).to(hl_w.dtype)
        else:
            hl_w, _ = self.local_isab(h_win, attention_mask=v_win)
            hl_w = self.local_knn_attn(hl_w, c_win, attention_mask=v_win)
        hl = hl_w.view(b, num_win, w, d).transpose(1, 2).contiguous().view(b, n_pad, d)[:, :n, :]
        if valid is not None:
            hl = torch.where(valid.unsqueeze(-1), hl, torch.zeros_like(hl))
        return hl

    def _compute_global_context_scalable(self, h0: torch.Tensor, coords: torch.Tensor, valid: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n, _ = h0.shape
        c_max = self.max_global_cover_cells
        if n <= c_max:
            g1, anc1 = self.isab_tier1(h0, attention_mask=valid)
            g2, anc2 = self.isab_tier2(g1, attention_mask=valid)
            g3, _ = self.isab_tier3(g2, attention_mask=valid)
            h_glob = self.knn_attn(g3, coords, attention_mask=valid)
            return h_glob, anc1, anc2

        h_glob_out = torch.zeros_like(h0)
        anc1_list, anc2_list = [], []
        q_tile = 4096
        for bi in range(b):
            n_val = int(valid[bi].sum().item()) if valid is not None else n
            n_eff = max(1, n_val)
            if n_eff <= c_max:
                sub_h, sub_c = h0[bi : bi + 1, :n_eff], coords[bi : bi + 1, :n_eff]
                g1_b, a1_b = self.isab_tier1(sub_h, attention_mask=None)
                g2_b, a2_b = self.isab_tier2(g1_b, attention_mask=None)
                g3_b, _ = self.isab_tier3(g2_b, attention_mask=None)
                hg_b = self.knn_attn(g3_b, sub_c, attention_mask=None)
                h_glob_out[bi, :n_eff] = hg_b[0]
                anc1_list.append(a1_b[0]); anc2_list.append(a2_b[0])
                continue

            cover_np = np.linspace(0, n_eff - 1, c_max, dtype=np.float64).round().astype(np.int64)
            cover_idx = torch.from_numpy(cover_np).to(h0.device)
            h_cov, c_cov = h0[bi, cover_idx].unsqueeze(0), coords[bi, cover_idx].unsqueeze(0)
            g1_cov, a1_b = self.isab_tier1(h_cov, attention_mask=None)
            g2_cov, a2_b = self.isab_tier2(g1_cov, attention_mask=None)
            g3_cov, a3_b = self.isab_tier3(g2_cov, attention_mask=None)
            anc1_list.append(a1_b[0]); anc2_list.append(a2_b[0])

            knn_mod = self.knn_attn
            k_eff = max(1, min(knn_mod.k, c_max))
            proj_cov = knn_mod.msg_proj(g3_cov)
            c_cov_f = c_cov.float()
            for st in range(0, n_eff, q_tile):
                en = min(st + q_tile, n_eff)
                q_h, q_c = h0[bi : bi + 1, st:en], coords[bi : bi + 1, st:en]
                u1 = self.isab_tier1.mab2(q_h, a1_b)
                u2 = self.isab_tier2.mab2(u1, a2_b)
                u3 = self.isab_tier3.mab2(u2, a3_b)
                d_tile = torch.cdist(q_c.float(), c_cov_f)
                _, idx_tile = torch.topk(d_tile, k=k_eff, largest=False, dim=-1)
                msg_tile = proj_cov[0, idx_tile[0]].mean(dim=1).unsqueeze(0)
                g_t = torch.sigmoid(knn_mod.gate(torch.cat([u3, msg_tile], dim=-1)))
                h_glob_out[bi, st:en] = knn_mod.norm(u3 + g_t * msg_tile)[0].to(h0.dtype)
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

        h0_trunk, fl_sum, ant_core, ant_ext = self._encode_single_cells_chunked(
            scatter_18d, scatter_obs_mask, fl_vals, fl_ids
        )

        expert_ids = self.resolve_batch_expert_ids(b, fl_ids, force_expert_id=force_expert_id)
        if scatter_obs_mask is not None:
            obs_tube = scatter_obs_mask[:, 0, :].bool() if scatter_obs_mask.dim() == 3 else scatter_obs_mask.bool()
            use_e2_2ch = [(expert_ids[bi] == 2 and not bool(obs_tube[bi, [1, 2, 4, 5]].any().item())) for bi in range(b)]
        else:
            use_e2_2ch = [False] * b

        if (not torch.is_grad_enabled()) and n > 65536:
            h0 = torch.empty_like(h0_trunk)
            chunk_sz = 65536
            for bi in range(b):
                lora_mod = self.e2_2ch_cell_lora if use_e2_2ch[bi] else self.expert_cell_lora[expert_ids[bi]]
                for st in range(0, n, chunk_sz):
                    en = min(st + chunk_sz, n)
                    cl_in = torch.cat([h0_trunk[bi, st:en], fl_sum[bi, st:en]], dim=-1)
                    h0[bi, st:en] = h0_trunk[bi, st:en] + lora_mod(cl_in)
        else:
            cell_lora_in = torch.cat([h0_trunk, fl_sum], dim=-1)
            if len(set(expert_ids)) == 1 and not any(use_e2_2ch):
                h0 = h0_trunk + self.expert_cell_lora[expert_ids[0]](cell_lora_in)
            elif len(set(expert_ids)) == 1 and all(use_e2_2ch):
                h0 = h0_trunk + self.e2_2ch_cell_lora(cell_lora_in)
            else:
                h0 = torch.stack([
                    h0_trunk[bi] + (self.e2_2ch_cell_lora(cell_lora_in[bi]) if use_e2_2ch[bi] else self.expert_cell_lora[expert_ids[bi]](cell_lora_in[bi]))
                    for bi in range(b)
                ], dim=0)
            del cell_lora_in
        if (not return_ssl_recon) and (not torch.is_grad_enabled()):
            del h0_trunk

        if valid is not None:
            h0 = torch.where(valid.unsqueeze(-1), h0, torch.zeros_like(h0))
            ant_core = torch.where(valid.unsqueeze(-1), ant_core, torch.zeros_like(ant_core))
            ant_ext = torch.where(valid.unsqueeze(-1), ant_ext, torch.zeros_like(ant_ext))

        if coords is None:
            coords = scatter_18d[:, :, [0, 3]]

        fl_for_morton = fl_vals[..., :4] if (fl_vals is not None and fl_vals.dim() == 4 and fl_vals.shape[-1] == 5) else fl_vals
        if self.use_morton_equivariance and n > 1:
            perm, inv_perm = compute_canonical_morton_order(scatter_18d, fl_sum, valid, fl_vals=fl_for_morton, fl_ids=fl_ids)
            p_d = perm.unsqueeze(-1).expand(b, n, self.d_model)
            p_c = perm.unsqueeze(-1).expand(b, n, coords.shape[-1])
            h0_ord = torch.gather(h0, 1, p_d)
            coords_ord = torch.gather(coords, 1, p_c)
            valid_ord = torch.gather(valid, 1, perm) if valid is not None else None
            del p_d, p_c
        else:
            perm, inv_perm = None, None
            h0_ord, coords_ord, valid_ord = h0, coords, valid
        if not torch.is_grad_enabled():
            del fl_sum

        h_local_ord = self._compute_local_window_context(h0_ord, coords_ord, valid_ord)
        h_global_ord, anc1, anc2 = self._compute_global_context_scalable(h0_ord, coords_ord, valid_ord)
        if valid_ord is not None:
            h_global_ord = torch.where(valid_ord.unsqueeze(-1), h_global_ord, torch.zeros_like(h_global_ord))

        if (not torch.is_grad_enabled()) and n > 65536:
            z_ord = torch.empty_like(h0_ord)
            chunk_sz = 65536
            for bi in range(b):
                g_mod = self.e2_2ch_global_gate if use_e2_2ch[bi] else self.expert_global_gate[expert_ids[bi]]
                l_mod = self.e2_2ch_ctx_lora if use_e2_2ch[bi] else self.expert_ctx_lora[expert_ids[bi]]
                for st in range(0, n, chunk_sz):
                    en = min(st + chunk_sz, n)
                    tr_c = torch.cat([h0_ord[bi, st:en], h_local_ord[bi, st:en], h_global_ord[bi, st:en]], dim=-1)
                    beta_c = torch.sigmoid(g_mod(tr_c))
                    z_ord[bi, st:en] = (1.0 - beta_c) * h_local_ord[bi, st:en] + beta_c * h_global_ord[bi, st:en] + l_mod(tr_c)
        else:
            triple_ord = torch.cat([h0_ord, h_local_ord, h_global_ord], dim=-1)
            if len(set(expert_ids)) == 1 and not any(use_e2_2ch):
                e0 = expert_ids[0]
                beta_ord = torch.sigmoid(self.expert_global_gate[e0](triple_ord))
                z_ord = (1.0 - beta_ord) * h_local_ord + beta_ord * h_global_ord + self.expert_ctx_lora[e0](triple_ord)
            elif len(set(expert_ids)) == 1 and all(use_e2_2ch):
                beta_ord = torch.sigmoid(self.e2_2ch_global_gate(triple_ord))
                z_ord = (1.0 - beta_ord) * h_local_ord + beta_ord * h_global_ord + self.e2_2ch_ctx_lora(triple_ord)
            else:
                z_ord = torch.stack([
                    (1.0 - torch.sigmoid((self.e2_2ch_global_gate if use_e2_2ch[bi] else self.expert_global_gate[expert_ids[bi]])(triple_ord[bi]))) * h_local_ord[bi]
                    + torch.sigmoid((self.e2_2ch_global_gate if use_e2_2ch[bi] else self.expert_global_gate[expert_ids[bi]])(triple_ord[bi])) * h_global_ord[bi]
                    + (self.e2_2ch_ctx_lora if use_e2_2ch[bi] else self.expert_ctx_lora[expert_ids[bi]])(triple_ord[bi])
                    for bi in range(b)
                ], dim=0)
            del triple_ord

        if valid_ord is not None:
            z_ord = torch.where(valid_ord.unsqueeze(-1), z_ord, torch.zeros_like(z_ord))
            v_cnt = valid_ord.sum(dim=1, keepdim=True).clamp(min=1).to(z_ord.dtype)
            z_mean = z_ord.sum(dim=1) / v_cnt
            z_var = (torch.where(valid_ord.unsqueeze(-1), z_ord - z_mean.unsqueeze(1), torch.zeros_like(z_ord)).float().pow(2).sum(dim=1) / v_cnt.float()).clamp(min=1e-6)
            z_std = z_var.sqrt().to(z_ord.dtype)
        else:
            z_mean = z_ord.mean(dim=1)
            z_std = z_ord.float().var(dim=1, unbiased=False).clamp(min=1e-6).sqrt().to(z_ord.dtype)

        if inv_perm is not None:
            ip_d = inv_perm.unsqueeze(-1).expand(b, n, self.d_model)
            z = torch.gather(z_ord, 1, ip_d)
            h_local = torch.gather(h_local_ord, 1, ip_d)
            h_global = torch.gather(h_global_ord, 1, ip_d)
            del h0_ord, coords_ord, z_ord, h_local_ord, h_global_ord, ip_d, perm, inv_perm
        else:
            z, h_local, h_global = z_ord, h_local_ord, h_global_ord

        spec_ctx = torch.cat([anc1.mean(dim=1), anc2.mean(dim=1), z_mean], dim=-1)
        head_keys = ("tier1", "tier2", "tier2_5part", "tier3_merged", "tier3", "tier4_extended", "tier5_granular")
        head_dims = {
            "tier1": 3,
            "tier2": 3,
            "tier2_5part": 5,
            "tier3_merged": 5,
            "tier3": 6,
            "tier4_extended": 18,
            "tier5_granular": 50,
        }
        h_dicts: List[Dict[str, torch.Tensor]] = []
        spec_logits_list: List[torch.Tensor] = []
        tile_heads = (not torch.is_grad_enabled()) and (n > 65536)
        head_chunk = 65536
        for bi in range(b):
            ei = expert_ids[bi]
            do_couple = self.apply_hierarchical_coupling and (ei == 12)
            id50_bi: Optional[torch.Tensor] = None
            if do_couple and mask_unidentifiable_t5 and fl_ids is not None:
                mset_bi = {int(x) for x in fl_ids[bi].reshape(-1).detach().cpu().tolist() if 0 <= int(x) < PAD_TOKEN_ID_V12}
                if mset_bi:
                    id50_bi = compute_panel_identifiability_mask_v12(mset_bi)
            head_mod = self.e2_2ch_heads if use_e2_2ch[bi] else self.expert_heads[ei]
            if ei == 0:
                sc_bi = scatter_18d[bi][valid[bi]] if valid is not None and bool(valid[bi].any()) else scatter_18d[bi]
                obs_bi = (
                    obs_tube[bi].float()
                    if scatter_obs_mask is not None
                    else torch.ones(18, dtype=torch.float32, device=scatter_18d.device)
                )
                sc_sorted = torch.sort(sc_bi.float(), dim=0).values
                n_v = sc_sorted.shape[0]
                q_idx = (self.e0_scat_q_grid.to(sc_bi.device) * float(max(0, n_v - 1))).round().long().clamp(0, max(0, n_v - 1))
                q_bi = (sc_sorted[q_idx].clamp(-8.0, 8.0) * obs_bi.unsqueeze(0)).reshape(-1).to(z.dtype)
                del sc_sorted
                dist_ctx_bi = torch.cat([spec_ctx[bi], z_std[bi], q_bi, obs_bi.to(z.dtype)], dim=-1)
                sp_lg_bi = self.e0_specimen_head(spec_ctx[bi]) + self.e0_spec_dist_head(dist_ctx_bi)
                sp_pr_bi = F.softmax(sp_lg_bi.float(), dim=-1).to(z.dtype)
                tube_shift = self.e0_tube_cond(torch.cat([spec_ctx[bi], sp_pr_bi], dim=-1)).unsqueeze(0)
                t2_bias = self.e0_spec_t2_bias(sp_pr_bi).unsqueeze(0)
                t5p_bias = self.e0_spec_5p_bias(sp_pr_bi).unsqueeze(0)
                w_pb = torch.sigmoid(2.5 * (sp_lg_bi[1].float() - sp_lg_bi[0].float())).clamp(0.0, 1.0)
                if tile_heads:
                    hd_i = {hk: torch.empty((n, head_dims[hk]), dtype=z.dtype, device=z.device) for hk in head_keys}
                    for st in range(0, n, head_chunk):
                        en = min(st + head_chunk, n)
                        z_c = z[bi, st:en]
                        ac_c = ant_core[bi, st:en]
                        ae_c = ant_ext[bi, st:en]
                        hd_wb_c = head_mod(z_c + tube_shift, ant_core=ac_c, ant_ext=ae_c, apply_coupling=False, panel_id_mask_50=None)
                        hd_wb_c["tier2"] = hd_wb_c["tier2"] + t2_bias
                        hd_wb_c["tier2_5part"] = hd_wb_c["tier2_5part"] + t5p_bias
                        hd_pb_c = self.e0_pbmc_heads(z_c, ant_core=ac_c, ant_ext=ae_c, apply_coupling=False, panel_id_mask_50=None)
                        for hk in head_keys:
                            p_wb_h = F.softmax(hd_wb_c[hk].float(), dim=-1)
                            p_pb_h = F.softmax(hd_pb_c[hk].float(), dim=-1)
                            hd_i[hk][st:en] = torch.log(((1.0 - w_pb) * p_wb_h + w_pb * p_pb_h).clamp(min=1e-7)).to(z.dtype)
                else:
                    z_in_bi = z[bi] + tube_shift
                    hd_wb = head_mod(z_in_bi, ant_core=ant_core[bi], ant_ext=ant_ext[bi], apply_coupling=False, panel_id_mask_50=None)
                    hd_wb["tier2"] = hd_wb["tier2"] + t2_bias
                    hd_wb["tier2_5part"] = hd_wb["tier2_5part"] + t5p_bias
                    hd_pb = self.e0_pbmc_heads(z[bi], ant_core=ant_core[bi], ant_ext=ant_ext[bi], apply_coupling=False, panel_id_mask_50=None)
                    hd_i = {}
                    for hk in head_keys:
                        p_wb_h = F.softmax(hd_wb[hk].float(), dim=-1)
                        p_pb_h = F.softmax(hd_pb[hk].float(), dim=-1)
                        hd_i[hk] = torch.log(((1.0 - w_pb) * p_wb_h + w_pb * p_pb_h).clamp(min=1e-7)).to(z.dtype)
                spec_logits_list.append(sp_lg_bi)
            else:
                if tile_heads:
                    hd_i = {hk: torch.empty((n, head_dims[hk]), dtype=z.dtype, device=z.device) for hk in head_keys}
                    for st in range(0, n, head_chunk):
                        en = min(st + head_chunk, n)
                        hd_c = head_mod(
                            z[bi, st:en],
                            ant_core=ant_core[bi, st:en],
                            ant_ext=ant_ext[bi, st:en],
                            apply_coupling=do_couple,
                            panel_id_mask_50=id50_bi,
                        )
                        if do_couple:
                            hd_c["tier3_merged"] = _rollup_t3_to_t3m_logits(hd_c["tier3"])
                        for hk in head_keys:
                            hd_i[hk][st:en] = hd_c[hk].to(z.dtype)
                else:
                    hd_i = head_mod(z[bi], ant_core=ant_core[bi], ant_ext=ant_ext[bi], apply_coupling=do_couple, panel_id_mask_50=id50_bi)
                    if do_couple:
                        hd_i["tier3_merged"] = _rollup_t3_to_t3m_logits(hd_i["tier3"])
                p2_bi = F.softmax(hd_i["tier2"].float(), dim=-1)
                p5_bi = F.softmax(hd_i["tier2_5part"].float(), dim=-1)
                if valid is not None and bool(valid[bi].any()):
                    comp_8 = torch.cat([p2_bi[valid[bi]].mean(dim=0), p5_bi[valid[bi]].mean(dim=0)], dim=-1).to(z.dtype)
                else:
                    comp_8 = torch.cat([p2_bi.mean(dim=0), p5_bi.mean(dim=0)], dim=-1).to(z.dtype)
                spec_logits_list.append(self.specimen_head(spec_ctx[bi]) + self.specimen_comp_head(comp_8))
            h_dicts.append(hd_i)

        out: Dict[str, torch.Tensor] = {k: torch.stack([hd[k] for hd in h_dicts], dim=0) for k in head_keys}
        out["specimen_logits"] = torch.stack(spec_logits_list, dim=0)
        out["h0"] = h0
        out["h_local"] = h_local
        out["embeddings"] = z
        out["local_embeddings"] = h_local
        out["global_embeddings"] = h_global
        out["ant_core"] = ant_core
        out["ant_ext"] = ant_ext
        out["routed_expert_id"] = torch.tensor(expert_ids, dtype=torch.long, device=scatter_18d.device)
        if return_ssl_recon:
            out["ssl_scatter_recon"] = self.ssl_scatter_recon_head(h0_trunk)

        if not has_bag:
            for k in (*head_keys, "h0", "h_local", "embeddings", "local_embeddings", "global_embeddings", "ant_core", "ant_ext"):
                out[k] = out[k].squeeze(0)
            out["specimen_logits"] = out["specimen_logits"].squeeze(0)
            out["routed_expert_id"] = out["routed_expert_id"].squeeze(0)
            if return_ssl_recon:
                out["ssl_scatter_recon"] = out["ssl_scatter_recon"].squeeze(0)
        return out
