from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def adapt_layernorm_singleton_tta_r2(
    model: nn.Module,
    scatter_18d: torch.Tensor,
    fl_vals: Optional[torch.Tensor],
    fl_ids: Optional[torch.Tensor],
    scatter_obs_mask: Optional[torch.Tensor] = None,
    steps: int = 5,
    lr: float = 2.5e-4,
    conf_thr: float = 0.82,
    margin_thr: float = 0.45,
    force_expert_id: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    was_training = model.training
    ln_params: List[Tuple[str, nn.Parameter]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.LayerNorm):
            for pn, p in mod.named_parameters(recurse=False):
                ln_params.append((f"{name}.{pn}", p))

    if not ln_params or steps <= 0:
        model.eval()
        with torch.no_grad():
            return model(scatter_18d, fl_vals, fl_ids, scatter_obs_mask=scatter_obs_mask, force_expert_id=force_expert_id)

    orig_req = {n: p.requires_grad for n, p in model.named_parameters()}
    orig_ln = {n: p.detach().clone() for n, p in ln_params}

    for _, p in model.named_parameters():
        p.requires_grad = False
    adapt_list: List[nn.Parameter] = []
    for _, p in ln_params:
        p.requires_grad = True
        adapt_list.append(p)

    n_cells = scatter_18d.shape[1] if scatter_18d.dim() == 3 else scatter_18d.shape[0]
    has_bag = scatter_18d.dim() == 3
    sc_b = scatter_18d if has_bag else scatter_18d.unsqueeze(0)
    fv_b = fl_vals if (fl_vals is None or fl_vals.dim() == 4) else fl_vals.unsqueeze(0)
    fi_b = fl_ids if (fl_ids is None or fl_ids.dim() == 2) else fl_ids.unsqueeze(0)
    ob_b = scatter_obs_mask if (scatter_obs_mask is None or scatter_obs_mask.dim() == 2) else scatter_obs_mask.unsqueeze(0)

    if n_cells > 4096:
        idx_sub = torch.linspace(0, n_cells - 1, steps=4096, device=sc_b.device).long()
        sc_sub = sc_b[:, idx_sub, :]
        fv_sub = fv_b[:, idx_sub, :, :] if fv_b is not None else None
    else:
        sc_sub, fv_sub = sc_b, fv_b

    model.eval()
    with torch.no_grad():
        init_out = model(sc_sub, fv_sub, fi_b, scatter_obs_mask=ob_b, force_expert_id=force_expert_id)
        p_init_t3 = F.softmax(init_out["tier3"].float(), dim=-1).mean(dim=1).clamp(1e-4, 1.0)
        p_init_t4 = F.softmax(init_out["tier4_extended"].float(), dim=-1).mean(dim=1).clamp(1e-4, 1.0)

    opt = torch.optim.Adam(adapt_list, lr=lr)
    amp_dtype = torch.bfloat16 if (sc_b.is_cuda and torch.cuda.is_bf16_supported()) else torch.float16

    try:
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=sc_b.is_cuda):
                out = model(sc_sub, fv_sub, fi_b, scatter_obs_mask=ob_b, force_expert_id=force_expert_id)
                p3 = F.softmax(out["tier3"].float(), dim=-1)
                p4 = F.softmax(out["tier4_extended"].float(), dim=-1)

                top2_3, _ = torch.topk(p3, k=2, dim=-1)
                conf_m3 = (top2_3[..., 0] >= conf_thr) & ((top2_3[..., 0] - top2_3[..., 1]) >= margin_thr)
                ent3 = -(p3 * torch.log(p3.clamp(min=1e-7))).sum(dim=-1)
                loss_ent = ent3[conf_m3].mean() if bool(conf_m3.any()) else (ent3.mean() * 0.1)

                top2_4, _ = torch.topk(p4, k=2, dim=-1)
                conf_m4 = (top2_4[..., 0] >= (conf_thr - 0.08)) & ((top2_4[..., 0] - top2_4[..., 1]) >= (margin_thr - 0.10))
                ent4 = -(p4 * torch.log(p4.clamp(min=1e-7))).sum(dim=-1)
                loss_ent4 = ent4[conf_m4].mean() if bool(conf_m4.any()) else (ent4.mean() * 0.1)

                p_cur_t3 = p3.mean(dim=1).clamp(1e-4, 1.0)
                p_cur_t4 = p4.mean(dim=1).clamp(1e-4, 1.0)
                loss_div = F.kl_div(p_cur_t3.log(), p_init_t3, reduction="batchmean") + 0.5 * F.kl_div(p_cur_t4.log(), p_init_t4, reduction="batchmean")

                loss_excl = sc_sub.sum() * 0.0
                if fi_b is not None and fv_sub is not None:
                    ids_0 = fi_b[0].tolist()
                    if 2 in ids_0:
                        j3 = ids_0.index(2)
                        cd3_neg = (fv_sub[0, :, j3, 0] < -0.15) & (fv_sub[0, :, j3, 2] < 0.12) & (fv_sub[0, :, j3, 1] < 0.15)
                        if int(cd3_neg.sum()) >= 8:
                            bleed = (p3[0, cd3_neg, 0] + p3[0, cd3_neg, 1]).clamp(0.0, 0.999)
                            loss_excl = (-torch.log(1.0 - bleed)).mean()

                loss_reg = sum(((p - orig_ln[nm]) ** 2).mean() for nm, p in ln_params) / max(1, len(ln_params))
                loss = 0.6 * loss_ent + 0.4 * loss_ent4 + 1.2 * loss_div + 0.5 * loss_excl + 2.0 * loss_reg

            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapt_list, 1.0)
            opt.step()

        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=sc_b.is_cuda):
            final_out = model(scatter_18d, fl_vals, fl_ids, scatter_obs_mask=scatter_obs_mask, force_expert_id=force_expert_id)
    finally:
        with torch.no_grad():
            for nm, p in ln_params:
                p.copy_(orig_ln[nm])
        for nm, p in model.named_parameters():
            p.requires_grad = orig_req[nm]
        model.train(was_training)

    return final_out


def adapt_tube_priors_em_r2(
    probs: torch.Tensor,
    train_prior: Optional[torch.Tensor] = None,
    n_iter: int = 12,
    damp: float = 0.5,
    min_prior: float = 1e-4,
) -> torch.Tensor:
    p = probs.float().clamp(min=1e-7)
    p = p / p.sum(dim=-1, keepdim=True)
    squeeze_b = False
    if p.dim() == 2:
        p = p.unsqueeze(0)
        squeeze_b = True

    c_dim = p.shape[-1]
    if train_prior is None:
        pi_tr = torch.full((c_dim,), 1.0 / float(c_dim), dtype=torch.float32, device=p.device)
    else:
        pi_tr = train_prior.float().to(p.device).clamp(min=min_prior)
        pi_tr = pi_tr / pi_tr.sum()

    pi_est = p.mean(dim=1).clamp(min=min_prior)
    pi_est = pi_est / pi_est.sum(dim=-1, keepdim=True)
    p_adj = p
    for _ in range(max(1, int(n_iter))):
        ratio = (pi_est / pi_tr.unsqueeze(0)).unsqueeze(1)
        num = p * ratio
        p_adj = num / num.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        pi_new = p_adj.mean(dim=1).clamp(min=min_prior)
        pi_new = pi_new / pi_new.sum(dim=-1, keepdim=True)
        pi_est = (1.0 - damp) * pi_est + damp * pi_new
        pi_est = pi_est / pi_est.sum(dim=-1, keepdim=True)

    return p_adj.squeeze(0) if squeeze_b else p_adj
