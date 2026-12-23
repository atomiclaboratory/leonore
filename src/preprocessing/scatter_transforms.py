from typing import Union
import numpy as np
import torch


def compute_area_height_contrast_omega(
    fsc_a: Union[torch.Tensor, np.ndarray, float],
    fsc_h: Union[torch.Tensor, np.ndarray, float],
    ssc_a: Union[torch.Tensor, np.ndarray, float],
    ssc_h: Union[torch.Tensor, np.ndarray, float],
    eps: float = 1e-6,
    log_transform: bool = True,
) -> Union[torch.Tensor, np.ndarray, float]:
    is_torch = isinstance(fsc_a, torch.Tensor) or any(
        isinstance(x, torch.Tensor) for x in [fsc_h, ssc_a, ssc_h]
    )

    if is_torch:
        a_fsc = torch.clamp(torch.as_tensor(fsc_a, dtype=torch.float32), min=0.0) + eps
        h_fsc = torch.clamp(torch.as_tensor(fsc_h, dtype=torch.float32), min=0.0) + eps
        a_ssc = torch.clamp(torch.as_tensor(ssc_a, dtype=torch.float32), min=0.0) + eps
        h_ssc = torch.clamp(torch.as_tensor(ssc_h, dtype=torch.float32), min=0.0) + eps

        ratio = (a_ssc * h_fsc) / (h_ssc * a_fsc)
        if log_transform:
            return torch.log10(ratio)
        return ratio
    else:
        a_fsc = np.maximum(np.asarray(fsc_a, dtype=np.float32), 0.0) + eps
        h_fsc = np.maximum(np.asarray(fsc_h, dtype=np.float32), 0.0) + eps
        a_ssc = np.maximum(np.asarray(ssc_a, dtype=np.float32), 0.0) + eps
        h_ssc = np.maximum(np.asarray(ssc_h, dtype=np.float32), 0.0) + eps

        ratio = (a_ssc * h_fsc) / (h_ssc * a_fsc)
        if log_transform:
            return np.log10(ratio)
        return ratio


def compute_width_height_contrast_omega(
    fsc_w: Union[torch.Tensor, np.ndarray, float],
    fsc_h: Union[torch.Tensor, np.ndarray, float],
    ssc_w: Union[torch.Tensor, np.ndarray, float],
    ssc_h: Union[torch.Tensor, np.ndarray, float],
    eps: float = 1e-6,
    log_transform: bool = True,
) -> Union[torch.Tensor, np.ndarray, float]:
    is_torch = isinstance(fsc_w, torch.Tensor) or any(
        isinstance(x, torch.Tensor) for x in [fsc_h, ssc_w, ssc_h]
    )

    if is_torch:
        w_fsc = torch.clamp(torch.as_tensor(fsc_w, dtype=torch.float32), min=0.0) + eps
        h_fsc = torch.clamp(torch.as_tensor(fsc_h, dtype=torch.float32), min=0.0) + eps
        w_ssc = torch.clamp(torch.as_tensor(ssc_w, dtype=torch.float32), min=0.0) + eps
        h_ssc = torch.clamp(torch.as_tensor(ssc_h, dtype=torch.float32), min=0.0) + eps

        ratio = (w_ssc * h_fsc) / (h_ssc * w_fsc)
        if log_transform:
            return torch.log10(ratio)
        return ratio
    else:
        w_fsc = np.maximum(np.asarray(fsc_w, dtype=np.float32), 0.0) + eps
        h_fsc = np.maximum(np.asarray(fsc_h, dtype=np.float32), 0.0) + eps
        w_ssc = np.maximum(np.asarray(ssc_w, dtype=np.float32), 0.0) + eps
        h_ssc = np.maximum(np.asarray(ssc_h, dtype=np.float32), 0.0) + eps

        ratio = (w_ssc * h_fsc) / (h_ssc * w_fsc)
        if log_transform:
            return np.log10(ratio)
        return ratio


compute_axial_pulse_tomography = compute_area_height_contrast_omega
compute_axial_tomography_omega = compute_width_height_contrast_omega
compute_pulse_contrast_ah = compute_area_height_contrast_omega
compute_pulse_contrast_wh = compute_width_height_contrast_omega
