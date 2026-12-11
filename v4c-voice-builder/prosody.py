# Historical V4-C differentiable prosody utilities, retained from the local Studio.
# See THIRD_PARTY_NOTICES.md for the original MIT notice.
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _mono(wav: torch.Tensor) -> torch.Tensor:
    if wav.ndim == 1:
        return wav.unsqueeze(0)
    if wav.ndim == 2:
        return wav
    return wav.reshape(wav.shape[0], -1)


def _frame_signal(wav: torch.Tensor, frame_length: int, hop_length: int) -> torch.Tensor:
    wav = _mono(wav)
    if wav.shape[-1] < frame_length:
        wav = F.pad(wav, (0, frame_length - wav.shape[-1]))
    return wav.unfold(-1, frame_length, hop_length)


def energy_contour(
    wav: torch.Tensor,
    sample_rate: int = 44100,
    frame_ms: float = 40.0,
    hop_ms: float = 10.0,
) -> torch.Tensor:
    frame_length = max(256, int(round(sample_rate * frame_ms / 1000.0)))
    hop_length = max(64, int(round(sample_rate * hop_ms / 1000.0)))
    frames = _frame_signal(wav, frame_length, hop_length)
    rms = torch.sqrt(torch.mean(frames.square(), dim=-1) + 1e-8)
    return 20.0 * torch.log10(rms + 1e-6)


def soft_f0_contour(
    wav: torch.Tensor,
    sample_rate: int = 44100,
    fmin: float = 65.0,
    fmax: float = 350.0,
    frame_ms: float = 46.0,
    hop_ms: float = 10.0,
    temperature: float = 0.035,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable autocorrelation F0 proxy.

    Returns (f0_hz, periodicity). The expected lag under a softmax over
    normalized autocorrelation is differentiable all the way to waveform.
    """
    frame_length = max(1024, int(round(sample_rate * frame_ms / 1000.0)))
    hop_length = max(128, int(round(sample_rate * hop_ms / 1000.0)))
    frames = _frame_signal(wav, frame_length, hop_length)
    frames = frames - frames.mean(dim=-1, keepdim=True)
    window = torch.hann_window(frame_length, device=frames.device, dtype=frames.dtype)
    frames = frames * window

    n_fft = 1
    while n_fft < frame_length * 2:
        n_fft *= 2
    spec = torch.fft.rfft(frames, n=n_fft, dim=-1)
    power = spec.real.square() + spec.imag.square()
    acf = torch.fft.irfft(power, n=n_fft, dim=-1)[..., :frame_length]
    acf0 = acf[..., :1].clamp_min(1e-7)
    nacf = acf / acf0

    lag_min = max(1, int(math.floor(sample_rate / fmax)))
    lag_max = min(frame_length - 1, int(math.ceil(sample_rate / fmin)))
    scores = nacf[..., lag_min : lag_max + 1]
    weights = torch.softmax(scores / max(temperature, 1e-4), dim=-1)
    lags = torch.arange(lag_min, lag_max + 1, device=wav.device, dtype=wav.dtype)
    expected_lag = torch.sum(weights * lags, dim=-1).clamp_min(1.0)
    f0 = float(sample_rate) / expected_lag
    periodicity = torch.sum(weights * scores, dim=-1).clamp(0.0, 1.0)
    return f0, periodicity


def _resize_1d(x: torch.Tensor, length: int) -> torch.Tensor:
    if x.shape[-1] == length:
        return x
    return F.interpolate(x.unsqueeze(1), size=length, mode="linear", align_corners=False).squeeze(1)


def _weighted_smooth_l1(a: torch.Tensor, b: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    loss = F.smooth_l1_loss(a, b, reduction="none")
    if weight is None:
        return loss.mean()
    w = weight.clamp_min(0.0)
    return (loss * w).sum() / w.sum().clamp_min(1e-6)


def _semitone_centered(f0: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    logf = 12.0 * torch.log2(f0.clamp_min(1e-4))
    center = (logf * weight).sum(dim=-1, keepdim=True) / weight.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return logf - center


def extract_prosody_target(wav: torch.Tensor, sample_rate: int = 44100) -> dict[str, torch.Tensor]:
    with torch.no_grad():
        f0, per = soft_f0_contour(wav, sample_rate=sample_rate)
        energy = energy_contour(wav, sample_rate=sample_rate)
        length = min(f0.shape[-1], energy.shape[-1])
        f0 = _resize_1d(f0, length)
        per = _resize_1d(per, length)
        energy = _resize_1d(energy, length)
        # Periodicity and energy jointly suppress silence/unvoiced frames.
        e_norm = torch.sigmoid((energy + 38.0) / 5.0)
        weight = (per * e_norm).clamp(0.02, 1.0)
        st = _semitone_centered(f0, weight)
        d1 = st[..., 1:] - st[..., :-1]
        d2 = d1[..., 1:] - d1[..., :-1]
        e_center = energy - energy.mean(dim=-1, keepdim=True)
    return {
        "f0": f0.detach(),
        "periodicity": per.detach(),
        "weight": weight.detach(),
        "st": st.detach(),
        "d1": d1.detach(),
        "d2": d2.detach(),
        "energy": energy.detach(),
        "energy_centered": e_center.detach(),
    }


def prosody_losses(
    gen_wav: torch.Tensor,
    target: dict[str, torch.Tensor],
    sample_rate: int = 44100,
    ending_fraction: float = 0.22,
) -> dict[str, torch.Tensor]:
    f0, per = soft_f0_contour(gen_wav, sample_rate=sample_rate)
    energy = energy_contour(gen_wav, sample_rate=sample_rate)
    target_len = target["st"].shape[-1]
    f0 = _resize_1d(f0, target_len)
    per = _resize_1d(per, target_len)
    energy = _resize_1d(energy, target_len)

    gen_e_norm = torch.sigmoid((energy + 38.0) / 5.0)
    gen_weight = (per * gen_e_norm).clamp(0.02, 1.0)
    joint_weight = torch.sqrt(gen_weight * target["weight"].to(gen_weight.device))
    st = _semitone_centered(f0, joint_weight)
    d1 = st[..., 1:] - st[..., :-1]
    d2 = d1[..., 1:] - d1[..., :-1]
    energy_centered = energy - energy.mean(dim=-1, keepdim=True)

    f0_loss = _weighted_smooth_l1(st, target["st"].to(st.device), joint_weight)
    d1_weight = 0.5 * (joint_weight[..., 1:] + joint_weight[..., :-1])
    d1_loss = _weighted_smooth_l1(d1, target["d1"].to(d1.device), d1_weight)
    d2_weight = 0.5 * (d1_weight[..., 1:] + d1_weight[..., :-1])
    d2_loss = _weighted_smooth_l1(d2, target["d2"].to(d2.device), d2_weight)
    energy_loss = F.smooth_l1_loss(energy_centered, target["energy_centered"].to(energy.device))

    tail_n = max(4, int(round(target_len * ending_fraction)))
    tail_st = st[..., -tail_n:]
    target_tail_st = target["st"].to(st.device)[..., -tail_n:]
    tail_energy = energy_centered[..., -tail_n:]
    target_tail_energy = target["energy_centered"].to(energy.device)[..., -tail_n:]
    ending_f0_loss = F.smooth_l1_loss(tail_st, target_tail_st)
    ending_energy_loss = F.smooth_l1_loss(tail_energy, target_tail_energy)

    return {
        "f0": f0_loss,
        "d1": d1_loss,
        "d2": d2_loss,
        "energy": energy_loss,
        "ending_f0": ending_f0_loss,
        "ending_energy": ending_energy_loss,
        "st": st,
        "energy_centered": energy_centered,
        "periodicity": per,
    }


def prosody_consistency_losses(
    wav_a: torch.Tensor,
    wav_b: torch.Tensor,
    sample_rate: int = 44100,
) -> dict[str, torch.Tensor]:
    f0_a, per_a = soft_f0_contour(wav_a, sample_rate=sample_rate)
    f0_b, per_b = soft_f0_contour(wav_b, sample_rate=sample_rate)
    e_a = energy_contour(wav_a, sample_rate=sample_rate)
    e_b = energy_contour(wav_b, sample_rate=sample_rate)
    length = min(f0_a.shape[-1], f0_b.shape[-1], e_a.shape[-1], e_b.shape[-1])
    f0_a = _resize_1d(f0_a, length)
    f0_b = _resize_1d(f0_b, length)
    per_a = _resize_1d(per_a, length)
    per_b = _resize_1d(per_b, length)
    e_a = _resize_1d(e_a, length)
    e_b = _resize_1d(e_b, length)
    weight = torch.sqrt((per_a * per_b).clamp(0.01, 1.0))
    st_a = _semitone_centered(f0_a, weight)
    st_b = _semitone_centered(f0_b, weight)
    e_a = e_a - e_a.mean(dim=-1, keepdim=True)
    e_b = e_b - e_b.mean(dim=-1, keepdim=True)
    return {
        "f0": _weighted_smooth_l1(st_a, st_b, weight),
        "energy": F.smooth_l1_loss(e_a, e_b),
    }
