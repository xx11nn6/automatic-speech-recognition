"""Online continuous acoustic domain randomization for universal ASR robustness."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import List, Optional, Sequence, Set, Tuple, Union

import soundfile as sf
import torch
import torchaudio

from audio_io import load_audio

DirInput = Optional[Union[str, Path, Sequence[Union[str, Path]]]]
_AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a"}


def _normalize_dirs(dir_or_dirs: DirInput) -> List[Path]:
    if not dir_or_dirs:
        return []
    if isinstance(dir_or_dirs, (str, Path)):
        items = [dir_or_dirs]
    else:
        items = list(dir_or_dirs)
    return [Path(d) for d in items if d and Path(d).exists()]


def _list_audio_files(dir_or_dirs: DirInput) -> List[Path]:
    files: List[Path] = []
    for root in _normalize_dirs(dir_or_dirs):
        files.extend(
            p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in _AUDIO_EXTS
        )
    return sorted(set(files))


def _collect_noise_excludes(root: Path) -> Set[str]:
    """Read RIRS_NOISES noise_list files so noise recordings are excluded from RIRs."""
    excludes: Set[str] = set()
    for nlist in [root / "noise_list", root / "real_rirs_isotropic_noises" / "noise_list"]:
        if nlist.exists():
            for line in nlist.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                excludes.add(Path(line.split()[-1]).name.lower())
    return excludes


def _list_rir_files(dir_or_dirs: DirInput) -> Tuple[List[Path], List[Path]]:
    """Collect (simulated_rirs, real_rirs), excluding pointsource/isotropic noises."""
    sim_rirs: List[Path] = []
    real_rirs: List[Path] = []

    for root in _normalize_dirs(dir_or_dirs):
        noise_excludes = _collect_noise_excludes(root)
        for p in root.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in _AUDIO_EXTS:
                continue
            parts_lower = [part.lower() for part in p.parts]
            if "pointsource_noises" in parts_lower:
                continue
            fname_lower = p.name.lower()
            if "real_rirs_isotropic_noises" in parts_lower:
                if fname_lower in noise_excludes or "noise" in fname_lower:
                    continue
                real_rirs.append(p)
            else:
                if fname_lower in noise_excludes:
                    continue
                sim_rirs.append(p)

    return sorted(set(sim_rirs)), sorted(set(real_rirs))


def _load_random_noise_segment(
    path: Path, target_samples: int, target_sr: int
) -> Optional[torch.Tensor]:
    """Fast random window noise reader via SoundFile seek+read with load_audio fallback."""
    noise_1d: Optional[torch.Tensor] = None
    try:
        with sf.SoundFile(str(path)) as f:
            src_sr = int(f.samplerate)
            need_src = max(1, int(math.ceil(target_samples * src_sr / max(1, target_sr))))
            if f.frames > need_src:
                start = random.randint(0, f.frames - need_src)
                f.seek(start)
                data = f.read(frames=need_src, dtype="float32", always_2d=True)
            else:
                data = f.read(frames=-1, dtype="float32", always_2d=True)
        if data.size == 0:
            return None
        ch = random.randrange(data.shape[1])
        noise_1d = torch.from_numpy(data[:, ch].copy())
        if src_sr != target_sr and noise_1d.numel() > 0:
            noise_1d = torchaudio.functional.resample(
                noise_1d.unsqueeze(0), src_sr, target_sr
            ).squeeze(0)
    except Exception:
        try:
            res = load_audio(
                path,
                target_sr=target_sr,
                mono=True,
                remove_dc=True,
                normalize_rms=False,
                min_duration_sec=0.0,
            )
            noise_1d = res.waveform.squeeze(0)
        except Exception:
            return None

    if noise_1d is None or noise_1d.numel() == 0:
        return None
    noise_1d = noise_1d - noise_1d.mean()
    if noise_1d.numel() < target_samples:
        repeats = (target_samples // noise_1d.numel()) + 1
        noise_1d = noise_1d.repeat(repeats)
    if noise_1d.numel() > target_samples:
        start = random.randint(0, noise_1d.numel() - target_samples)
        noise_1d = noise_1d[start : start + target_samples]
    return noise_1d


def _fft_convolve_1d(signal: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Convolve 1D signal [T] with impulse response [K], returning length [T]."""
    sig_len = signal.numel()
    ker_len = kernel.numel()
    if sig_len == 0 or ker_len == 0:
        return signal
    n_fft = 1 << (sig_len + ker_len - 1).bit_length()
    s_fft = torch.fft.rfft(signal, n=n_fft)
    k_fft = torch.fft.rfft(kernel, n=n_fft)
    conv = torch.fft.irfft(s_fft * k_fft, n=n_fft)
    return conv[:sig_len]


def _synthesize_rir(sample_rate: int, rt60: float) -> torch.Tensor:
    """Generate a lightweight synthetic room impulse response."""
    length = max(256, min(int(rt60 * sample_rate), int(0.8 * sample_rate)))
    t = torch.arange(length, dtype=torch.float32) / float(sample_rate)
    decay = torch.exp(-6.9078 * t / max(rt60, 0.05))
    ir = torch.randn(length, dtype=torch.float32) * decay * 0.35
    ir[0] = 1.0
    norm = torch.sqrt(torch.sum(ir * ir) + 1e-12)
    return ir / norm


class WaveformAugmentor:
    """Continuous acoustic domain randomization: speed, FFT channel/EQ, RIR, noise, gain."""

    def __init__(
        self,
        speed_prob: float = 0.5,
        speed_factors: Sequence[float] = (0.9, 1.0, 1.1),
        channel_prob: float = 0.45,
        bandlimit_prob: float = 0.20,
        low_srs: Sequence[int] = (8000, 11025),
        rir_prob: float = 0.3,
        rir_dir: DirInput = None,
        noise_prob: float = 0.5,
        snr_range: Tuple[float, float] = (0.0, 25.0),
        noise_dir: DirInput = None,
        gain_prob: float = 0.6,
        gain_db_range: Tuple[float, float] = (-12.0, 10.0),
    ) -> None:
        self.speed_prob = speed_prob
        self.speed_factors = tuple(speed_factors)
        self.channel_prob = channel_prob
        self.bandlimit_prob = bandlimit_prob
        self.low_srs = tuple(low_srs)
        self.rir_prob = rir_prob
        self.sim_rir_files, self.real_rir_files = _list_rir_files(rir_dir)
        self.rir_files = self.sim_rir_files + self.real_rir_files
        self.noise_prob = noise_prob
        self.snr_range = snr_range
        self.noise_files = _list_audio_files(noise_dir)
        self.gain_prob = gain_prob
        self.gain_db_range = gain_db_range

    def _apply_speed(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        if not self.speed_factors or random.random() >= self.speed_prob:
            return wav
        factor = random.choice(self.speed_factors)
        if abs(factor - 1.0) < 1e-3:
            return wav
        src_sr = max(1000, int(round(sr * factor)))
        out = torchaudio.functional.resample(wav, src_sr, sr)
        return out if out.size(1) > 0 else wav

    def _apply_channel_eq(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        """Continuous FFT bandpass (HP 20..400Hz, LP 3k..8kHz) + random spectral tilt EQ."""
        if random.random() >= self.channel_prob:
            return wav
        sig = wav.squeeze(0)
        T = sig.numel()
        if T < 64:
            return wav

        rms_before = torch.sqrt(torch.mean(sig * sig) + 1e-12)
        if float(rms_before.item()) < 1e-6:
            return wav

        freqs = torch.fft.rfftfreq(T, d=1.0 / float(sr))
        hp_hz = random.uniform(20.0, 400.0)
        lp_max = min(8000.0, 0.48 * sr)
        lp_hz = random.uniform(min(3000.0, lp_max * 0.7), lp_max)

        tw_hp = min(150.0, max(20.0, hp_hz * 0.8))
        hp_low = hp_hz - 0.5 * tw_hp
        hp_high = hp_hz + 0.5 * tw_hp
        hp_phase = ((freqs - hp_low) / max(tw_hp, 1.0)).clamp(0.0, 1.0)
        hp_gain = 0.5 * (1.0 - torch.cos(math.pi * hp_phase))
        hp_gain = torch.where(freqs >= hp_high, torch.ones_like(freqs), hp_gain)
        hp_gain = torch.where(freqs <= hp_low, torch.zeros_like(freqs), hp_gain)

        tw_lp = 300.0
        lp_low = lp_hz - 0.5 * tw_lp
        lp_high = lp_hz + 0.5 * tw_lp
        lp_phase = ((freqs - lp_low) / tw_lp).clamp(0.0, 1.0)
        lp_gain = 0.5 * (1.0 + torch.cos(math.pi * lp_phase))
        lp_gain = torch.where(freqs <= lp_low, torch.ones_like(freqs), lp_gain)
        lp_gain = torch.where(freqs >= lp_high, torch.zeros_like(freqs), lp_gain)

        tilt = random.uniform(-0.35, 0.35)
        log_f = torch.log1p(freqs) / math.log1p(max(1.0, sr * 0.5))
        eq_gain = torch.exp(tilt * (log_f - 0.5))

        total_gain = (hp_gain * lp_gain * eq_gain).clamp(min=0.0, max=3.0)
        filtered = torch.fft.irfft(torch.fft.rfft(sig) * total_gain, n=T)
        rms_after = torch.sqrt(torch.mean(filtered * filtered) + 1e-12)
        if float(rms_after.item()) < 1e-7:
            return wav
        filtered = filtered * (rms_before / rms_after)
        return filtered.unsqueeze(0)

    def _apply_bandlimit(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        if not self.low_srs or random.random() >= self.bandlimit_prob:
            return wav
        low_sr = random.choice(self.low_srs)
        if low_sr >= sr:
            return wav
        down = torchaudio.functional.resample(wav, sr, low_sr)
        up = torchaudio.functional.resample(down, low_sr, sr)
        return up[:, : wav.size(1)] if up.size(1) >= wav.size(1) else up

    def _apply_rir(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        if self.rir_files:
            if random.random() >= self.rir_prob:
                return wav
            if self.real_rir_files and self.sim_rir_files:
                pool = (
                    self.real_rir_files
                    if random.random() < 0.30
                    else self.sim_rir_files
                )
            else:
                pool = self.rir_files
            rir_path = random.choice(pool)
            try:
                try:
                    data, rir_sr = sf.read(
                        str(rir_path), dtype="float32", always_2d=True
                    )
                    if data.size == 0:
                        return wav
                    ch = random.randrange(data.shape[1])
                    rir = torch.from_numpy(data[:, ch].copy())
                except Exception:
                    res = load_audio(
                        rir_path,
                        target_sr=sr,
                        mono=False,
                        remove_dc=False,
                        normalize_rms=False,
                        min_duration_sec=0.0,
                    )
                    rir_sr = res.sample_rate
                    if res.waveform.numel() == 0:
                        return wav
                    ch = random.randrange(res.waveform.size(0))
                    rir = res.waveform[ch].clone()

                if rir_sr != sr and rir.numel() > 0:
                    rir = torchaudio.functional.resample(
                        rir.unsqueeze(0), rir_sr, sr
                    ).squeeze(0)

                if rir.numel() == 0:
                    return wav
                peak_idx = int(torch.argmax(rir.abs()).item())
                start = max(0, peak_idx - 16)
                max_len = int(2.0 * sr)
                rir = rir[start : start + max_len]

                peak = float(rir.abs().max().item())
                if peak > 0:
                    rir = rir / torch.sqrt(torch.sum(rir * rir) + 1e-12)
                else:
                    return wav
            except Exception:
                return wav
        else:
            if random.random() >= self.rir_prob * 0.5:
                return wav
            rt60 = random.uniform(0.15, 0.45)
            rir = _synthesize_rir(sr, rt60)

        sig_1d = wav.squeeze(0)
        sig_rms = torch.sqrt(torch.mean(sig_1d * sig_1d) + 1e-12)
        rev = _fft_convolve_1d(sig_1d, rir)
        rev_rms = torch.sqrt(torch.mean(rev * rev) + 1e-12)
        rev = rev * (sig_rms / rev_rms)
        return rev.unsqueeze(0)

    def _apply_noise(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        T = wav.size(1)
        if T == 0:
            return wav

        sig_1d = wav.squeeze(0)
        sig_rms = torch.sqrt(torch.mean(sig_1d * sig_1d) + 1e-12)
        if float(sig_rms.item()) < 1e-6:
            return wav

        if self.noise_files:
            if random.random() >= self.noise_prob:
                return wav
            noise_path = random.choice(self.noise_files)
            noise_1d = _load_random_noise_segment(noise_path, T, sr)
            if noise_1d is None:
                return wav
            p_lower = noise_path.as_posix().lower()
            if "/speech/" in p_lower:
                min_snr = max(8.0, self.snr_range[0])
            elif "/music/" in p_lower:
                min_snr = max(5.0, self.snr_range[0])
            else:
                min_snr = self.snr_range[0]
            max_snr = max(min_snr + 2.0, self.snr_range[1])
            snr_db = random.uniform(min_snr, max_snr)
        else:
            if random.random() >= self.noise_prob * 0.5:
                return wav
            noise_1d = torch.randn(T, dtype=torch.float32)
            if random.random() < 0.5 and T > 4:
                noise_1d = torch.nn.functional.avg_pool1d(
                    noise_1d.view(1, 1, -1), kernel_size=5, stride=1, padding=2
                ).view(-1)
            low_snr = max(10.0, self.snr_range[0])
            high_snr = max(low_snr + 5.0, self.snr_range[1])
            snr_db = random.uniform(low_snr, high_snr)

        noise_rms = torch.sqrt(torch.mean(noise_1d * noise_1d) + 1e-12)
        if float(noise_rms.item()) < 1e-8:
            return wav
        scale = sig_rms / (noise_rms * (10.0 ** (snr_db / 20.0)))
        mixed = sig_1d + noise_1d * scale
        return mixed.unsqueeze(0)

    def _apply_gain(self, wav: torch.Tensor) -> torch.Tensor:
        if random.random() >= self.gain_prob or wav.numel() == 0:
            return wav
        gain_db = random.uniform(self.gain_db_range[0], self.gain_db_range[1])
        out = wav * (10.0 ** (gain_db / 20.0))
        peak = float(out.abs().max().item())
        limit = 0.89125  # -1 dBFS
        if peak > limit and peak > 0.0:
            out = out * (limit / peak)
        return out

    def __call__(self, waveform: torch.Tensor, sample_rate: int = 16000) -> torch.Tensor:
        if waveform.numel() == 0:
            return waveform

        wav = waveform.to(torch.float32)
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)

        out = self._apply_speed(wav, sample_rate)
        out = self._apply_channel_eq(out, sample_rate)
        out = self._apply_bandlimit(out, sample_rate)
        out = self._apply_rir(out, sample_rate)
        out = self._apply_noise(out, sample_rate)
        out = self._apply_gain(out)

        if not torch.isfinite(out).all():
            return wav.contiguous()
        return out.contiguous()
