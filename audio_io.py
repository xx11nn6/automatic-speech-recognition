"""Universal audio decoding, normalization, and adaptive long-audio segmentation."""

from __future__ import annotations

import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torchaudio


@dataclass
class AudioLoadResult:
    """Container for decoded and normalized audio."""

    waveform: torch.Tensor  # [1, T] or [C, T] float32 in [-1, 1]
    sample_rate: int
    orig_sample_rate: int
    orig_channels: int
    duration: float
    backend: str


@dataclass
class AudioSegment:
    """A segmented audio chunk with chronological timestamps."""

    waveform: torch.Tensor  # [1, T]
    start_sec: float
    end_sec: float
    is_overlap: bool = False


def _find_ffmpeg() -> Optional[str]:
    """Return path to ffmpeg executable if available."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _probe_channels_ffprobe(path: str) -> Optional[int]:
    """Probe original channel count using ffprobe if available."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=channels",
                "-of",
                "default=nw=1:nk=1",
                path,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        val = proc.stdout.strip()
        return int(val) if val else None
    except Exception:
        return None


def _decode_with_ffmpeg(
    path: str, ffmpeg_exe: str, target_sr: int, mono: bool
) -> Tuple[torch.Tensor, int, int]:
    """Decode arbitrary media via ffmpeg stdout pipe (no temporary files)."""
    channels = 1 if mono else (_probe_channels_ffprobe(path) or 2)
    cmd = [
        ffmpeg_exe,
        "-nostdin",
        "-v",
        "error",
        "-i",
        path,
        "-vn",
        "-ar",
        str(target_sr),
        "-ac",
        str(channels),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    if not proc.stdout:
        raise RuntimeError(f"ffmpeg produced empty PCM stream for {path}")
    pcm = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    num_frames = pcm.size // channels
    if num_frames == 0:
        return torch.zeros(channels, 0, dtype=torch.float32), target_sr, channels
    pcm = pcm[: num_frames * channels].reshape(num_frames, channels).T
    return torch.from_numpy(pcm), target_sr, channels


def _decode_with_pyav(path: str) -> Tuple[torch.Tensor, int, int]:
    """Decode audio using PyAV if installed."""
    import av  # type: ignore

    frames_list: List[np.ndarray] = []
    orig_sr = 16000
    with av.open(path) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise RuntimeError(f"No audio stream found in {path}")
        stream = audio_streams[0]
        orig_sr = int(stream.rate or 16000)
        resampler = av.AudioResampler(format="flt", layout=stream.layout, rate=orig_sr)
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()
                if arr.ndim == 1:
                    arr = arr[None, :]
                frames_list.append(arr.astype(np.float32, copy=False))
    if not frames_list:
        return torch.zeros(1, 0, dtype=torch.float32), orig_sr, 1
    audio = np.concatenate(frames_list, axis=1)
    return torch.from_numpy(np.ascontiguousarray(audio)), orig_sr, int(audio.shape[0])


def _slice_waveform(
    wav: torch.Tensor,
    sr: int,
    offset_sec: Optional[float],
    duration_sec: Optional[float],
) -> torch.Tensor:
    """Slice decoded waveform [C, T] by time offset and duration."""
    if wav.size(1) == 0 or (offset_sec is None and duration_sec is None):
        return wav
    start = max(0, int(round(offset_sec * sr))) if offset_sec is not None else 0
    if duration_sec is not None:
        end = start + max(1, int(round(duration_sec * sr)))
        return wav[:, start:end]
    return wav[:, start:]


def _decode_raw(
    path: str,
    target_sr: int,
    mono: bool,
    offset_sec: Optional[float] = None,
    duration_sec: Optional[float] = None,
) -> Tuple[torch.Tensor, int, int, str]:
    """Try available decoding backends in priority order."""
    errors: List[str] = []

    if Path(path).suffix.lower() in {".wav", ".flac", ".ogg"}:
        try:
            import soundfile as sf

            with sf.SoundFile(path) as f:
                sr = int(f.samplerate)
                start_frame = (
                    max(0, int(round(offset_sec * sr)))
                    if offset_sec is not None
                    else 0
                )
                num_frames = (
                    max(1, int(round(duration_sec * sr)))
                    if duration_sec is not None
                    else -1
                )
                if start_frame > 0 and f.frames > 0:
                    f.seek(min(start_frame, max(0, f.frames - 1)))
                data = f.read(frames=num_frames, dtype="float32", always_2d=True)
            wav = torch.from_numpy(np.ascontiguousarray(data.T))
            return wav, sr, int(wav.size(0)), "soundfile"
        except Exception as exc:
            errors.append(f"soundfile: {exc}")

    ffmpeg_exe = _find_ffmpeg()
    if ffmpeg_exe is not None and (mono or shutil.which("ffprobe") is not None):
        try:
            wav, sr, ch = _decode_with_ffmpeg(path, ffmpeg_exe, target_sr, mono)
            wav = _slice_waveform(wav, sr, offset_sec, duration_sec)
            return wav, sr, ch, "ffmpeg"
        except Exception as exc:
            errors.append(f"ffmpeg: {exc}")

    try:
        wav, sr, ch = _decode_with_pyav(path)
        wav = _slice_waveform(wav, sr, offset_sec, duration_sec)
        return wav, sr, ch, "pyav"
    except ImportError:
        pass
    except Exception as exc:
        errors.append(f"pyav: {exc}")

    try:
        import soundfile as sf

        data, sr = sf.read(path, dtype="float32", always_2d=True)
        wav = torch.from_numpy(np.ascontiguousarray(data.T))
        wav = _slice_waveform(wav, int(sr), offset_sec, duration_sec)
        return wav, int(sr), int(wav.size(0)), "soundfile"
    except Exception as exc:
        errors.append(f"soundfile: {exc}")

    try:
        wav, sr = torchaudio.load(path)
        if wav.dtype != torch.float32:
            wav = wav.float()
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        wav = _slice_waveform(wav, int(sr), offset_sec, duration_sec)
        return wav, int(sr), int(wav.size(0)), "torchaudio"
    except Exception as exc:
        errors.append(f"torchaudio: {exc}")

    try:
        import librosa

        data, sr = librosa.load(path, sr=None, mono=False)
        if data.ndim == 1:
            data = data[None, :]
        wav = torch.from_numpy(np.ascontiguousarray(data.astype(np.float32)))
        wav = _slice_waveform(wav, int(sr), offset_sec, duration_sec)
        return wav, int(sr), int(wav.size(0)), "librosa"
    except Exception as exc:
        errors.append(f"librosa: {exc}")

    joined = "; ".join(errors)
    raise RuntimeError(
        f"Failed to decode audio '{path}'. Tried backends -> {joined}. "
        "For formats like .m4a/.aac/.amr/.mp4, install ffmpeg on PATH or run `pip install imageio-ffmpeg`."
    )


def normalize_waveform(
    waveform: torch.Tensor,
    remove_dc: bool = True,
    normalize_rms: bool = True,
    target_dbfs: float = -23.0,
    silence_dbfs: float = -55.0,
    peak_limit_dbfs: float = -1.0,
) -> torch.Tensor:
    """Apply DC offset removal and safe RMS loudness normalization per channel."""
    if waveform.numel() == 0:
        return waveform

    wav = waveform.to(torch.float32)
    if remove_dc:
        wav = wav - wav.mean(dim=-1, keepdim=True)

    if normalize_rms:
        peak_limit = 10.0 ** (peak_limit_dbfs / 20.0)
        target_rms = 10.0 ** (target_dbfs / 20.0)
        out_channels = []
        for ch in range(wav.size(0)):
            c = wav[ch]
            rms = torch.sqrt(torch.mean(c * c) + 1e-12)
            dbfs = 20.0 * math.log10(float(rms.item()) + 1e-12)
            if dbfs >= silence_dbfs:
                gain = target_rms / float(rms.item())
                c = c * gain
                max_abs = float(c.abs().max().item())
                if max_abs > peak_limit and max_abs > 0.0:
                    c = c * (peak_limit / max_abs)
            out_channels.append(c)
        wav = torch.stack(out_channels, dim=0)

    return wav.contiguous()


def load_audio(
    path: Union[str, Path],
    target_sr: int = 16000,
    mono: bool = True,
    remove_dc: bool = True,
    normalize_rms: bool = True,
    target_dbfs: float = -23.0,
    silence_dbfs: float = -55.0,
    peak_limit_dbfs: float = -1.0,
    min_duration_sec: float = 0.3,
    offset_sec: Optional[float] = None,
    duration_sec: Optional[float] = None,
) -> AudioLoadResult:
    """Load arbitrary audio file, adapt channels/sample-rate, normalize, and guard short clips."""
    path_str = str(path)
    wav, orig_sr, orig_channels, backend = _decode_raw(
        path_str,
        target_sr,
        mono,
        offset_sec=offset_sec,
        duration_sec=duration_sec,
    )

    if mono and wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)

    if orig_sr != target_sr and wav.size(1) > 0:
        wav = torchaudio.functional.resample(wav, orig_sr, target_sr)

    wav = normalize_waveform(
        wav,
        remove_dc=remove_dc,
        normalize_rms=normalize_rms,
        target_dbfs=target_dbfs,
        silence_dbfs=silence_dbfs,
        peak_limit_dbfs=peak_limit_dbfs,
    )

    if min_duration_sec > 0.0 and wav.size(1) > 0:
        min_samples = int(round(min_duration_sec * target_sr))
        if wav.size(1) < min_samples:
            pad_len = min_samples - wav.size(1)
            wav = torch.nn.functional.pad(wav, (0, pad_len))

    duration = float(wav.size(1)) / float(target_sr)
    return AudioLoadResult(
        waveform=wav.contiguous(),
        sample_rate=target_sr,
        orig_sample_rate=orig_sr,
        orig_channels=orig_channels,
        duration=duration,
        backend=backend,
    )


def _compute_dbfs(wav_1d: torch.Tensor) -> float:
    if wav_1d.numel() == 0:
        return -120.0
    rms = float(torch.sqrt(torch.mean(wav_1d * wav_1d) + 1e-12).item())
    return 20.0 * math.log10(rms + 1e-12)


def _detect_speech_spans_energy(
    wav_1d: torch.Tensor,
    sample_rate: int,
    silence_dbfs: float = -50.0,
) -> List[Tuple[int, int]]:
    """Pure-PyTorch adaptive-energy VAD returning sample spans [(start, end), ...]."""
    total_samples = wav_1d.numel()
    frame_len = max(1, int(0.030 * sample_rate))
    hop_len = max(1, int(0.010 * sample_rate))

    if total_samples < frame_len:
        return [(0, total_samples)] if _compute_dbfs(wav_1d) >= silence_dbfs else []

    frames = wav_1d.unfold(0, frame_len, hop_len)
    frame_rms = torch.sqrt(torch.mean(frames * frames, dim=-1) + 1e-12)
    frame_db = 20.0 * torch.log10(frame_rms + 1e-12)

    noise_floor = float(torch.quantile(frame_db, 0.10).item())
    noise_floor = max(-60.0, min(-38.0, noise_floor))
    speech_thresh = min(-30.0, max(noise_floor + 8.0, silence_dbfs))

    active = (frame_db >= speech_thresh).cpu().numpy()
    if not active.any():
        return []

    # Hangover smoothing: merge short pauses (< 0.35s) and drop short bursts (< 0.15s)
    min_silence_frames = max(1, int(round(0.35 / 0.010)))
    min_speech_frames = max(1, int(round(0.15 / 0.010)))

    spans: List[List[int]] = []
    in_speech = False
    start_f = 0
    for idx, flag in enumerate(active):
        if flag and not in_speech:
            in_speech = True
            start_f = idx
        elif not flag and in_speech:
            in_speech = False
            spans.append([start_f, idx])
    if in_speech:
        spans.append([start_f, len(active)])

    merged: List[List[int]] = []
    for sp in spans:
        if merged and (sp[0] - merged[-1][1]) < min_silence_frames:
            merged[-1][1] = sp[1]
        else:
            merged.append(sp)

    sample_spans: List[Tuple[int, int]] = []
    for s_f, e_f in merged:
        if (e_f - s_f) < min_speech_frames:
            continue
        s_smp = s_f * hop_len
        e_smp = min(total_samples, (e_f - 1) * hop_len + frame_len)
        sample_spans.append((s_smp, e_smp))

    return sample_spans


def _detect_speech_spans_silero(
    wav_1d: torch.Tensor, sample_rate: int
) -> List[Tuple[int, int]]:
    """Detect speech spans using silero_vad when installed."""
    from silero_vad import get_speech_timestamps, load_silero_vad  # type: ignore

    model = load_silero_vad()
    ts = get_speech_timestamps(wav_1d, model, sampling_rate=sample_rate)
    return [(int(t["start"]), int(t["end"])) for t in ts]


def _split_long_span(
    start_smp: int,
    end_smp: int,
    max_chunk_smp: int,
    overlap_smp: int,
) -> List[Tuple[int, int, bool]]:
    """Split a continuous span exceeding max_chunk_smp using overlapping windows."""
    if (end_smp - start_smp) <= max_chunk_smp:
        return [(start_smp, end_smp, False)]

    step = max(1, max_chunk_smp - overlap_smp)
    windows: List[Tuple[int, int, bool]] = []
    cur = start_smp
    idx = 0
    while cur < end_smp:
        win_end = min(end_smp, cur + max_chunk_smp)
        windows.append((cur, win_end, idx > 0))
        if win_end >= end_smp:
            break
        cur += step
        idx += 1
    return windows


def segment_audio(
    waveform: torch.Tensor,
    sample_rate: int = 16000,
    vad_mode: str = "auto",
    max_chunk_sec: float = 20.0,
    min_chunk_sec: float = 1.0,
    overlap_sec: float = 2.0,
    pad_sec: float = 0.30,
    silence_dbfs: float = -50.0,
) -> List[AudioSegment]:
    """Segment arbitrary-length audio into bounded speech chunks for ASR inference."""
    wav = waveform
    if wav.dim() == 2:
        if wav.size(0) > 1:
            wav = wav.mean(dim=0, keepdim=True)
        wav_1d = wav.squeeze(0)
    elif wav.dim() == 1:
        wav_1d = wav
        wav = wav.unsqueeze(0)
    else:
        raise ValueError(f"Expected 1D or 2D waveform, got shape {tuple(waveform.shape)}")

    total_samples = wav_1d.numel()
    if total_samples == 0 or _compute_dbfs(wav_1d) < silence_dbfs:
        return []

    max_chunk_smp = max(1, int(round(max_chunk_sec * sample_rate)))
    min_chunk_smp = max(1, int(round(min_chunk_sec * sample_rate)))
    overlap_smp = max(0, min(max_chunk_smp // 2, int(round(overlap_sec * sample_rate))))
    pad_smp = max(0, int(round(pad_sec * sample_rate)))
    min_model_smp = int(round(0.3 * sample_rate))

    mode = vad_mode.lower()
    if mode == "auto":
        try:
            import silero_vad  # noqa: F401

            mode = "silero"
        except ImportError:
            mode = "energy"

    if mode == "none":
        raw_spans = [(0, total_samples)]
    elif mode == "silero":
        raw_spans = _detect_speech_spans_silero(wav_1d, sample_rate)
    elif mode == "energy":
        raw_spans = _detect_speech_spans_energy(wav_1d, sample_rate, silence_dbfs)
    else:
        raise ValueError(f"Unsupported vad_mode: {vad_mode}")

    if not raw_spans:
        return []

    # For short audio already within max_chunk_sec, keep full clip once speech is confirmed
    # so quiet word onsets/offsets are never clipped by tight VAD margins.
    if total_samples <= max_chunk_smp:
        seg_2d = wav_1d.unsqueeze(0).contiguous()
        if seg_2d.size(1) < min_model_smp:
            seg_2d = torch.nn.functional.pad(seg_2d, (0, min_model_smp - seg_2d.size(1)))
        return [
            AudioSegment(
                waveform=seg_2d,
                start_sec=0.0,
                end_sec=float(total_samples) / float(sample_rate),
                is_overlap=False,
            )
        ]

    # Expand each span with padding and clamp
    padded_spans: List[Tuple[int, int]] = []
    for s, e in raw_spans:
        ps = max(0, s - pad_smp)
        pe = min(total_samples, e + pad_smp)
        if padded_spans and ps <= padded_spans[-1][1]:
            padded_spans[-1] = (padded_spans[-1][0], max(padded_spans[-1][1], pe))
        else:
            padded_spans.append((ps, pe))

    # Greedily merge adjacent spans as long as merged length <= max_chunk_smp
    grouped_spans: List[Tuple[int, int]] = []
    for s, e in padded_spans:
        if grouped_spans and (e - grouped_spans[-1][0]) <= max_chunk_smp:
            grouped_spans[-1] = (grouped_spans[-1][0], e)
        elif grouped_spans and (grouped_spans[-1][1] - grouped_spans[-1][0]) < min_chunk_smp:
            # Merge tiny trailing/leading chunk if within reasonable margin
            if (e - grouped_spans[-1][0]) <= int(max_chunk_smp * 1.15):
                grouped_spans[-1] = (grouped_spans[-1][0], e)
            else:
                grouped_spans.append((s, e))
        else:
            grouped_spans.append((s, e))

    # Apply sliding window to any span still > max_chunk_smp
    final_windows: List[Tuple[int, int, bool]] = []
    for s, e in grouped_spans:
        final_windows.extend(_split_long_span(s, e, max_chunk_smp, overlap_smp))

    segments: List[AudioSegment] = []
    for s, e, is_ov in final_windows:
        seg_1d = wav_1d[s:e]
        if _compute_dbfs(seg_1d) < silence_dbfs:
            continue
        seg_2d = seg_1d.unsqueeze(0).contiguous()
        if seg_2d.size(1) < min_model_smp:
            seg_2d = torch.nn.functional.pad(seg_2d, (0, min_model_smp - seg_2d.size(1)))
        segments.append(
            AudioSegment(
                waveform=seg_2d,
                start_sec=float(s) / float(sample_rate),
                end_sec=float(e) / float(sample_rate),
                is_overlap=is_ov,
            )
        )

    return segments


def _edit_distance(a: str, b: str) -> int:
    """Simple character edit distance for short overlap regions."""
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev
            else:
                dp[j] = min(prev, dp[j], dp[j - 1]) + 1
            prev = cur
    return dp[n]


def merge_overlap_text(
    prev_text: str, next_text: str, max_overlap_chars: int = 15
) -> str:
    """Merge consecutive overlapping transcription segments without duplicating overlap."""
    prev_clean = prev_text.strip()
    next_clean = next_text.strip()
    if not prev_clean:
        return next_clean
    if not next_clean:
        return prev_clean

    limit = min(max_overlap_chars, len(prev_clean), len(next_clean))
    # Prefer exact suffix-prefix match first
    for k in range(limit, 1, -1):
        if prev_clean[-k:] == next_clean[:k]:
            return prev_clean + next_clean[k:]

    # Fuzzy match (allow 1 char diff) for overlaps >= 4 chars
    for k in range(limit, 3, -1):
        if _edit_distance(prev_clean[-k:], next_clean[:k]) <= 1:
            return prev_clean + next_clean[k:]

    # Need space only if joining two ASCII words
    if prev_clean[-1].isascii() and prev_clean[-1].isalnum() and next_clean[0].isascii() and next_clean[0].isalnum():
        return prev_clean + " " + next_clean
    return prev_clean + next_clean
