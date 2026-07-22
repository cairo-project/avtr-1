# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: LicenseRef-AVTR-1-Community

"""Importable load_models() / generate() API for AVTR-1.

Wraps the streaming pipeline in ``avtr1_renderer.pipeline`` behind the
same two-function contract used by the other methods in the pipeline
(e.g. ``generate_fantasytalking.py``):

    pipeline, avatar_registry = load_models(avatar_id="maria")
    out = generate(pipeline, avatar_registry, "maria",
                   speech_path="speech.wav", output_path="out.mp4")

The chunking / streaming loop is lifted from ``scripts/generate_offline.py``.

AVTR-1 renders from a *pre-built avatar ID* (not an arbitrary source
image), driven by an audio track. TRT engines for the AVTR-1 decoder
must be built beforehand (``scripts/build_avtr1_engines.py``); every
other model falls back to ONNX Runtime automatically. Model artifacts
download from HuggingFace on first run.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import soundfile as sf
import soxr

from avtr1_renderer.pipeline import Pipeline
from avtr1_renderer.types import Chunk, RenderOptions

SAMPLE_RATE = 16_000
FPS = 25


# --------------------------------------------------------------------------- #
# Audio helpers (mirrors scripts/generate_offline.py)
# --------------------------------------------------------------------------- #
def _load_mono_16k(path: str | Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        audio = soxr.resample(audio, sr, SAMPLE_RATE, quality="HQ")
    return audio.astype(np.float32)


def _fit_duration(audio: np.ndarray, target_samples: int) -> np.ndarray:
    n = audio.shape[0]
    if n == target_samples:
        return audio
    if n > target_samples:
        return audio[:target_samples]
    return np.concatenate([audio, np.zeros(target_samples - n, dtype=audio.dtype)])


def _align_tracks(
    speech: np.ndarray | None,
    listen: np.ndarray | None,
    duration: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (speech_f32, listen_f32) of equal length."""
    if speech is None and listen is None and duration is None:
        raise ValueError("Provide at least one of speech, listen, duration.")
    if duration is not None:
        n = int(round(duration * SAMPLE_RATE))
    else:
        n = max(
            speech.shape[0] if speech is not None else 0,
            listen.shape[0] if listen is not None else 0,
        )
    s = speech if speech is not None else np.zeros(n, dtype=np.float32)
    l = listen if listen is not None else np.zeros(n, dtype=np.float32)
    return _fit_duration(s, n), _fit_duration(l, n)


def _chunk_window(pipeline: Pipeline) -> int:
    mg = pipeline._motion_generator
    return (mg.chunk_size + mg.future_size) * mg.frame_len + mg.audio_shift


def _chunk_step(pipeline: Pipeline) -> int:
    return pipeline._motion_generator.chunk_size * pipeline._motion_generator.frame_len


def _slice_chunks(audio: np.ndarray, window: int, step: int) -> list[np.ndarray]:
    n_steps = max(1, (len(audio) + step - 1) // step)
    chunks = []
    for i in range(n_steps):
        start = i * step
        piece = audio[start : start + window]
        if len(piece) < window:
            piece = np.pad(piece, (0, window - len(piece)))
        chunks.append(piece)
    return chunks


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def load_models(
    avatar_id: str = "maria",
    avatar_ids: list[str] | None = None,
    out_size: tuple[int, int] = (720, 1280),
    download_workers: int = 4,
    **_,
) -> tuple[Pipeline, dict]:
    """Build the AVTR-1 pipeline + avatar registry.

    Downloads any missing artifacts from HuggingFace and wires the full
    speech-to-motion + renderer stack. Requires the AVTR-1 TRT engines to
    be built first (``scripts/build_avtr1_engines.py``).

    Args:
        avatar_id:        Avatar to pre-load (used if ``avatar_ids`` is None).
        avatar_ids:       Explicit list of avatar IDs to pre-load. Overrides
                          ``avatar_id`` when given.
        out_size:         ``(H, W)`` the pipeline operates at.
        download_workers: Parallel HuggingFace download threads.

    Returns:
        ``(pipeline, avatar_registry)`` where ``avatar_registry`` is a
        ``dict[str, Avatar]``.
    """
    ids = avatar_ids if avatar_ids is not None else [avatar_id]
    pipeline, registry = Pipeline.from_artifacts(
        avatar_ids=ids,
        out_size=out_size,
        download_workers=download_workers,
    )
    return pipeline, registry


def generate(
    pipeline: Pipeline,
    avatar_registry: dict,
    avatar_id: str,
    speech_path: str | Path | None = None,
    output_path: str | Path = "demo_output.mp4",
    listen_path: str | Path | None = None,
    duration: float | None = None,
    bg_id: str = "plain_white",
    mux_audio: bool = True,
    stream_frames: bool = True,
    verbose: bool = True,
    **_,
) -> str:
    """Render one talking-head video from audio for a pre-built avatar.

    Args:
        pipeline:         Pipeline from :func:`load_models`.
        avatar_registry:  ``dict[str, Avatar]`` from :func:`load_models`.
        avatar_id:        Which avatar to render (must be in the registry).
        speech_path:      Driving speech audio (any format soundfile reads).
        output_path:      Output mp4 path.
        listen_path:      Optional "listen" track (idle/listening motion).
        duration:         Force render duration (s); audio trimmed/padded.
        bg_id:            Background ID registered in the pipeline.
        mux_audio:        Mux the speech track into the output video.
        stream_frames:    Per-frame streaming (True) vs batched (False).
        verbose:          Print progress.

    Returns:
        The output path as a string.
    """
    if avatar_id not in avatar_registry:
        raise KeyError(
            f"Unknown avatar_id {avatar_id!r}; registered: {sorted(avatar_registry)}"
        )
    avatar = avatar_registry[avatar_id]

    speech_raw = _load_mono_16k(speech_path) if speech_path else None
    listen_raw = _load_mono_16k(listen_path) if listen_path else None
    speech, listen = _align_tracks(speech_raw, listen_raw, duration)

    if verbose:
        print(
            f"Audio: {speech.shape[0] / SAMPLE_RATE:.2f}s "
            f"(speech={'set' if speech_path else 'silence'}, "
            f"listen={'set' if listen_path else 'silence'})"
        )

    window = _chunk_window(pipeline)
    step = _chunk_step(pipeline)
    frames_per_chunk = pipeline._motion_generator.chunk_size

    speech_chunks = _slice_chunks(speech, window, step)
    listen_chunks = _slice_chunks(listen, window, step)
    n_chunks = len(speech_chunks)
    if verbose:
        print(
            f"Chunks: {n_chunks}  frames: {n_chunks * frames_per_chunk}  "
            f"({n_chunks * frames_per_chunk / FPS:.1f}s at {FPS} fps)"
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_h, out_w = avatar.source.shape[-2:]

    audio_path = speech_path if (mux_audio and speech_path is not None) else None
    writer = imageio_ffmpeg.write_frames(
        str(output_path),
        size=(out_w, out_h),
        fps=FPS,
        codec="libx264",
        pix_fmt_in="yuv420p",
        pix_fmt_out="yuv420p",
        quality=8,
        macro_block_size=1,
        audio_path=str(audio_path) if audio_path is not None else None,
        audio_codec="aac" if audio_path is not None else None,
    )
    writer.send(None)

    options = RenderOptions(
        pixel_format="yuv_i420", bg_id=bg_id, stream_frames=stream_frames
    )
    state = None
    produced = 0
    chunk_times: list[float] = []

    try:
        for i, (sp, ls) in enumerate(zip(speech_chunks, listen_chunks)):
            t0 = time.perf_counter()
            chunk = Chunk(audio_speech=sp, audio_listen=ls)
            state, frames_iter = pipeline.process_chunk(avatar, chunk, state, options)
            for frame in frames_iter:
                writer.send(frame.data.tobytes())
                produced += 1
            chunk_times.append((time.perf_counter() - t0) * 1000)
            if verbose and ((i + 1) % 25 == 0 or i == n_chunks - 1):
                avg_ms = sum(chunk_times) / len(chunk_times)
                chunk_times.clear()
                print(
                    f"  chunk {i + 1}/{n_chunks} "
                    f"({produced} frames, {produced / FPS:.1f}s, avg {avg_ms:.0f} ms/chunk)"
                )
    finally:
        writer.close()

    if verbose:
        print(f"\nDone. {produced} frames ({produced / FPS:.1f}s) -> {output_path}")
    return str(output_path)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speech", type=str, default=None, help="Speech / self audio")
    parser.add_argument("--listen", type=str, default=None, help="Listen / other audio")
    parser.add_argument("--duration", type=float, default=None,
                        help="Force render duration in seconds")
    parser.add_argument("--avatar", default="maria", help="Avatar ID to render")
    parser.add_argument("--out", type=str, default="demo_output.mp4")
    parser.add_argument("--bg", default="plain_white", help="Background ID")
    parser.add_argument("--no-mux", dest="mux", action="store_false",
                        help="Don't mux the speech audio into the output video.")
    parser.add_argument("--stream-frames", action=argparse.BooleanOptionalAction,
                        default=True, help="Per-frame streaming (default: on).")
    args = parser.parse_args()

    if args.speech is None and args.listen is None and args.duration is None:
        parser.error("Provide at least one of --speech, --listen, --duration.")

    print(f"Loading pipeline for avatar '{args.avatar}'...")
    print("  (models download from HuggingFace on first run — may take a few minutes)")
    pipeline, registry = load_models(avatar_id=args.avatar)

    generate(
        pipeline=pipeline,
        avatar_registry=registry,
        avatar_id=args.avatar,
        speech_path=args.speech,
        output_path=args.out,
        listen_path=args.listen,
        duration=args.duration,
        bg_id=args.bg,
        mux_audio=args.mux,
        stream_frames=args.stream_frames,
    )


if __name__ == "__main__":
    main()
