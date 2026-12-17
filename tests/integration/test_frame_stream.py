"""Scene detection reads frames through our ffmpeg (``frame_stream``).

Regression, 2026-12-17: on Intel Macs the opencv-python wheel has no ffmpeg
inside and reads through AVFoundation. A frame it could not read made the
position NaN, PySceneDetect's decoding thread died without saying so, and
``detect_scenes`` waited forever (found by cutman-ai's CI on macos-15-intel:
the run stopped at its 40-minute limit). The videos below are the formats
that hung or failed there: 4:4:4 (what ffmpeg makes by default from lavfi),
4:2:2 10 bit, and a camera that skips a second.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from autocut.video.frame_stream import FFmpegVideoStream, FrameStreamError
from autocut.video.scene_detect import SceneDetectError, detect_scenes

pytestmark = pytest.mark.integration


def _ffmpeg(*args: str) -> None:
    completed = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", *args],
        capture_output=True,
        check=False,
        timeout=120,
    )
    if completed.returncode != 0:
        message = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"failed to build fixture video: {message}")


@pytest.fixture
def two_shot_video(tmp_path: Path) -> Path:
    """3 s of red then 3 s of blue, 30 fps, 4:4:4: one hard cut at 3.0 s."""
    out = tmp_path / "two_shots.mp4"
    _ffmpeg(
        "-f", "lavfi", "-i", "color=c=red:size=320x240:rate=30:duration=3",
        "-f", "lavfi", "-i", "color=c=blue:size=320x240:rate=30:duration=3",
        "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv444p", str(out),
    )  # fmt: skip
    return out


def _read_all(path: Path) -> tuple[int, list[float]]:
    stream = FFmpegVideoStream(path)
    times: list[float] = []
    try:
        while stream.read() is not False:
            times.append(stream.position_ms / 1000.0)
    finally:
        stream.close()
    return stream.frame_number, times


def test_finds_the_hard_cut(two_shot_video: Path) -> None:
    scenes = detect_scenes(two_shot_video)
    assert len(scenes) == 2
    assert scenes[0].start.total_seconds() == pytest.approx(0.0)
    assert scenes[1].start.total_seconds() == pytest.approx(3.0, abs=0.05)
    assert scenes[1].end.total_seconds() == pytest.approx(6.0, abs=0.1)


def test_every_frame_once_with_its_real_time(two_shot_video: Path) -> None:
    frames, times = _read_all(two_shot_video)
    assert frames == 180
    assert times[0] == pytest.approx(0.0)
    assert times[30] == pytest.approx(1.0, abs=1e-3)
    assert times[-1] == pytest.approx(179 / 30, abs=1e-3)


def test_reads_422_10bit_prores(tmp_path: Path) -> None:
    out = tmp_path / "prores.mov"
    _ffmpeg(
        "-f", "lavfi", "-i", "testsrc=size=320x240:rate=25:duration=2",
        "-c:v", "prores_ks", "-profile:v", "2", "-pix_fmt", "yuv422p10le", str(out),
    )  # fmt: skip
    frames, _ = _read_all(out)
    assert frames == 50


def test_a_gap_in_the_video_is_not_filled(tmp_path: Path) -> None:
    """A camera that skips a second: no frame repeated, times stay real.

    Left alone, ffmpeg filled the gap with a repeated frame that had no time:
    the reader then waited for a time that never came.
    """
    out = tmp_path / "gap.mkv"
    _ffmpeg(
        "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30:duration=2",
        "-vf", "setpts='if(gte(N,30),PTS+30,PTS)'", "-fps_mode", "vfr",
        "-c:v", "libx264", "-preset", "ultrafast", str(out),
    )  # fmt: skip
    frames, times = _read_all(out)
    assert frames == 60
    assert times[29] == pytest.approx(29 / 30, abs=1e-3)
    assert times[30] == pytest.approx(2.0, abs=1e-3)
    assert times[-1] == pytest.approx(2.0 + 29 / 30, abs=1e-3)


def test_times_stay_exact_in_a_long_video(tmp_path: Path) -> None:
    """Past 1000 s older ffmpeg prints times in 10 ms steps: the exact one is used."""
    out = tmp_path / "late.mp4"
    _ffmpeg(
        "-f", "lavfi", "-i", "testsrc=size=160x120:rate=30:duration=2",
        "-vf", "setpts='if(gte(N,30),PTS+1200/TB,PTS)'", "-fps_mode", "vfr",
        "-c:v", "libx264", "-preset", "ultrafast", str(out),
    )  # fmt: skip
    frames, times = _read_all(out)
    assert frames == 60
    assert times[31] == pytest.approx(1201 + 1 / 30, abs=1e-4)
    assert times[-1] == pytest.approx(1201 + 29 / 30, abs=1e-4)


def test_unreadable_file_is_an_error_not_a_hang(tmp_path: Path) -> None:
    junk = tmp_path / "not_a_video.mp4"
    junk.write_bytes(b"\x00\x01garbage" * 4096)
    with pytest.raises(SceneDetectError):
        detect_scenes(junk)


def test_truncated_file_keeps_what_was_read(two_shot_video: Path, tmp_path: Path) -> None:
    """A file cut short: the frames before the damage still count."""
    mkv = tmp_path / "whole.mkv"
    _ffmpeg("-i", str(two_shot_video), "-c", "copy", str(mkv))
    half = tmp_path / "half.mkv"
    half.write_bytes(mkv.read_bytes()[: mkv.stat().st_size // 2])
    frames, _ = _read_all(half)
    assert 0 < frames < 180


def test_a_stuck_ffmpeg_is_stopped(two_shot_video: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_popen = subprocess.Popen

    def silent_child(args: list[str], **kwargs: object) -> subprocess.Popen[bytes]:
        if "rawvideo" in args:  # the decoder, not ffprobe: one that never writes a byte
            args = [sys.executable, "-c", "import time; time.sleep(60)"]
        return real_popen(args, **kwargs)  # type: ignore[call-overload,no-any-return]

    monkeypatch.setattr(subprocess, "Popen", silent_child)
    stream = FFmpegVideoStream(two_shot_video, stall_timeout=0.5)
    try:
        with pytest.raises(FrameStreamError, match="stopped answering"):
            stream.read()
    finally:
        stream.close()


def test_close_stops_ffmpeg_and_can_be_repeated(two_shot_video: Path) -> None:
    stream = FFmpegVideoStream(two_shot_video)
    assert stream.position.seconds == 0.0  # asked before any frame: never raises
    assert stream.read() is not False
    stream.close()
    stream.close()
    assert stream._process.poll() is not None


def test_survives_a_hostile_filename(two_shot_video: Path, tmp_path: Path) -> None:
    hostile = tmp_path / "名前 & видео; 🔥 'ko'.mp4"
    shutil.copy(two_shot_video, hostile)
    assert len(detect_scenes(hostile)) == 2
