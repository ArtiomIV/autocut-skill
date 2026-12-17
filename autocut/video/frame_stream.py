"""The frames of a video for PySceneDetect, decoded by OUR ffmpeg.

PySceneDetect reads through OpenCV by default, and OpenCV is only as good as
the wheel it comes in: the one for Intel Macs is built WITHOUT ffmpeg and
falls back to the system reader (AVFoundation). There, a frame that cannot be
read makes the position of the video NaN, the decoding thread dies before
saying it is done, and ``detect_scenes`` waits for it forever.

ffmpeg is already a hard dependency on every platform (``ffmpeg_path``), so
the frames come from there: one reader, the same results everywhere.

Two choices keep the results those of the OpenCV reader, pixel by pixel:

- colours are converted with the BT.601 matrix, whatever the file declares,
  because that is what OpenCV does. The detector's score compares colours
  with a fixed threshold: another matrix moves borderline cuts.
- every decoded frame comes out once, with its REAL time (``showinfo``).
  Phones record at a variable rate, and some declare 2000 fps: a time worked
  out from the frame number would be wrong.
"""

from __future__ import annotations

import logging
import queue
import re
import subprocess
import threading
import time
from collections import deque
from fractions import Fraction
from functools import lru_cache
from io import BufferedReader
from pathlib import Path
from typing import IO, cast

import numpy as np
from scenedetect import FrameTimecode
from scenedetect.common import Timecode, framerate_to_fraction
from scenedetect.video_stream import VideoStream

from autocut.video.ffmpeg_path import FFmpegResolveError, ffmpeg_binary
from autocut.video.probe import FFprobeError, probe_video

log = logging.getLogger(__name__)

# Nothing at all from ffmpeg for this long: it is stuck (a disk gone, a file
# it cannot get through), and waiting longer would hang the whole analysis.
_STALL_TIMEOUT_SEC = 60.0

# ffmpeg before 7.1 prints `pts_time` with 6 significant digits (10 ms steps
# past 1000 s): the time is worked out from the exact `pts` and time base.
_TIME_BASE_RE = re.compile(rb"\bconfig in time_base:\s*(\d+)/(\d+)")
_PTS_RE = re.compile(rb"\bn:\s*\d+\s+pts:\s*(\S+)")
_MICROSECONDS = Fraction(1, 1_000_000)


class FrameStreamError(RuntimeError):
    """ffmpeg is missing, cannot decode the video, or stopped answering."""


@lru_cache(maxsize=4)
def _every_frame_once(binary: str) -> tuple[str, ...]:
    """The option that makes ffmpeg write each decoded frame exactly once.

    Left alone, ffmpeg fills a gap in the video (a camera that skips a second)
    by repeating a frame: a repeated frame has no ``showinfo`` line, and the
    times no longer match the frames. ``-fps_mode`` exists since ffmpeg 5.1;
    ``-vsync`` is its old name, on the way out.
    """
    try:
        result = subprocess.run(  # noqa: S603 - fixed args list, no shell
            [binary, "-hide_banner", "-h", "long"],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=30, check=False,
        )  # fmt: skip
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise FrameStreamError(f"failed to invoke ffmpeg: {exc}") from exc
    if b"-fps_mode" in result.stdout:
        return ("-fps_mode", "passthrough")
    return ("-vsync", "0")


class FFmpegVideoStream(VideoStream):  # type: ignore[misc, unused-ignore]
    """A forward-only ``VideoStream`` fed by an ffmpeg child process.

    Frames come as stored in the file, not turned upright: the detector
    compares each frame with the one before, which way is up does not matter.
    Always ``close()`` it.
    """

    BACKEND_NAME = "autocut-ffmpeg"

    def __init__(
        self,
        path: str | Path,
        *,
        ffmpeg_path: str | None = None,
        stall_timeout: float = _STALL_TIMEOUT_SEC,
    ) -> None:
        self._path = Path(path)
        try:
            meta = probe_video(self._path)
            binary = ffmpeg_binary(ffmpeg_path)
        except (FFprobeError, FFmpegResolveError) as exc:
            raise FrameStreamError(str(exc)) from exc
        self._size = (meta.width, meta.height)
        self._rate: Fraction = framerate_to_fraction(meta.fps)
        self._duration_sec = meta.duration_sec
        self._frames = 0
        self._first_pts = 0.0
        self._seconds = 0.0
        self._times: queue.SimpleQueue[float | None] = queue.SimpleQueue()
        self._messages: deque[str] = deque(maxlen=5)
        self._stalled = False
        self._waiting_since: float | None = None
        self._closed = threading.Event()

        width, height = self._size
        # sidedata: what cameras attach to each frame (timecodes, HDR, notes)
        # is of no use here, and showinfo would print all of it.
        filters = (
            f"sidedata=mode=delete,showinfo=checksum=0,"
            f"scale={width}:{height}:in_color_matrix=bt601:flags=bicubic"
        )
        args = [
            binary, "-nostdin", "-hide_banner", "-nostats", "-loglevel", "info",
            "-noautorotate", "-i", str(self._path),
            "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", filters,
            *_every_frame_once(binary), "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
        ]  # fmt: skip
        try:
            self._process = subprocess.Popen(  # noqa: S603 - fixed args list, no shell
                args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
        except OSError as exc:
            raise FrameStreamError(f"failed to invoke ffmpeg: {exc}") from exc
        if self._process.stdout is None or self._process.stderr is None:  # pragma: no cover
            raise FrameStreamError("ffmpeg started without its pipes")
        self._stdout = cast("BufferedReader", self._process.stdout)
        self._stderr: IO[bytes] = self._process.stderr
        self._log_reader = threading.Thread(target=self._read_log, daemon=True)
        self._log_reader.start()
        threading.Thread(target=self._watch, args=(stall_timeout,), daemon=True).start()

    # -- the child process ---------------------------------------------------

    def _read_log(self) -> None:
        """The time of every frame, and ffmpeg's last words for an error."""
        try:
            time_base: Fraction | None = None
            for line in self._stderr:
                base = _TIME_BASE_RE.search(line)
                if base is not None and int(base[2]) > 0:
                    time_base = Fraction(int(base[1]), int(base[2]))
                    continue
                match = _PTS_RE.search(line)
                if match is None:
                    if b"showinfo" not in line and line.strip():
                        self._messages.append(line.decode("utf-8", errors="replace").strip())
                    continue
                try:
                    if time_base is None:
                        raise ValueError("no time base")
                    self._times.put(float(int(match[1]) * time_base))
                except ValueError:  # NOPTS: the frame has no time of its own
                    self._times.put(float("nan"))
        except (OSError, ValueError):  # the pipe was closed under us
            pass
        finally:
            self._times.put(None)

    def _watch(self, stall_timeout: float) -> None:
        """Stop an ffmpeg that keeps a ``read`` waiting for too long."""
        while not self._closed.wait(min(1.0, stall_timeout / 4)):
            since = self._waiting_since
            if since is not None and time.monotonic() - since > stall_timeout:
                self._stalled = True
                self._process.kill()
                return

    def close(self) -> None:
        """Stop ffmpeg and release its pipes. Safe to call twice."""
        self._closed.set()
        if self._process.poll() is None:
            self._process.kill()
        self._process.wait()
        self._log_reader.join(timeout=5.0)
        self._stdout.close()
        self._stderr.close()

    # -- reading -------------------------------------------------------------

    def read(self, decode: bool = True) -> np.ndarray | bool:
        """The next frame (BGR), or False at the end of the video."""
        width, height = self._size
        frame = np.empty((height, width, 3), dtype=np.uint8)
        self._waiting_since = time.monotonic()
        try:
            got = self._stdout.readinto(frame.data.cast("B"))
            if got < frame.nbytes:
                self._check_end()
                return False
            seconds = self._times.get()
        finally:
            self._waiting_since = None
        if seconds is None:
            raise FrameStreamError(f"ffmpeg gave no time for frame {self._frames + 1}")
        if self._frames == 0:
            self._first_pts = 0.0 if seconds != seconds else seconds
        elif seconds != seconds:  # NaN: one frame after the last one
            seconds = self._first_pts + self._seconds + float(1 / self._rate)
        self._seconds = max(0.0, seconds - self._first_pts) if seconds == seconds else 0.0
        self._frames += 1
        return frame if decode else True

    def _check_end(self) -> None:
        """No more frames: the end of the video, or a failure?"""
        if self._stalled:
            raise FrameStreamError("ffmpeg stopped answering while reading the video")
        code = self._process.wait()
        self._log_reader.join(timeout=5.0)
        if self._frames == 0:
            detail = " | ".join(self._messages) or "no message"
            raise FrameStreamError(f"ffmpeg could not read any frame (exit {code}): {detail}")
        if code != 0:
            # What was read is good: the scenes found so far still stand, as
            # with the OpenCV reader.
            log.warning(
                "ffmpeg stopped (exit %d) after %d frames of %s: %s",
                code, self._frames, self._path.name, " | ".join(self._messages),
            )  # fmt: skip

    # -- what PySceneDetect asks about ---------------------------------------

    @property
    def path(self) -> str:
        return str(self._path)

    @property
    def name(self) -> str:
        return self._path.stem

    @property
    def is_seekable(self) -> bool:
        return False

    @property
    def frame_rate(self) -> Fraction:
        return self._rate

    @property
    def duration(self) -> FrameTimecode:
        return self.base_timecode + self._duration_sec

    @property
    def frame_size(self) -> tuple[int, int]:
        return self._size

    @property
    def aspect_ratio(self) -> float:
        return 1.0

    @property
    def position(self) -> FrameTimecode:
        """Never raises: PySceneDetect asks for it while reporting an error."""
        pts = round(self._seconds / _MICROSECONDS)
        return FrameTimecode(Timecode(pts=pts, time_base=_MICROSECONDS), fps=self._rate)

    @property
    def position_ms(self) -> float:
        return self._seconds * 1000.0

    @property
    def frame_number(self) -> int:
        return self._frames

    def reset(self) -> None:
        raise NotImplementedError("this stream only goes forward")

    def seek(self, target: object) -> None:
        raise NotImplementedError("this stream only goes forward")
