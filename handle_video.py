"""
handle_video.py
Video encoding with ffmpeg: H.264 for the browser and OpenCV, 30 fps for webcam recordings.
Origin: slt-demo only.

IMPORTANT: only webcam recordings are converted to WEBCAM_FPS (30 fps). Uploaded videos and examples
keep their own frame rate, like the training videos (see TECHNICAL.md, 'handle_video.py').
"""

import os
import shutil
import hashlib
import tempfile
import subprocess
from functools import lru_cache

import cv2

# IMPORTANT: webcam recordings (recorded by the browser with a variable frame rate) are converted to this
# frame rate. It is also assumed for any video whose frame rate can't be read.
WEBCAM_FPS = 30


# ==============================================================================
# 1. FFMPEG
# ==============================================================================

@lru_cache(maxsize=1)
def get_ffmpeg_bin() -> str:
    """Resolves an ffmpeg executable: imageio_ffmpeg's bundled binary, then system PATH."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    return shutil.which("ffmpeg") or "ffmpeg"


def transcode_to_h264(src: str, dst: str, fps: int = None) -> bool:
    """
    Re-encodes src into a browser/OpenCV compatible H.264 MP4 at dst (without audio, the model doesn't use it).
    Keeps the source frame rate unless fps is given. Returns True if dst was written.
    """
    cmd = [get_ffmpeg_bin(), "-y", "-i", src]
    if fps:
        cmd += ["-r", str(fps)]
    cmd += [
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "22",
        "-pix_fmt", "yuv420p",
        "-an",
        "-movflags", "+faststart",
        dst,
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            last_line = res.stderr.strip().splitlines()[-1] if res.stderr.strip() else f"exit code {res.returncode}"
            print(f"WARNING: ffmpeg could not convert {src}: {last_line}")
    except Exception as e:
        print(f"WARNING: ffmpeg could not convert {src}: {e}")
    return os.path.exists(dst) and os.path.getsize(dst) > 0


# ==============================================================================
# 2. UPLOADED VIDEOS
# ==============================================================================

def ensure_web_compatible_video(video_path):
    """
    Ensures the video is H.264 (playable in the browser and readable by OpenCV), re-encoding it otherwise.
    IMPORTANT: the frame rate is kept, so uploaded videos reach the model at their own frame rate (see TECHNICAL.md, 'handle_video.py').
    """
    path_str = str(video_path) if video_path else ""
    if not path_str or not os.path.exists(path_str):
        return path_str

    # Check if already H.264
    try:
        cap = cv2.VideoCapture(path_str)
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        fourcc_str = ''.join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)]).lower()
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        if fourcc_str in ['h264', 'avc1'] and frame_count > 0:
            return path_str
    except Exception:
        pass

    # Transcode to standard H.264 (same frame rate) using ffmpeg, cached per source file. The cache key covers the
    # full path, size and exact mtime, so different uploads that share a name never collide.
    try:
        stat = os.stat(path_str)
        source_key = f"{os.path.abspath(path_str)}|{stat.st_size}|{stat.st_mtime_ns}"
        cache_id = hashlib.sha1(source_key.encode("utf-8")).hexdigest()[:16]
        base, _ = os.path.splitext(os.path.basename(path_str))

        out_dir = os.path.join(tempfile.gettempdir(), "slt_h264_videos", cache_id)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{base}.mp4")

        if (os.path.exists(out_path) and os.path.getsize(out_path) > 0) or transcode_to_h264(path_str, out_path):
            return out_path
    except Exception as e:
        print(f"WARNING: could not convert {path_str} to H.264: {e}")

    return path_str
