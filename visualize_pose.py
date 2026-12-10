"""
visualize_pose.py
Origin: slt-demo only.
Renders MediaPipe pose, hand, and facial mesh keypoints with colored skeletons,
facial detail differentiation (green details, blue mesh), and bounding boxes
(blue for face, red for right hand, purple for left hand) onto video frames.
Every video is scaled to 1080p height (smaller ones up, larger ones down, aspect ratio kept),
so all points, lines, and boxes have the same size and are rendered with anti-aliasing without pixelation.
Encodes the output as a high-definition H.264 MP4 video for browser playback.
"""

import os
import tempfile
import time
import subprocess
import cv2
import numpy as np

from handle_logging import make_emitter
from handle_video import get_ffmpeg_bin

# ==============================================================================
# 1. LANDMARK SKELETON CONNECTIONS & FACIAL DETAIL INDICES
# ==============================================================================

# MediaPipe Pose landmark connections (torso & arms)
POSE_CONNECTIONS = [
    # Torso & Shoulders
    (11, 12), (11, 23), (12, 24), (23, 24),
    # Left Arm
    (11, 13), (13, 15),
    # Right Arm
    (12, 14), (14, 16),
]

# MediaPipe Hand landmark connections (21 points)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index finger
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle finger
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring finger
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky finger
    (0, 17)                                # Palm base
]

# MediaPipe Face Mesh landmark indices for facial details (eyes, eyebrows, lips, nose)
FACEMESH_LIPS = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
    185, 40, 39, 37, 0, 267, 269, 270, 409, 415, 310, 311, 312, 13, 82, 81, 42, 183, 78
]
FACEMESH_LEFT_EYE = [
    263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466,
    468, 469, 470, 471, 472
]
FACEMESH_LEFT_EYEBROW = [276, 283, 282, 295, 300, 293, 334, 296, 336, 285]
FACEMESH_RIGHT_EYE = [
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
    473, 474, 475, 476, 477
]
FACEMESH_RIGHT_EYEBROW = [46, 53, 52, 65, 70, 63, 105, 66, 107, 55]
FACEMESH_NOSE = [1, 2, 98, 327, 168, 6, 197, 195, 5, 4, 19, 94, 275, 45, 220, 115]

FACE_DETAIL_INDICES = set(
    FACEMESH_LIPS + FACEMESH_LEFT_EYE + FACEMESH_LEFT_EYEBROW +
    FACEMESH_RIGHT_EYE + FACEMESH_RIGHT_EYEBROW + FACEMESH_NOSE
)

# Colors (RGB): one per body part, used for its points, lines and bounding box
COLOR_POSE = (0, 230, 118)            # Green: body skeleton and joints
COLOR_FACE = (0, 136, 255)            # Blue: face mesh and face box
COLOR_FACE_DETAILS = (0, 230, 118)    # Green: facial details (eyes, eyebrows, nose, lips)
COLOR_LEFT_HAND = (181, 72, 255)      # Purple: left hand and its box
COLOR_RIGHT_HAND = (255, 51, 51)      # Red: right hand and its box
COLOR_JOINT = (255, 255, 255)         # White: outline of the joint circles

OVERLAY_OPACITY = 0.88    # The drawing is blended over the video frame with this opacity
OUTPUT_HEIGHT = 1080      # Every keypoint video is scaled to this height (up or down), so points and lines have one size


def get_bbox(kps: dict, part: str):
    """
    Bounding box [x_min, y_min, x_max, y_max] of a part ('face', 'left_hand', 'right_hand'), as computed
    by predict_pose (kps['bbox_<part>']), or None if the part wasn't detected in this frame.
    """
    bbox = kps.get(f"bbox_{part}")
    if bbox is not None and len(bbox) >= 4:
        x1, y1, x2, y2 = [int(round(float(c))) for c in bbox[:4]]
        if x2 > x1 and y2 > y1:
            return [x1, y1, x2, y2]
    return None


# ==============================================================================
# 2. FRAME DRAWING LOGIC (1080p UPSCALE & CRISP VECTOR RENDERING)
# ==============================================================================

def draw_keypoints_frame(frame: np.ndarray, kps: dict, target_width: int, target_height: int) -> np.ndarray:
    """
    Overlays colored keypoint circles, skeleton connection lines, and bounding boxes
    on an RGB image frame. The frame is scaled (up or down) to target_width x target_height using Lanczos
    interpolation, and all vector elements are drawn at full resolution with anti-aliasing (LINE_AA)
    for sharp, unpixelated results.
    """
    orig_h, orig_w = frame.shape[:2]

    # Handle resolution scaling
    if target_width != orig_w or target_height != orig_h:
        scaled_frame = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_LANCZOS4)
        scale_x = target_width / float(orig_w)
        scale_y = target_height / float(orig_h)
    else:
        scaled_frame = frame.copy()
        scale_x, scale_y = 1.0, 1.0

    # Line thicknesses and point radii scale with the output height (640x480 is the reference)
    hd_ref_scale = target_height / 480.0
    th_box = max(2, int(round(1.8 * hd_ref_scale)))
    th_line = max(2, int(round(1.8 * hd_ref_scale)))
    rad_joint = max(3, int(round(2.6 * hd_ref_scale)))
    rad_face = max(2, int(round(1.2 * hd_ref_scale)))
    th_hand = max(2, int(round(1.5 * hd_ref_scale)))
    rad_hand = max(3, int(round(2.2 * hd_ref_scale)))

    canvas = scaled_frame.copy()
    layer = canvas.copy()

    # Helper to scale bounding box
    def scale_box(b):
        if not b:
            return None
        return [
            max(0, int(round(b[0] * scale_x))),
            max(0, int(round(b[1] * scale_y))),
            min(target_width, int(round(b[2] * scale_x))),
            min(target_height, int(round(b[3] * scale_y)))
        ]

    # Helper to scale landmarks list
    def scale_pts(pts):
        if len(pts) == 0:
            return []
        arr = np.array(pts, dtype=float)
        arr[:, 0] *= scale_x
        arr[:, 1] *= scale_y
        return arr

    # 1. Bounding Boxes
    for part, color in (("face", COLOR_FACE), ("left_hand", COLOR_LEFT_HAND), ("right_hand", COLOR_RIGHT_HAND)):
        box = scale_box(get_bbox(kps, part))
        if box and (box[2] > box[0]) and (box[3] > box[1]):
            cv2.rectangle(layer, (box[0], box[1]), (box[2], box[3]), color, th_box, cv2.LINE_AA)

    # 2. Pose (Torso & Arms)
    p_pts = scale_pts(kps.get('pose_landmarks', []))
    if len(p_pts) > 0:
        for p1, p2 in POSE_CONNECTIONS:
            if p1 < len(p_pts) and p2 < len(p_pts):
                pt1 = (int(round(p_pts[p1][0])), int(round(p_pts[p1][1])))
                pt2 = (int(round(p_pts[p2][0])), int(round(p_pts[p2][1])))
                cv2.line(layer, pt1, pt2, COLOR_POSE, th_line + 1, cv2.LINE_AA)
        for idx in range(11, min(25, len(p_pts))):
            x, y = int(round(p_pts[idx][0])), int(round(p_pts[idx][1]))
            cv2.circle(layer, (x, y), rad_joint, COLOR_JOINT, -1, cv2.LINE_AA)
            cv2.circle(layer, (x, y), max(1, rad_joint - 1), COLOR_POSE, -1, cv2.LINE_AA)

    # 3. Face Mesh (Blue base with Green details)
    f_pts = scale_pts(kps.get('face_landmarks', []))
    for idx, pt in enumerate(f_pts):
        x, y = int(round(pt[0])), int(round(pt[1]))
        col = COLOR_FACE_DETAILS if idx in FACE_DETAIL_INDICES else COLOR_FACE
        cv2.circle(layer, (x, y), rad_face, col, -1, cv2.LINE_AA)

    # 4. Hands (Purple left, Red right: skeleton & points)
    for part, color in (("left_hand", COLOR_LEFT_HAND), ("right_hand", COLOR_RIGHT_HAND)):
        h_pts = scale_pts(kps.get(f'{part}_landmarks', []))
        if len(h_pts) == 0:
            continue
        for p1, p2 in HAND_CONNECTIONS:
            if p1 < len(h_pts) and p2 < len(h_pts):
                pt1 = (int(round(h_pts[p1][0])), int(round(h_pts[p1][1])))
                pt2 = (int(round(h_pts[p2][0])), int(round(h_pts[p2][1])))
                cv2.line(layer, pt1, pt2, color, th_hand, cv2.LINE_AA)
        for pt in h_pts:
            x, y = int(round(pt[0])), int(round(pt[1]))
            cv2.circle(layer, (x, y), rad_hand, COLOR_JOINT, -1, cv2.LINE_AA)
            cv2.circle(layer, (x, y), max(1, rad_hand - 1), color, -1, cv2.LINE_AA)

    # Blend the drawing over the frame
    return cv2.addWeighted(layer, OVERLAY_OPACITY, canvas, 1.0 - OVERLAY_OPACITY, 0)


# ==============================================================================
# 3. VIDEO RENDERER & HIGH-DEFINITION H.264 ENCODING
# ==============================================================================

# Keypoint video and keypoint JSON of each translation, saved side by side in the temp folder
KEYPOINTS_DIR = os.path.join(tempfile.gettempdir(), "slt_keypoints")


def new_keypoints_paths() -> tuple:
    """(json_path, video_path) for one translation, sharing one timestamp so the pair is easy to find."""
    os.makedirs(KEYPOINTS_DIR, exist_ok=True)
    stamp = int(time.time() * 1000)
    return (os.path.join(KEYPOINTS_DIR, f"keypoints_{stamp}.json"),
            os.path.join(KEYPOINTS_DIR, f"keypoints_1080p_{stamp}.mp4"))


def render_keypoints_video(video_frames: list, keypoints_list: list, fps: float, out_path: str, start_time=None, log_callback=None) -> str:
    """
    Draws keypoints across all video frames, scaled to OUTPUT_HEIGHT (1080p) whatever the source size,
    and encodes them with ffmpeg into a crisp, web-playable H.264 MP4 file.

    Args:
        video_frames (list): List of RGB numpy image frames.
        keypoints_list (list): List of dictionary objects containing per-frame landmarks.
        fps (float): Frame rate of the source video.
        out_path (str): Where to write the MP4 (see new_keypoints_paths).
        start_time: Optional start timestamp for alignment logging.
        log_callback: Optional callback for streaming logs.

    Returns:
        str: Absolute path to the generated keypoint overlay video file, or "" if rendering failed.
    """
    if not video_frames or not keypoints_list:
        return ""

    emit_log = make_emitter(start_time, log_callback)

    try:
        total_render_frames = len(video_frames)
        emit_log(f"  [1e] Rendering keypoint overlay video ({total_render_frames} frames)...", 0.75)

        # Every keypoint video is scaled to OUTPUT_HEIGHT (up or down), keeping the aspect ratio,
        # so points, lines and boxes have the same size in every video
        orig_h, orig_w = video_frames[0].shape[:2]
        out_h = OUTPUT_HEIGHT
        out_w = int(round(orig_w * (OUTPUT_HEIGHT / float(orig_h))))

        # Dimensions must be divisible by 2 for H.264 codec
        out_w = (out_w // 2) * 2
        out_h = (out_h // 2) * 2

        cmd = [
            get_ffmpeg_bin(), "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{out_w}x{out_h}",
            "-pix_fmt", "rgb24",
            "-r", str(fps),
            "-i", "-",
            "-r", str(fps),
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "18",         # Near lossless visual quality
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            out_path
        ]

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for frame_idx, (frame, kps) in enumerate(zip(video_frames, keypoints_list)):
            drawn = draw_keypoints_frame(frame, kps, out_w, out_h)
            proc.stdin.write(drawn.tobytes())
            if (frame_idx + 1) % 30 == 0 or (frame_idx + 1) == total_render_frames:
                pct = int(((frame_idx + 1) / total_render_frames) * 100)
                emit_log(f"      [1e] Rendering: {frame_idx + 1}/{total_render_frames} frames ({pct}%)", 0.75 + 0.15 * ((frame_idx + 1) / total_render_frames))
        proc.stdin.close()
        proc.wait()

        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            emit_log("  [1e] Keypoint video rendered", 0.90)
            return out_path
        emit_log("  [1e] WARNING: keypoint video could not be rendered (empty file)", 0.90)
    except Exception as e:
        emit_log(f"  [1e] WARNING: keypoint video could not be rendered: {e}", 0.90)

    return ""
