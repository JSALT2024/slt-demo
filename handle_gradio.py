"""
handle_gradio.py
Manages Gradio event handlers, UI state transitions, and user interactions.
Origin: slt-demo only.
"""

import os
import html
import time
import queue
import tempfile
import threading
import traceback
import gradio as gr
from backend import process_input
from handle_video import transcode_to_h264, ensure_web_compatible_video, WEBCAM_FPS

# ==============================================================================
# 1. VIDEO PATHS
# ==============================================================================

def extract_video_path(val):
    """Path of a video value; gr.File, gr.Video and gr.State all pass it as a plain string (or None)."""
    return str(val) if val else ""


def format_video_display_name(video_input) -> str:
    """Video filename for the UI badge, capped at 20 chars + '...'."""
    name = os.path.basename(extract_video_path(video_input))
    return name[:20] + "..." if len(name) > 20 else name


# ==============================================================================
# 2. TRANSLATION WITH LIVE PROGRESS
# ==============================================================================

def start_translating_ui():
    """Shows the translation card with a queue spinner while the translation waits to start."""
    spinner_html = """<div class="translation-content-box"><div class="loading-container"><div class="pulse-spinner"></div><div class="queue-notice-text">Please wait, you are in queue...</div></div></div>"""
    return gr.update(visible=True), spinner_html, gr.update(visible=False), ""


def process_video_stream(input_video_path):
    """
    Generator yielding live animated progress bar and real-time console log lines
    directly to the Translation Display box, followed by the final translation result.
    """
    if not input_video_path:
        err_html = """<div class="translation-content-box"><div class="translation-notice">Please select or upload a video first.</div></div>"""
        yield err_html, gr.update(visible=False), ""
        return

    event_queue = queue.Queue()
    log_history = []
    current_state = {"progress": 0.0, "desc": "0. Initializing models..."}

    def on_log(text, time_label, progress=None):
        if progress is not None:
            current_state["progress"] = min(1.0, max(0.0, float(progress)))
        current_state["desc"] = text.strip()
        log_history.append((text.strip(), time_label))
        event_queue.put(("update", dict(current_state), list(log_history)))

    def worker():
        try:
            # The video is already prepared: uploads and trimmed videos are H.264 (own frame rate),
            # webcam recordings are H.264 at 30 fps, examples are used as they are
            res, kp_vid = process_input(input_video_path, log_callback=on_log)
            event_queue.put(("done", res, kp_vid))
        except Exception as ex:
            traceback.print_exc()
            event_queue.put(("error", str(ex)))

    t = threading.Thread(target=worker, daemon=True)
    t.start()

    last_html = ""
    while True:
        try:
            item = event_queue.get(timeout=0.08)
        except queue.Empty:
            if not t.is_alive():
                break
            continue

        msg_type = item[0]
        if msg_type == "update":
            state, history = item[1], item[2]
            pct = int(state["progress"] * 100)
            desc = html.escape(state["desc"])

            recent_logs_html = "".join(
                f'<div class="console-line">'
                f'<span class="console-msg">{html.escape(msg)}</span>'
                f'<span class="console-time">{html.escape(time_label)}</span>'
                f'</div>'
                for msg, time_label in history[-5:]
            )
            card_html = f"""<div class="translation-content-box live-progress-box">
                <div class="progress-badge-header">
                    <div class="pulse-spinner-small"></div>
                    <span class="progress-step-title">{desc}</span>
                    <span class="progress-step-percent">{pct}%</span>
                </div>
                <div class="custom-progress-bar-track">
                    <div class="custom-progress-bar-fill" style="width: {pct}%;"></div>
                </div>
                <div class="live-console-log">{recent_logs_html}</div>
            </div>"""
            if card_html != last_html:
                last_html = card_html
                yield card_html, gr.update(visible=False), ""

        elif msg_type == "done":
            res, kp_vid = item[1], item[2]
            content_html = f"""<div class="translation-content-box"><div class="translation-text">{html.escape(str(res).strip())}</div></div>"""
            has_kp = bool(kp_vid and os.path.exists(kp_vid))
            yield content_html, gr.update(visible=has_kp), kp_vid if has_kp else ""
            break

        elif msg_type == "error":
            err_html = f"""<div class="translation-content-box"><div class="translation-error">Error: {html.escape(item[1])}</div></div>"""
            yield err_html, gr.update(visible=False), ""
            break


# ==============================================================================
# 3. GRADIO EVENT HANDLERS FOR VIDEO INPUT
# ==============================================================================

# The helpers below return values for app.py's VIDEO_STATE_OUTPUTS, in this order:
# current_video, upload_file, record_yourself_btn, video_info_row, video_name_md, submit_btn, translation_card

def _video_name_badge(display_name):
    """Markdown update showing the active video's name."""
    return gr.update(value=f"<div class='video-name-badge'><b>{display_name}</b></div>")


def _no_video_state():
    """UI state with no active video: upload box and record button visible."""
    return (
        "",
        gr.update(visible=True, value=None),
        gr.update(visible=True),
        gr.update(visible=False),
        gr.update(value=""),
        gr.update(visible=False),
        gr.update(visible=False),
    )


def _video_selected_state(path, display_name):
    """UI state with an active video: name badge and Translate button visible."""
    return (
        path,
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=True),
        _video_name_badge(display_name),
        gr.update(visible=True),
        gr.update(visible=False),
    )


def _skip_video_state():
    """Leaves all VIDEO_STATE_OUTPUTS unchanged."""
    return tuple(gr.skip() for _ in range(7))


def handle_file_upload(file):
    """Handles video file upload, transcoding to H.264 (frame rate kept) and updating UI state."""
    if not file:
        return _no_video_state()
    return _video_selected_state(ensure_web_compatible_video(file), format_video_display_name(file))


def handle_remove_video():
    """Clears the currently active video and resets the upload box."""
    return _no_video_state()


def handle_select_example(ex_path):
    """Selects an example video, updates the active video badge, and enables translation."""
    if not ex_path:
        return _no_video_state()
    return _video_selected_state(ex_path, format_video_display_name(ex_path))


# ==============================================================================
# MODAL 1: WEBCAM RECORDING HANDLERS
# ==============================================================================

def open_record_modal():
    """Opens the webcam recording modal."""
    return gr.update(visible=True), None


def close_record_modal():
    """Closes the webcam recording modal without saving."""
    return gr.update(visible=False), None


WEBCAM_FILENAME = "webcam.mp4"


def _recording_path(payload):
    """Path of the webcam video from its raw payload (the recording events use preprocess=False)."""
    return (payload or {}).get("video", {}).get("path") or ""


def process_recorded_webcam_video(target_path):
    """
    Transcodes raw webcam recording to high-quality browser-compatible H.264 MP4.
    IMPORTANT: the browser records with a variable frame rate, so the recording is converted to WEBCAM_FPS (30 fps).
    Returns None if the conversion fails: a recording without a fixed frame rate is never used.
    """
    if not target_path or not os.path.exists(target_path):
        return None
    if os.path.basename(target_path) == WEBCAM_FILENAME:
        return target_path  # already transcoded

    out_dir = os.path.join(tempfile.gettempdir(), "slt_webcam_videos", str(int(time.time() * 1000)))
    os.makedirs(out_dir, exist_ok=True)
    webcam_path = os.path.join(out_dir, WEBCAM_FILENAME)
    if transcode_to_h264(target_path, webcam_path, fps=WEBCAM_FPS):
        return webcam_path
    print(f"WARNING: the webcam recording could not be converted to {WEBCAM_FPS} fps, so it is not used")
    return None


def handle_recording_change(rec_vid):
    """
    Runs whenever the webcam video changes: shows the Use/Trim buttons only once something was recorded,
    and swaps the raw WebM recording (no stored duration, so the player shows Infinity) for an H.264 MP4.
    Returns updates for (record_video, record_footer).
    """
    rec_path = _recording_path(rec_vid)
    compat_path = process_recorded_webcam_video(rec_path)
    if not compat_path:
        return gr.skip(), gr.update(visible=False)
    # Returning the MP4 triggers this event once more; it is then unchanged, so it's skipped
    new_value = gr.skip() if compat_path == rec_path else compat_path
    return new_value, gr.update(visible=True)


def _save_recording(rec_vid):
    """
    Transcodes the webcam recording and returns (compat_path, outputs), where outputs closes
    the record modal (record_modal, record_video) followed by VIDEO_STATE_OUTPUTS.
    """
    compat_path = process_recorded_webcam_video(_recording_path(rec_vid))
    if not compat_path:
        return None, (gr.update(visible=False), None, *_skip_video_state())
    display_name = format_video_display_name(compat_path)
    return compat_path, (gr.update(visible=False), None, *_video_selected_state(compat_path, display_name))


def save_record_direct(rec_vid):
    """Saves webcam recording directly to active video without trimming."""
    _, outputs = _save_recording(rec_vid)
    return outputs


def save_record_and_open_trim(rec_vid):
    """Saves webcam recording and immediately opens the preview & trimming modal."""
    compat_path, outputs = _save_recording(rec_vid)
    return (*outputs, gr.update(visible=bool(compat_path)), compat_path)


# ==============================================================================
# MODAL 2: PREVIEW & TRIMMING HANDLERS
# ==============================================================================

def open_preview_modal(curr_vid):
    """Opens the preview & trimming modal with the current video loaded."""
    target_path = extract_video_path(curr_vid)
    if not target_path or not os.path.exists(target_path):
        return gr.update(visible=False), None
    return gr.update(visible=True), target_path


def close_preview_modal():
    """Instantly closes the preview modal without touching or reloading the video."""
    return gr.update(visible=False)


def save_preview_and_trim(trimmed_vid, curr_vid):
    """Applies trimmed video if modified, or keeps existing."""
    target_path = extract_video_path(trimmed_vid)
    if not target_path or not os.path.exists(target_path):
        target_path = extract_video_path(curr_vid)

    if not target_path or not os.path.exists(target_path):
        return gr.update(visible=False), "", gr.update(value="")

    # A trimmed video is a new file; an unchanged H.264 video is returned as it is
    compat_path = ensure_web_compatible_video(target_path)

    return (
        gr.update(visible=False),                                    # preview_modal
        compat_path,                                                 # current_video
        _video_name_badge(format_video_display_name(compat_path)),  # video_name_md
    )


def open_keypoints_modal(keypoints_video):
    """Opens the keypoints visualization modal window."""
    if not keypoints_video or not os.path.exists(keypoints_video):
        return gr.update(visible=False), None
    return gr.update(visible=True), keypoints_video


def close_keypoints_modal():
    """Closes the keypoints visualization modal window."""
    return gr.update(visible=False), None
