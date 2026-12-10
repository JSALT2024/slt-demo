# Origin: slt-demo only. See TECHNICAL.md, 'Code origin'.
import gradio as gr
import os

from handle_gradio import (
    start_translating_ui,
    process_video_stream,
    handle_file_upload,
    handle_remove_video,
    handle_select_example,
    open_record_modal,
    close_record_modal,
    handle_recording_change,
    save_record_direct,
    save_record_and_open_trim,
    open_preview_modal,
    close_preview_modal,
    save_preview_and_trim,
    open_keypoints_modal,
    close_keypoints_modal,
)
from backend import EXAMPLES, initialize_model

# Check and download the 1GB pre-trained model weights if not cached
local_model_path = os.path.join("Uni_Sign", "unisign_model", "best_checkpoint-wlasl.pth")
if os.path.exists(local_model_path):
    model_path = local_model_path
else:
    from huggingface_hub import hf_hub_download
    model_path = hf_hub_download(
        repo_id="plice13/sign-language-weights", 
        filename="best_checkpoint-wlasl.pth"                  
    )
os.environ["UNISIGN_WEIGHTS"] = model_path

# Load the models at startup: on a ZeroGPU Space the model must be created (and moved to the GPU)
# outside the @spaces.GPU call, and locally the first translation no longer waits for loading.
initialize_model()
# ====================

APP_DIR = os.path.dirname(os.path.abspath(__file__))

def read_app_file(name):
    with open(os.path.join(APP_DIR, name), "r", encoding="utf-8") as f:
        return f.read()

# Let Gradio serve the header logos as plain files (gradio_api/file=logo/...)
gr.set_static_paths([os.path.join(APP_DIR, "logo")])

examples_list = EXAMPLES

custom_css = read_app_file("style.css")
# Text of the Information card, editable without touching the code
INFO_MARKDOWN = read_app_file("embedded_info.md")

def logo_badge(name, url, title):
    """
    Header logo linking to url. Every logo has two files (see TECHNICAL.md, 'app.py'):
    logo/<name>_light.png for the light theme and logo/<name>_dark.png for the dark theme.
    """
    return f"""
        <div class="header-badge">
            <a href="{url}" target="_blank" rel="noopener noreferrer" title="{title}">
                <img src="gradio_api/file=logo/{name}_light.png" alt="{title}" class="header-badge-img logo-light" />
                <img src="gradio_api/file=logo/{name}_dark.png" alt="{title}" class="header-badge-img logo-dark" />
            </a>
        </div>"""


HEADER_HTML = f"""
    <div class="app-header-container">
        {logo_badge("zcu", "https://www.zcu.cz", "University of West Bohemia")}
        <div class="header-titles">
            <h1 class="app-title">Sign Language to Text Translation</h1>
            <h2 class="app-subtitle">Upload an ASL video and get a text translation.</h2>
        </div>
        {logo_badge("fav", "https://fav.zcu.cz", "Faculty of Applied Sciences, University of West Bohemia")}
    </div>
    """

# Gradio paints the page background from these theme values before its JavaScript and style.css load.
# Both backgrounds are the dark --bg-page (--warm-875 in style.css): the first paint is always dark, so a
# light-mode visitor sees dark switch to light, never a white flash in dark mode. Only the background is
# changed: Gradio derives other light-mode colours from body_text_color, so that one stays as it is.
THEME = gr.themes.Default(primary_hue="amber", neutral_hue="neutral").set(
    body_background_fill="#221f1f",
    body_background_fill_dark="#221f1f",
)

with gr.Blocks(title="Sign Language Translation", css=custom_css, theme=THEME) as app:

    current_video = gr.State("")
    keypoints_video_state = gr.State("")

    with gr.Column(elem_id="main-layout"):
        
        # Header Titles & University Logos
        gr.HTML(HEADER_HTML, elem_classes=["app-header-html"])

        # Card 1: Upload Video Box (Compact Dropzone & Info Row)
        with gr.Column(elem_classes=["ui-card"]):
            with gr.Row():
                with gr.Column(scale=1, min_width=0):
                    gr.Markdown("<h3 class='card-title'>Upload video</h3>")
                with gr.Column(scale=0, min_width=160, elem_classes=["record-btn-col"]):
                    record_yourself_btn = gr.Button(
                        "📹 RECORD YOURSELF",
                        variant="secondary",
                        elem_classes=["btn-secondary", "btn-small"],
                        visible=True,
                    )
            
            # Compact file dropzone
            upload_file = gr.File(
                label="Upload Video",
                file_types=["video"],
                file_count="single",
                show_label=False,
                elem_classes=["compact-dropzone"]
            )
            
            # Active video status row: Video name on left, action buttons aligned to the right
            with gr.Row(visible=False, elem_classes=["video-info-row"]) as video_info_row:
                video_name_md = gr.Markdown("<div class='video-name-badge'><span>video.mp4</span></div>", elem_classes=["video-name-col"])
                preview_btn = gr.Button("🎬 Preview & Trim Video", variant="secondary", elem_classes=["btn-secondary"])
                change_video_btn = gr.Button("✕ Remove", variant="secondary", elem_classes=["btn-secondary", "btn-danger"])

        # Standalone Translate Action Button (hidden until a video is uploaded or selected)
        submit_btn = gr.Button("Translate", variant="primary", elem_classes=["btn-primary"], visible=False)
        
        # Card 2: Translation Result Box (hidden until Translate is clicked)
        with gr.Column(elem_classes=["ui-card", "translation-card"], elem_id="translation-card", visible=False) as translation_card:
            gr.Markdown("<h3 class='card-title'>Translation</h3>")
            translation_display = gr.HTML(value="", elem_id="translation-display", elem_classes=["translation-display-html"])
            show_keypoints_btn = gr.Button(
                "🎯 SHOW KEYPOINTS",
                variant="secondary",
                elem_classes=["btn-secondary", "btn-gold", "btn-large"],
                visible=False,
            )
        
        # Card 3: Examples Box (loaded from examples.json)
        example_buttons = []
        with gr.Column(elem_classes=["ui-card"]):
            gr.Markdown("<h3 class='card-title'>Examples</h3>")
            for i in range(0, len(examples_list), 3):
                row_items = examples_list[i:i+3]
                with gr.Row(elem_classes=["examples-row"] if i == 0 else ["examples-row", "examples-row-second"]):
                    for idx, ex in enumerate(row_items):
                        item_num = i + idx + 1
                        v_path = ex.get("video_path", "")
                        title = ex.get("title", f"Example {item_num}")
                        with gr.Column(scale=1):
                            gr.HTML(f"<div class='example-title'>{title}</div>")
                            gr.Video(value=v_path, interactive=False, show_label=False, autoplay=False, height=160, mirror_webcam=False)
                            btn = gr.Button(f"Use Example {item_num}", variant="secondary", elem_classes=["btn-secondary"])
                            example_buttons.append((btn, v_path))

        # Card 4: Information Box
        with gr.Column(elem_classes=["ui-card"]):
            gr.Markdown("<h3 class='card-title'>Information</h3>")
            gr.Markdown(INFO_MARKDOWN, elem_classes=["info-markdown"])

    # Fullscreen Floating Modal Window for Webcam Recording
    with gr.Column(elem_classes=["modal-overlay"], scale=0, visible=False) as record_modal:
        with gr.Column(elem_classes=["modal-dialog-card"], scale=0):
            with gr.Row(elem_classes=["modal-header-row"]):
                with gr.Column(scale=1, min_width=0):
                    gr.Markdown("<h3 class='modal-title'>📹 Webcam Video Recording</h3>")
                with gr.Column(scale=0, min_width=36, elem_classes=["modal-close-col"]):
                    record_close_top = gr.Button("✕", size="sm", min_width=36, elem_classes=["btn-icon"])
            
            record_video = gr.Video(
                interactive=True,
                show_label=False,
                sources=["webcam"],
                mirror_webcam=False,
                elem_classes=["modal-video-player"],
            )

            # Shown by handle_recording_change once something was recorded
            with gr.Row(elem_classes=["modal-footer-row"], visible=False) as record_footer:
                record_direct_btn = gr.Button("✓ Use Directly", variant="secondary", elem_classes=["btn-secondary", "btn-gold"])
                record_trim_btn = gr.Button("✂️ Trim", variant="primary", elem_classes=["btn-primary"])

    # Fullscreen Floating Modal Window for Video Preview & Trimming
    with gr.Column(elem_classes=["modal-overlay"], scale=0, visible=False) as preview_modal:
        with gr.Column(elem_classes=["modal-dialog-card"], scale=0):
            with gr.Row(elem_classes=["modal-header-row"]):
                with gr.Column(scale=1, min_width=0):
                    gr.Markdown("<h3 class='modal-title'>🎬 Video Preview & Trimming</h3>")
                with gr.Column(scale=0, min_width=36, elem_classes=["modal-close-col"]):
                    preview_close_top = gr.Button("✕", size="sm", min_width=36, elem_classes=["btn-icon"])
            
            preview_video = gr.Video(
                interactive=True,
                show_label=False,
                mirror_webcam=False,
                elem_classes=["modal-video-player"],
            )
            
            with gr.Row(elem_classes=["modal-footer-row"]):
                preview_close_bottom = gr.Button("✕ Cancel", variant="secondary", elem_classes=["btn-secondary"])
                preview_save_btn = gr.Button("✓ Save & Use Video", variant="primary", elem_classes=["btn-primary"])

    # Fullscreen Floating Modal Window for Keypoints Visualization
    with gr.Column(elem_classes=["modal-overlay", "keypoints-modal-overlay"], scale=0, visible=False) as keypoints_modal:
        with gr.Column(elem_classes=["modal-dialog-card"], scale=0):
            with gr.Row(elem_classes=["modal-header-row"]):
                with gr.Column(scale=1, min_width=0):
                    gr.Markdown("<h3 class='modal-title'>🎯 Extracted Pose & Keypoints</h3>")
                with gr.Column(scale=0, min_width=36, elem_classes=["modal-close-col"]):
                    keypoints_close_top = gr.Button("✕", size="sm", min_width=36, elem_classes=["btn-icon"])
            
            keypoints_modal_video = gr.Video(
                interactive=False,
                show_label=False,
                autoplay=True,
                loop=True,
                elem_classes=["modal-video-player", "keypoints-video-player"],
            )
            
            with gr.Column(elem_classes=["modal-footer-col"]):
                keypoints_close_bottom = gr.Button("Close", variant="primary", elem_classes=["btn-primary"])

    # Components updated together whenever the active video changes (order matches handle_gradio's state helpers)
    VIDEO_STATE_OUTPUTS = [current_video, upload_file, record_yourself_btn, video_info_row, video_name_md, submit_btn, translation_card]

    # Upload file event
    upload_file.upload(
        fn=handle_file_upload,
        inputs=upload_file,
        outputs=VIDEO_STATE_OUTPUTS,
    )

    # Remove / Change video event
    change_video_btn.click(
        fn=handle_remove_video,
        outputs=VIDEO_STATE_OUTPUTS,
    )

    # Smooth scroll to top JavaScript helper for example selections
    scroll_top_js = "() => { window.scrollTo({ top: 0, behavior: 'smooth' }); }"

    # Examples click events with smooth auto-scroll to top
    for btn_obj, v_path_val in example_buttons:
        btn_obj.click(
            fn=lambda p=v_path_val: handle_select_example(p),
            outputs=VIDEO_STATE_OUTPUTS,
            js=scroll_top_js,
        )

    # --- Modal 1: Webcam Recording Events ---
    record_yourself_btn.click(
        fn=open_record_modal,
        outputs=[record_modal, record_video],
        js=scroll_top_js,
    )

    record_close_top.click(
        fn=close_record_modal,
        outputs=[record_modal, record_video],
    )

    # The recording events skip Gradio's preprocessing: for a webcam-only video it strips the (already absent)
    # audio with ffmpeg from PATH. The handlers get the raw upload and transcode it themselves.
    record_video.change(
        fn=handle_recording_change,
        inputs=record_video,
        outputs=[record_video, record_footer],
        preprocess=False,
    )

    record_direct_btn.click(
        fn=save_record_direct,
        inputs=record_video,
        outputs=[record_modal, record_video, *VIDEO_STATE_OUTPUTS],
        preprocess=False,
    )

    record_trim_btn.click(
        fn=save_record_and_open_trim,
        inputs=record_video,
        outputs=[record_modal, record_video, *VIDEO_STATE_OUTPUTS, preview_modal, preview_video],
        preprocess=False,
    )

    # --- Modal 2: Preview & Trimming Events ---
    preview_btn.click(
        fn=open_preview_modal,
        inputs=current_video,
        outputs=[preview_modal, preview_video],
        js=scroll_top_js,
    )

    for btn in [preview_close_top, preview_close_bottom]:
        btn.click(
            fn=close_preview_modal,
            outputs=preview_modal,
        )

    preview_save_btn.click(
        fn=save_preview_and_trim,
        inputs=[preview_video, current_video],
        outputs=[preview_modal, current_video, video_name_md],
    )

    # Translate event
    submit_btn.click(
        fn=start_translating_ui,
        outputs=[translation_card, translation_display, show_keypoints_btn, keypoints_video_state],
    ).then(
        fn=process_video_stream,
        inputs=current_video,
        outputs=[translation_display, show_keypoints_btn, keypoints_video_state],
    )

    # Open Keypoints Modal
    show_keypoints_btn.click(
        fn=open_keypoints_modal,
        inputs=keypoints_video_state,
        outputs=[keypoints_modal, keypoints_modal_video],
        js=scroll_top_js,
    )

    # Close Keypoints Modal
    for btn in [keypoints_close_top, keypoints_close_bottom]:
        btn.click(
            fn=close_keypoints_modal,
            outputs=[keypoints_modal, keypoints_modal_video],
        )



if __name__ == "__main__":
    # ssr_mode=False: Hugging Face Spaces turn on Gradio's server-side rendering, which serves a different page
    # without the THEME background, so the first paint there would be white. Off, Spaces serve the same page as locally.
    app.queue(default_concurrency_limit=1).launch(ssr_mode=False)
