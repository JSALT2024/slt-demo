# Technical documentation

For maintainers: how the code works in detail, why it is built this way, and what breaks if you change it.
Installation is in [INSTALL.md](INSTALL.md); the overview for users is in [README.md](README.md).

**How to read it.** Every section starts with its diagram from [info_graphs/](info_graphs/). The diagram is the simplified picture; the text below it does not repeat it, but adds what the picture leaves out: data formats, constants, edge cases, reasons and pitfalls.

**Contents**

1. [Files](#1--files)
2. [From a video to text](#2--from-a-video-to-text)
3. [app.py: startup and the page](#3--apppy-startup-and-the-page)
4. [backend.py: the pipeline](#4--backendpy-the-pipeline)
5. [predict_pose.py: keypoints](#5--predict_posepy-keypoints)
6. [visualize_pose.py: keypoint video](#6--visualize_posepy-keypoint-video)
7. [Handlers](#7--handlers)
8. [style.css: page layout and styling](#8--stylecss-page-layout-and-styling)
9. [Uni_Sign: the model](#9--uni_sign-the-model)
10. [Examples](#10--examples)
11. [Code origin](#11--code-origin)

---

## 1 · Files

![01_python_modules](info_graphs/01_python_modules.png)

| File | Section | Diagram |
| --- | --- | --- |
| [app.py](app.py) | [3](#3--apppy-startup-and-the-page) | [03](info_graphs/03_app_py.png) |
| [backend.py](backend.py) | [4](#4--backendpy-the-pipeline) | [04](info_graphs/04_backend_py.png) |
| [predict_pose.py](predict_pose.py) | [5](#5--predict_posepy-keypoints) | [05](info_graphs/05_predict_pose_py.png), [06](info_graphs/06_keypoint_indices.png) |
| [visualize_pose.py](visualize_pose.py) | [6](#6--visualize_posepy-keypoint-video) | [07](info_graphs/07_visualize_pose_py.png) |
| [handle_gradio.py](handle_gradio.py), [handle_cpu_gpu.py](handle_cpu_gpu.py), [handle_logging.py](handle_logging.py), [handle_video.py](handle_video.py) | [7](#7--handlers) | [08](info_graphs/08_handle_gradio_py.png)–[11](info_graphs/11_handle_video_py.png) |
| [Uni_Sign/](Uni_Sign/) | [9](#9--uni_sign-the-model) | [12](info_graphs/12_uni_sign.png) |
| [examples.json](examples.json) | [10](#10--examples) | |
| [style.css](style.css) | [8](#8--stylecss-page-layout-and-styling) | |
| [embedded_info.md](embedded_info.md) | text of the Information card, read once at startup | |

**Python versions.** The code runs by default on Python 3.11 (locally and on the Hugging Face CPU Space) and on Python 3.10 on the ZeroGPU Space, which always builds with 3.10. It therefore uses nothing newer than 3.10; only the numpy and scipy pins differ ([INSTALL.md, section 4](INSTALL.md#4--hugging-face-spaces)).

**Import order is load-bearing.** backend.py first sets `KMP_DUPLICATE_LIB_OK=TRUE` (allows two copies of the OpenMP runtime in one process, which otherwise abort it, typically on Windows), then calls `load_dotenv()` (so `.env` can set `SLT_DEVICE` / `SLT_DTYPE`), then imports `handle_cpu_gpu` (which imports the ZeroGPU `spaces` package, which must come before torch). Only then torch and everything else. Moving these lines breaks ZeroGPU or the `.env` settings without an error.

**Temp folders.** The app writes only into the system temp folder (`tempfile.gettempdir()`), never into the repo. None of them is cleaned automatically:

| Folder | Written by | Content |
| --- | --- | --- |
| `slt_h264_videos/<hash>/` | `ensure_web_compatible_video` | uploads converted to H.264 ([7.4](#74--handle_videopy)) |
| `slt_webcam_videos/<ms>/webcam.mp4` | `process_recorded_webcam_video` | webcam recordings at 30 fps |
| `slt_keypoints/` | backend.py, visualize_pose.py | keypoint JSON + keypoint video of every translation ([5](#5--predict_posepy-keypoints)) |

## 2 · From a video to text

![02_video_to_text](info_graphs/02_video_to_text.png)

Things that hold for the whole pipeline:

- **One translation at a time.** app.py launches with `app.queue(default_concurrency_limit=1)`: the models are module globals shared by all users, so every Translate click waits in one queue ("Please wait, you are in queue..."). On a Space with several visitors this is the main source of waiting.
- **Two kinds of coordinates.** `keypoints` are in the pixels of the original video (only for drawing); `cropped_keypoints` are in a 512 × 512 sign space around the signer (the only thing the model sees). Mixing them up gives a model input that looks valid but translates nonsense.
- **The frame rate itself never reaches the model.** The model sees a sequence of frames, not seconds. The fps matters because it decides how many frames one sign spans: the training data kept each video's own rate (25–30 fps), so the demo does too ([7.4](#74--handle_videopy)). The fps value is used only for the log and the keypoint video.
- **The audio is dropped** at every conversion (`-an`); the model does not use it.

## 3 · app.py: startup and the page

![03_app_py](info_graphs/03_app_py.png)

**Startup, in this order** (all at import time, before the server starts):

1. If `Uni_Sign/unisign_model/best_checkpoint-wlasl.pth` exists it is used, otherwise `hf_hub_download("plice13/sign-language-weights", "best_checkpoint-wlasl.pth")` downloads it into the Hugging Face cache. The path is passed on through the `UNISIGN_WEIGHTS` environment variable, which `InferenceConfig` reads. Setting `UNISIGN_WEIGHTS` yourself has no effect when starting with `python app.py`, because app.py overwrites it.
2. `initialize_model()` loads everything now, not at the first click. On ZeroGPU the model must be created outside the `@spaces.GPU` call ([7.2](#72--handle_cpu_gpupy)); locally the first translation then does not wait for loading.
3. `gr.set_static_paths([logo/])` lets Gradio serve the logos as plain files (`gradio_api/file=logo/...`).
4. style.css and embedded_info.md are read as text and passed to Gradio. Editing them needs a restart.

**State.** Two `gr.State` values carry everything between events: `current_video` (path of the video that Translate will use, always H.264) and `keypoints_video_state` (path of the last keypoint video). There is no other per-user state on the server.

**`VIDEO_STATE_OUTPUTS`.** Upload, Remove, the example buttons and the webcam save buttons all update the same 7 components: `current_video, upload_file, record_yourself_btn, video_info_row, video_name_md, submit_btn, translation_card`. The handlers in handle_gradio.py return 7-tuples in exactly this order (`_no_video_state`, `_video_selected_state`, `_skip_video_state`). Adding a component to the list means changing all three helpers.

**Examples on the page** are built from `EXAMPLES` (backend.py) in rows of three. Each button passes the example's absolute `video_path`; this exact path is what `find_example` later recognizes ([10](#10--examples)).

**Translate** is two chained events: `start_translating_ui` shows the card with the queue spinner at once, `.then(process_video_stream)` runs when the queue lets it.

**Theme and launch.** `THEME` (a `gr.themes.Default` with the page background set to the dark `--bg-page`) makes the first paint dark, and `launch(ssr_mode=False)` makes Hugging Face serve the same page as locally, without which that background would not be in it ([8.2](#82--themes)).

**Logos.** One naming rule in [logo/](logo/): `<name>_light.png` for the light theme, `<name>_dark.png` for the dark one. `logo_badge(name, url, title)` emits both `<img>` tags; CSS (`.logo-light` / `.logo-dark` in style.css) shows one of them depending on Gradio's `dark` class on `<body>`. A logo that suits both themes is saved under both names. `fav_dark_white_unused.png` is a white variant that is not used.

## 4 · backend.py: the pipeline

![04_backend_py](info_graphs/04_backend_py.png)

**`initialize_model()`** returns at once if `model` and `pose_models` are already set. The checkpoint file is a dict; only its `"model"` key is used (no training arguments are stored in it). If the file does not exist, the app does **not** stop: it prints `WARNING: ... the model has random weights` and every translation will be garbage. Check the console after changing the checkpoint path.

**Precision.** `model.to(device=DEVICE, dtype=DTYPE)`: BF16 on GPU (as in training), FP32 on CPU. In `run_translation` only floating-point tensors are cast to `DTYPE`; the integer attention mask keeps its type.

**`process_input(video_path, log_callback)`**:

- `find_example(video_path)` compares normalized absolute paths (`os.path.normcase(os.path.abspath(...))`). Only the path decides, not the content: the same example video uploaded through the file box is a different path, so it goes through the full extraction.
- An example whose `keypoints_path` file is missing falls back to full extraction without a warning. A missing `keypoints_video_path` file only hides the SHOW KEYPOINTS button.
- fps fallback: `None`, `<= 0` or `NaN` → `WEBCAM_FPS` (30) with a `[1a] WARNING`.
- The keypoint JSON is saved **before** the keypoint video is rendered, so it exists even if rendering fails.
- Any exception is re-raised as `RuntimeError("Could not process the video: ...")`. It is raised, not returned as text, so an error message can never be shown as if it were a translation. An empty translation is replaced by a fixed sentence asking for another video.

**`process_pose_data_in_memory(pose_results, args)`** turns `cropped_keypoints` into the model input:

1. Every part is cut to its first two columns (x, y). Parts that were not detected stay empty lists.
2. `select_frame_indices(T, 256, phase='test')`: up to 256 frames all are used; above that, 256 evenly spaced frames (deterministic, `(arange(256) * T) // 256`). At 30 fps this starts at 8.5 s of video.
3. `_fill_missing_landmarks`: an empty part becomes zeros with confidence 0; a detected part gets confidence 1. A part with a wrong number of points (not 33 / 21 / 21 / 478) raises an error. So the third input channel is **not** a MediaPipe score, it only says "this part was found in this frame".
4. `load_part_kp_YTASL(skeletons, confs, args.normalization, args.layout)` (Uni_Sign/datasets.py; here `"none"` and `"pruned"`) picks the model's points and returns a dict of four float tensors, each `[T, V, 3]` = (x, y, found):

   | Part | V | MediaPipe points |
   | --- | --- | --- |
   | `body` | 9 | pose 0, 7, 8, 11, 12, 13, 14, 15, 16 (nose, ears, shoulders, elbows, wrists) |
   | `left`, `right` | 21 each | all hand points |
   | `face_all` | 18 | face 4, 13, 14, 61, 81, 93, 152, 159, 172, 178, 291, 311, 323, 386, 397, 402, 472, 477 |

   With `normalization="none"` the x, y stay in the 512-px sign space. The points are drawn in [06_keypoint_indices](info_graphs/06_keypoint_indices.png).
5. A batch dimension is added (`[1, T, V, 3]`) and an `attention_mask` of ones `[1, T]` (one clip, no padding).

**`run_translation(src_input)`** is the only function decorated with `@spaces.GPU(duration=60)`. It runs `model(src_input, {'gt_sentence': [""], 'gt_gloss': [""]})` (`forward` needs a target sentence; an empty one is passed) and then `model.generate(..., max_new_tokens=100, num_beams=4)` under `torch.inference_mode()`, and decodes with `skip_special_tokens=True`.

**`save_keypoints_json`** writes the `predict_pose` result without the `images` key (the raw frames, ~50 × larger than the keypoints). `default=lambda v: v.tolist()` turns the remaining numpy values into JSON. A failure is only a `[1d] WARNING`.

## 5 · predict_pose.py: keypoints

![05_predict_pose_py](info_graphs/05_predict_pose_py.png)

![06_keypoint_indices](info_graphs/06_keypoint_indices.png)

The extraction must stay identical to `pose_prediction_parallel.py::predict` in [JSALT2024/PoseEstimation](https://github.com/JSALT2024/PoseEstimation), which produced the training keypoints.

**Models** (`create_mediapipe_models('checkpoints/pose/')`): YOLOv8n-pose and three MediaPipe Tasks landmarkers (pose full, hand, face), all with detection and presence confidence 0.4, at most 1 pose, 2 hands, 1 face. They are created once and reused for every video.

**1b · YOLO: one crop for the whole video.**

- `yolo_predict` keeps people with box confidence > 0.5 and non-zero keypoints.
- Only frames with **exactly one** person count. For each of them `new_bbox` builds a square around the shoulders (YOLO points 5 and 6), `yolo_sign_space = 4` shoulder widths wide, extended to include all YOLO keypoints and clipped to the frame.
- The **median** of these boxes is the crop used for all frames (no jitter between frames). No usable frame → the whole frame.
- No person in any frame → empty keypoints for every frame, and the model input later fails with "Video does not contain any detected pose".

**1c · MediaPipe on the crop**, frame by frame (always on the CPU). An empty crop is replaced by a black 256 × 256 image.

- `keypoints_out_format` converts MediaPipe's normalized coordinates into crop pixels and returns `[x, y, z, visibility]` per point; the crop offset is then added, so `keypoints` are in video pixels.
- **Left/right hands** (`process_hands`): one hand → MediaPipe's handedness label. Two hands → assigned to the pose wrists (points 15, 16) by the Hungarian algorithm on wrist-to-hand distance. Two hands without a pose → the hand more to the left in the image is taken as the *right* hand (the signer faces the camera).
- The per-frame **sign space** is measured only in frames where a pose was found: `new_bbox` around the shoulders (pose points 11, 12), `sign_space = 4` shoulder widths, extended over the first 25 pose points, all face points and all hand points. Again the **median** over frames is used.

**1d · sign space and boxes**, for every frame:

- `crop_pad_image(frame, median_box, border=0)` pads the median box to a square (the shorter side grows symmetrically). This square, in video pixels `[x0, y0, x1, y1]`, is saved as `sign_space`.
- `cropped_keypoints = (keypoints − square origin) × 512 / square side`. Because the box is square, x and y get the same scale. Only x, y are kept, rounded to 3 decimals; z and visibility are dropped (also from `keypoints`).
- Face and hand boxes: a square around the part's points, 1.2 × its larger side, pushed inside the frame. They are only drawn, never used by the model. Each frame's `keypoints` dict carries its own three boxes, so visualize_pose.py needs nothing else.

**Result** (also the format of the saved JSON and the example JSONs):

| Key | Per frame | Used by |
| --- | --- | --- |
| `keypoints` | `{pose_landmarks: 33×[x,y], left_hand_landmarks: 21×[x,y], right_hand_landmarks: 21×[x,y], face_landmarks: 478×[x,y], bbox_face, bbox_left_hand, bbox_right_hand}` in video pixels; an undetected part is `[]` | keypoint video |
| `cropped_keypoints` | the same four parts, in the 512 × 512 sign space | **the model** |
| `sign_space` | `[x0, y0, x1, y1]` of the sign-space square in video pixels (may reach outside the frame) | — |
| `bbox_face`, `bbox_left_hand`, `bbox_right_hand` | `[x0, y0, x1, y1]` or `[]` | — (the same boxes as inside `keypoints`) |
| `cropped_size` | `[512, 512]` once, not per frame | — |
| `images` | the RGB frames | not saved |

**Saved files.** Every translated video (not an example with precomputed keypoints) leaves `keypoints_<ms>.json` and `keypoints_1080p_<ms>.mp4` with the same millisecond timestamp in `<temp>/slt_keypoints/` (`%TEMP%\slt_keypoints` on Windows, `/tmp/slt_keypoints` on Linux and Hugging Face). `visualize_pose.new_keypoints_paths()` makes both paths. The JSON is in exactly the example format, so it can become an example ([10](#10--examples)).

## 6 · visualize_pose.py: keypoint video

![07_visualize_pose_py](info_graphs/07_visualize_pose_py.png)

**Size.** Height is always `OUTPUT_HEIGHT = 1080`, width `round(w × 1080 / h)`; both are rounded down to even numbers (H.264 with yuv420p needs even sizes). So a 720 × 1280 portrait video becomes 608 × 1080, a 4K video 1920 × 1080. The frame is scaled with Lanczos; keypoints and boxes are scaled by the same factors and drawn at full resolution.

**Why always 1080.** Line widths and radii are computed from the output height (`target_height / 480`, e.g. hand points `max(3, round(2.2 × 2.25)) = 5` px at 1080), so with one output height every keypoint video looks the same, whatever the source resolution.

**Drawing.** Everything is drawn on a copy of the frame with anti-aliasing (`cv2.LINE_AA`) and blended over the original at `OVERLAY_OPACITY = 0.88`. Body lines use `POSE_CONNECTIONS`; joint circles are drawn only for pose points 11–24. Face points in `FACE_DETAIL_INDICES` (eyes, brows, nose, lips) are green, the rest blue. Colours are RGB constants at the top of the file.

**Encoding.** The frames are written as raw RGB bytes to ffmpeg's stdin (`-f rawvideo -pix_fmt rgb24 -r <fps>`) and encoded with libx264 `-preset fast -crf 18 -pix_fmt yuv420p -movflags +faststart` (faststart: the browser can start playing before the whole file is loaded). Nothing is written to disk before ffmpeg, so a long video needs no temporary frame files. ffmpeg's output is discarded; a failure is detected only by a missing or empty file, logged as `[1e] WARNING`, and the function returns `""`.

## 7 · Handlers

### 7.1 · handle_gradio.py

![08_handle_gradio_py](info_graphs/08_handle_gradio_py.png)

**Live progress.** Gradio needs a generator to update the page, but `process_input` is a normal blocking function. `process_video_stream` therefore runs it in a daemon thread; its `log_callback` (`on_log`) puts every log line into a `queue.Queue`, and the generator polls the queue every 80 ms and yields new card HTML only if it changed. The card shows the last log line as title, the progress bar and the last 5 log lines. Lines are `strip()`ped for the page, so the indentation of the console log is not shown there. All text is HTML-escaped.

**Webcam recordings.**

- The recording events use `preprocess=False`: Gradio's own preprocessing of a webcam video would call ffmpeg from the system PATH (which may not exist) to strip audio. The handlers get the raw payload (`{"video": {"path": ...}}`) and convert it themselves with the bundled ffmpeg.
- `handle_recording_change` replaces the raw WebM in the player by the converted MP4 (WebM from the browser has no stored duration, so the player would show "Infinity"). Returning the MP4 fires the change event once more; the file name `webcam.mp4` marks it as already converted, so that second call changes nothing.
- If the conversion fails, the recording is not used at all (`None` + console WARNING): a recording with a variable frame rate must never reach the model.

**Trimming.** The Gradio video editor writes a trimmed video as a new file; `save_preview_and_trim` passes it through `ensure_web_compatible_video` (H.264 kept as is, anything else converted, frame rate kept). If nothing was trimmed, the current video stays.

### 7.2 · handle_cpu_gpu.py

![09_handle_cpu_gpu_py](info_graphs/09_handle_cpu_gpu_py.png)

- Without the `spaces` package (anywhere but on a ZeroGPU Space) a stand-in class makes `@spaces.GPU` a no-op, so the same code runs everywhere.
- `SLT_DEVICE` = `auto` | `cuda` | `cpu` and `SLT_DTYPE` = `auto` | `bf16` | `float32` (environment or `.env`). Invalid values raise at import; `cuda` without a GPU raises too. `auto` = GPU if `torch.cuda.is_available()`, BF16 on GPU, FP32 on CPU.
- `POSE_DEVICE` (YOLO) is the model's device, except on ZeroGPU (`SPACES_ZERO_GPU` set), where it is `cpu`: there CUDA is usable only inside the `@spaces.GPU` call, and YOLO runs outside it. MediaPipe always runs on the CPU.
- On ZeroGPU `duration=60` is the time limit of one translation call on the GPU; it covers only the model, not the keypoint extraction.

### 7.3 · handle_logging.py

![10_handle_logging_py](info_graphs/10_handle_logging_py.png)

- `make_emitter(start_time, log_callback)` returns `emit(text, progress)`. backend.py, predict_pose.py and visualize_pose.py each make their own emitter with the same `start_time`, so all times count from the start of `process_input`.
- `progress` is a fixed number between 0 and 1 written in the code at each `emit` call; the bar does not measure real time. The shares were set by hand from typical CPU timings.
- Console format: the message padded with spaces to 72 characters, then the time label indented like the message. Spaces, not tabs: tab width differs between consoles (the Hugging Face log viewer), so tabs would line up only in some. 72 fits the regular lines; a longer one (e.g. `[1d] Keypoints saved: <long path>`) just pushes its own time label to the right.

```
  [1e] Rendering keypoint overlay video (19 frames)...                      [  6.79 s since start]
      [1e] Rendering: 19/19 frames (100%)                                           [  8.03 s since start]
  [1e] Keypoint video rendered                                              [  8.86 s since start]
```

### 7.4 · handle_video.py

![11_handle_video_py](info_graphs/11_handle_video_py.png)

**Only webcam recordings get a new frame rate (30 fps). Uploads, trimmed videos and examples keep theirs.** The model was trained on keypoints at each video's own frame rate (25–30 fps, no resampling); resampling an upload would change how many frames a sign spans compared with training.

- **ffmpeg** comes from the `imageio-ffmpeg` package (a bundled binary), with the system PATH only as a fallback, so no system ffmpeg is needed locally.
- **`transcode_to_h264(src, dst, fps=None)`**: libx264 `-preset veryfast -crf 22 -pix_fmt yuv420p -an -movflags +faststart`; `-r fps` only when fps is given (webcam). Success = `dst` exists and is not empty; on failure the last line of ffmpeg's stderr is printed.
- **`ensure_web_compatible_video(path)`**: OpenCV reads the codec (FourCC). `h264` / `avc1` with at least one frame → returned unchanged. Anything else (e.g. HEVC from phones, VP9, MPEG-4) is converted, because OpenCV and most browsers may not read it. The result is cached in `slt_h264_videos/<sha1 of path + size + mtime>/`, so the same file is converted only once and two different uploads with the same name never collide. If conversion fails, the original path is returned.
- **Webcam**: the browser records WebM with a variable frame rate. `process_recorded_webcam_video` (handle_gradio.py) converts it with `fps=WEBCAM_FPS` to `slt_webcam_videos/<ms>/webcam.mp4`.
- **Unreadable frame rate** of any video → 30 fps with a WARNING in step `[1a]` (backend.py).

## 8 · style.css: page layout and styling

[style.css](style.css) is the only stylesheet; app.py passes it to `gr.Blocks(css=...)`. It is split into 12 numbered parts listed in its header comment, so this section covers only how it works and what breaks easily.

### 8.1 · Layout

```
#main-layout                 one centred column, max 820 px
├─ header                    logo │ title │ logo
├─ .ui-card  Upload video    drop zone, or the chosen video's row
├─ Translate button
├─ .ui-card  Translation     progress / result + SHOW KEYPOINTS
├─ .ui-card  Examples        rows of 3
└─ .ui-card  Information     embedded_info.md
.modal-overlay × 3           record, preview & trim, keypoints: fixed over the page
```

Classes come from `elem_classes` / `elem_id` in app.py, from HTML strings in app.py (header) and handle_gradio.py (Translation card content), and a few from Gradio's own markup. Below 860 px the title gets its own row; below 650 px examples and the video row are stacked.

### 8.2 · Themes

- Every raw colour is defined once in a palette (part 1). The rest of the file uses tokens like `--bg-page` or `--gold`, each written as `light-dark(<light>, <dark>)`, so one token covers both themes (part 2).
- **Dark is the default.** Gradio picks the theme: `?__theme=light|dark` in the URL (Hugging Face passes it), otherwise the system setting. In dark mode it sets `dark` on `<body>`. `:root` is `color-scheme: dark`; `:root:has(body:not(.dark))` switches it to light, and all tokens follow.
- Before style.css is loaded, Gradio paints only the page background, from `THEME` in app.py. Both of its backgrounds (light and dark) are the dark `--bg-page`, so the first paint is always dark: a light-mode visitor sees dark switch to light for a moment, a dark-mode visitor never sees white. **When you change the dark `--bg-page`, change `THEME` too.** This works only without Gradio's server-side rendering, which Hugging Face Spaces turn on by default; app.py therefore launches with `ssr_mode=False`.
- `light-dark()`, `color-mix()` and `:has()` need a browser from 2024 or newer.

### 8.3 · Buttons

Gradio draws buttons from `--button-*` variables, so our classes only set those variables instead of overriding `background` or `color`. This avoids fights with Gradio's selectors. `.btn-primary` (gold) and `.btn-secondary` (outlined) are the two bases; `.btn-gold`, `.btn-danger`, `.btn-small`, `.btn-large` modify them, `.btn-icon` is the ✕ in modals.

### 8.4 · What breaks easily

- **Title width.** The title stays on one line because its size is `6.2cqi` (6.2 % of its column). The factor fits the current text; a different title needs a different factor.
- **Gradio updates.** Rules on Gradio's own classes (`.wrap`, `.eta-bar`, `.progress-level`, `.upload-container`, `.html-container`, `[class*="controls"]`) and the `!important`s depend on Gradio 5.50.0's HTML. After an update, check the header, the drop zone, the Translation card during a translation and the video controls.
- **Progress log height.** `.live-console-log` is 125 px high, which fits the 5 lines handle_gradio.py sends. Sending more lines needs more height.

## 9 · Uni_Sign: the model

![12_uni_sign](info_graphs/12_uni_sign.png)

The model is not part of this demo's own code: [Uni_Sign/](Uni_Sign/) is a copy of [zeleznyt/Uni-Sign](https://github.com/zeleznyt/Uni-Sign) at commit `49af48c`, and how the model works is documented there. [Uni_Sign/UPSTREAM.md](Uni_Sign/UPSTREAM.md) lists the few changes the demo made (imports and mT5 loading). This section covers only how the demo uses it.

**Fixed settings** (`InferenceConfig` in backend.py). The checkpoint stores no training arguments, so these must match how it was trained:

| Setting | Value | Meaning |
| --- | --- | --- |
| `dataset` | `"YTASL"` | keypoint format (MediaPipe landmarks), not the training dataset; also makes the prompt language English |
| `layout` | `"pruned"` | 9 body + 2 × 21 hand + 18 face points ([4](#4--backendpy-the-pipeline)) |
| `normalization` | `"none"` | x, y stay in the 512-px sign space |
| `max_length` | 256 | at most 256 frames |
| `hidden_dim` | 256 | |
| `rgb_support` | False | pose only, no image input |
| `n_registers` | 0 | |

**Checkpoint.** `Uni_Sign/unisign_model/best_checkpoint-wlasl.pth` (Uni-Sign fine-tuned on WLASL, keypoints in the YTASL format), loaded with `load_state_dict(strict=True)`: a missing or extra weight stops loading. mT5 is built from `Uni_Sign/unisign_model/config.json` only, without downloading pretrained mT5, because all its weights come from the checkpoint. The tokenizer needs `sentencepiece` and `protobuf`.

## 10 · Examples

[examples.json](examples.json), one entry per example, in display order:

```json
"book": {
  "title": "Book",
  "video_path": "examples/displayed/book.mp4",
  "keypoints_path": "examples/displayed/book_keypoints.json",
  "keypoints_video_path": "examples/displayed/book_keypoints.mp4"
}
```

- The key (`"book"`) is only an id; `title` is shown above the video (default: the key).
- Paths are relative to the repo root (the folder of examples.json) and are made absolute at load.
- examples.json is read once when backend.py is imported (`EXAMPLES`): changes need a restart.
- An example **with** both keypoint files skips steps 1a–1e: the progress jumps from 2 % to 90 %, and nothing is written to `slt_keypoints/`. **Without** them it is processed like an upload.
- Example videos are never converted. They must already be H.264, or the browser may not play them.
- The precomputed JSONs must come from the current extraction code. If predict_pose.py changes, regenerate them.

**Adding an example:**

1. Put the H.264 video into `examples/displayed/`.
2. Start the app, upload that video and translate it.
3. Copy `keypoints_<ms>.json` and `keypoints_1080p_<ms>.mp4` (the newest pair in `<temp>/slt_keypoints/`; the JSON path is also in the log, step `[1d]`) next to the video, e.g. as `<name>_keypoints.json` and `<name>_keypoints.mp4`.
4. Add the entry to examples.json and restart.

## 11 · Code origin

The demo builds on two projects:

- **[zeleznyt/Uni-Sign](https://github.com/zeleznyt/Uni-Sign)**: the translation model and its data loading.
- **[JSALT2024/slt-demo](https://github.com/JSALT2024/slt-demo)**, branch `main` (commit `e6210e4`): the earlier T5-based demo, whose keypoint extraction follows [JSALT2024/PoseEstimation](https://github.com/JSALT2024/PoseEstimation) (`pose_prediction_parallel.py`, the script that extracted the training keypoints).

How the origin is marked:

- `Uni_Sign/` is a vendored copy of Uni-Sign. [Uni_Sign/UPSTREAM.md](Uni_Sign/UPSTREAM.md) gives the commit and lists every change; each change is also marked in the code with `# slt-demo change:`.
- Every function taken from one of the projects has a `# Origin:` comment right above it, with the source and its state: `unchanged`, `modified: <what>` or `adapted: <how>`.
- Functions without a label, and files whose docstring says `Origin: slt-demo only`, were written for this demo.

| Step | In this demo | Origin | State |
| --- | --- | --- | --- |
| Uni-Sign model (ST-GCN, mT5, prompt, `generate`) | `Uni_Sign/models.py` | Uni-Sign `models.py` | modified: imports and mT5 loading only; `forward` and `generate` identical |
| Keypoint selection and missing-part filling | `Uni_Sign/datasets.py` (`load_part_kp_YTASL`, `_fill_missing_landmarks`, `select_frame_indices`) | Uni-Sign `datasets.py` | unchanged |
| Keypoints to model input | `backend.py::process_pose_data_in_memory` | Uni-Sign `S2T_Dataset_YTASL.__getitem__` + `collate_fn` | adapted: one in-memory clip, same helper functions |
| Model settings | `backend.py::InferenceConfig` | Uni-Sign training arguments | adapted: fixed values (layout `pruned`, normalization `none`, max. 256 frames) |
| Translation | `backend.py::run_translation` | Uni-Sign `fine_tuning.py::evaluate` | adapted: one clip, same `generate()` settings (4 beams, 100 new tokens) |
| Checkpoint loading | `backend.py::initialize_model` | Uni-Sign | `load_state_dict(strict=True)` as in the original evaluation |
| YOLO + MediaPipe helpers | `predict_pose.py` (`new_bbox`, `crop_pad_image`, `process_hands`, ...) | slt-demo `main` `predict_pose.py` | mostly unchanged; see each `# Origin:` label |
| Keypoint extraction | `predict_pose.py::predict_pose` | slt-demo `main` / PoseEstimation `pose_prediction_parallel.py::predict` | modified: logging, 512×512 rescale; sign-space logic as in PoseEstimation; unused RGB crops commented out |
| Frame-rate conversion, UI, theme, progress log, keypoint video | `handle_video.py`, `handle_gradio.py`, `app.py`, `handle_logging.py`, `visualize_pose.py` | — | slt-demo only |
| CPU/GPU selection, Hugging Face ZeroGPU | `handle_cpu_gpu.py` | — | slt-demo only |
