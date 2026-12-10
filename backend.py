# Origin: functions labelled '# Origin:' are adapted from zeleznyt/Uni-Sign; all others are slt-demo only.
# See TECHNICAL.md, 'Code origin'.
import os

# Must be set before torch/OpenMP libraries load
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# .env is read first, because it may set SLT_DEVICE / SLT_DTYPE for handle_cpu_gpu
from dotenv import load_dotenv
load_dotenv()

# Must be imported before torch (Hugging Face ZeroGPU `spaces` package, see handle_cpu_gpu.py)
from handle_cpu_gpu import spaces, DEVICE, DTYPE, POSE_DEVICE

import sys
import json
import time
import torch
import numpy as np

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

# Import the translation model and helper functions from Uni_Sign
from Uni_Sign.models import Uni_Sign
from Uni_Sign.datasets import load_part_kp_YTASL, YTASL_GROUP_SIZES, _fill_missing_landmarks, select_frame_indices
from predict_pose import create_mediapipe_models, predict_pose, load_video_cv
from visualize_pose import render_keypoints_video, new_keypoints_paths
from handle_logging import make_emitter
from handle_video import WEBCAM_FPS


# Global variables to cache models and config so they are not reloaded on every video translation
model = None
pose_models = None
args = None

# Origin: zeleznyt/Uni-Sign@49af48c model arguments of fine_tuning.py / utils.py (adapted: fixed values for the YTASL-format checkpoints, only the ones inference reads)
class InferenceConfig:
    """Configuration class for Uni_Sign model inference."""
    def __init__(self):
        # Path to the pre-trained weights checkpoint
        self.finetune = os.environ.get("UNISIGN_WEIGHTS", r"./Uni_Sign/unisign_model/best_checkpoint-wlasl.pth")
        self.dataset = "YTASL"
        self.max_length = 256
        self.normalization = "none"
        self.layout = "pruned"
        self.n_registers = 0
        self.hidden_dim = 256
        self.rgb_support = False
        self.no_adaptive_gcn = False
        self.register_position = "before_all"
        self.label_smoothing = 0.2

def initialize_model():
    """Initializes the Uni_Sign translator and the Mediapipe/YOLO pose estimation models."""
    global model, pose_models, args

    if model is not None and pose_models is not None:
        return

    args = InferenceConfig()
    model = Uni_Sign(args=args)

    if args.finetune and os.path.exists(args.finetune):
        print(f"Loading Uni-Sign checkpoint: {args.finetune}")
        state_dict = torch.load(args.finetune, map_location='cpu')['model']
        # strict=True as in the original evaluation script: every weight must match, or loading fails
        model.load_state_dict(state_dict, strict=True)
    else:
        print(f"WARNING: Uni-Sign checkpoint not found at '{args.finetune}', the model has random weights")

    model.to(device=DEVICE, dtype=DTYPE).eval()
    print(f"Uni-Sign ready on {DEVICE} ({DTYPE})")

    pose_models = create_mediapipe_models('checkpoints/pose/')
    print(f"MediaPipe and YOLO ready (YOLO on {POSE_DEVICE})")


EXAMPLES_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples.json")

def load_examples():
    """
    Loads examples from examples.json ({name: {title, video_path, ...}}) as a list in file order,
    resolving their paths relative to the repo root.
    """
    if not os.path.exists(EXAMPLES_JSON):
        return []
    base_dir = os.path.dirname(EXAMPLES_JSON)
    with open(EXAMPLES_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    examples = []
    for name, ex in data.items():
        ex = {"id": name, "title": ex.get("title", name), **ex}
        examples.append(ex)
        for key in ("video_path", "keypoints_path", "keypoints_video_path"):
            if ex.get(key):
                ex[key] = os.path.normpath(os.path.join(base_dir, ex[key]))
    return examples


# Read once at startup: changes to examples.json take effect after a restart
EXAMPLES = load_examples()


def find_example(video_path):
    """The examples.json entry whose video is video_path, or None."""
    path = os.path.normcase(os.path.abspath(video_path))
    return next((ex for ex in EXAMPLES if os.path.normcase(ex.get("video_path", "")) == path), None)

# Origin: zeleznyt/Uni-Sign@49af48c datasets.py::S2T_Dataset_YTASL.__getitem__ + collate_fn (adapted: one in-memory clip, same helper functions, only the inputs forward reads)
def process_pose_data_in_memory(pose_results, args):
    """
    Processes pose keypoints in-memory from dictionary results.
    Converts keypoint data to Tensors formatted for Uni_Sign input.
    """
    raw_pose = pose_results.get('cropped_keypoints', [])
    if not raw_pose:
        raise ValueError("Video does not contain any detected pose (cropped_keypoints).")

    # Format raw coordinates into standard [X, Y] coordinates for each body part
    pose = []
    for frame_data in raw_pose:
        formatted_frame = {}
        for part, expected_size in YTASL_GROUP_SIZES.items():
            kps = frame_data.get(part, [])
            
            # Use empty list if data is missing; _fill_missing_landmarks will fill it
            if kps is None or len(kps) == 0:
                 formatted_frame[part] = [] 
            else:
                 # Standardize to only X and Y coordinates (ignoring confidence/Z columns)
                 formatted_frame[part] = np.array(kps)[:, :2].tolist()
        pose.append(formatted_frame)

    # Subsample frames to match target length (max_length)
    duration = len(pose)
    tmp = select_frame_indices(duration, args.max_length, phase='test')
    skeletons = [pose[i] for i in tmp]

    # Fill in missing landmarks to maintain consistent shape dimensions
    confs = []
    for i, skeleton in enumerate(skeletons):
        conf = {}
        for group_name, expected_size in YTASL_GROUP_SIZES.items():
            _fill_missing_landmarks(
                skeleton=skeleton,
                conf=conf,
                group_name=group_name,
                expected_size=expected_size,
                clip_name="gradio_video",
                frame_idx=i,
                error_group_label=f"group '{group_name}'",
                include_size_details=False,
                strict_key_access=True,
            )
        confs.append(conf)

    # Normalize keypoints and structure them for YTASL dataset
    kps_with_scores = load_part_kp_YTASL(skeletons, confs, args.normalization, args.layout)

    # Batch features by unsqueezing to add batch dimension (batch_size = 1)
    src_input = {}
    for key, val in kps_with_scores.items():
        src_input[key] = val.unsqueeze(0)

    # Attention mask over all frames (a single clip has no padding)
    seq_len = src_input['body'].shape[1]
    mask_gen = torch.ones([seq_len]) + 7
    src_input['attention_mask'] = (mask_gen != 0).long().unsqueeze(0)

    return src_input


# Origin: zeleznyt/Uni-Sign@49af48c fine_tuning.py::evaluate (adapted: one clip, same generate() settings: 4 beams, 100 new tokens)
@spaces.GPU(duration=60)  # on ZeroGPU, only this call holds a GPU (time limit in seconds)
def run_translation(src_input):
    """Runs Uni_Sign on prepared pose tensors and returns the decoded translation."""
    for key, value in src_input.items():
        if isinstance(value, torch.Tensor):
            src_input[key] = value.to(device=DEVICE, dtype=DTYPE if value.is_floating_point() else value.dtype)
    tgt_input = {'gt_sentence': [""], 'gt_gloss': [""]}
    tokenizer = model.mt5_tokenizer

    with torch.inference_mode():
        stack_out = model(src_input, tgt_input)
        output = model.generate(stack_out, max_new_tokens=100, num_beams=4)

    return tokenizer.batch_decode(output, skip_special_tokens=True)[0].strip()


def save_keypoints_json(pose_results, json_path, emit):
    """
    Saves the extracted keypoints in the same format as the example JSONs (keypoints_path in examples.json).
    The video frames (pose_results["images"]) are left out, as in the example JSONs: they are the video itself, ~50x larger.
    A failure only logs a warning: the translation does not depend on the saved file.
    """
    keypoints_only = {key: value for key, value in pose_results.items() if key != "images"}
    try:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(keypoints_only, f, default=lambda value: value.tolist())  # numpy arrays and numbers -> plain JSON
        emit(f"  [1d] Keypoints saved: {json_path}", 0.75)
    except Exception as e:
        emit(f"  [1d] WARNING: keypoints could not be saved: {e}", 0.75)


def process_input(input_video_path, log_callback=None):
    """
    Main entry point for Gradio. Runs pose extraction, pre-processing, 
    and model translation inference via Uni_Sign.
    """
    try:
        start_time = time.time()
        emit = make_emitter(start_time, log_callback)

        emit("0. Initializing models...", 0.02)
        initialize_model()

        # Precomputed keypoints come only from examples.json
        example = find_example(input_video_path)
        keypoints_json = (example or {}).get("keypoints_path", "")

        if keypoints_json and os.path.exists(keypoints_json):
            with open(keypoints_json, "r", encoding="utf-8") as f:
                pose_results = json.load(f)
            keypoints_video_path = example.get("keypoints_video_path", "")
            if not os.path.exists(keypoints_video_path):
                keypoints_video_path = ""
            emit(f"1. Loaded precomputed keypoints: {os.path.basename(keypoints_json)}", 0.90)
        else:
            emit("1. Extracting keypoints from video...", 0.05)
            video_frames, fps = load_video_cv(input_video_path)
            # The only frame-rate fallback, for videos without a readable frame rate (30 fps, as webcam recordings)
            if fps is None or fps <= 0 or np.isnan(fps):
                emit(f"  [1a] WARNING: the video's frame rate could not be read, assuming {WEBCAM_FPS} fps", 0.06)
                fps = WEBCAM_FPS
            num_frames = len(video_frames)
            emit(f"  [1a] Video loaded: {num_frames} frames at {fps:.2f} fps ({num_frames / fps:.1f} s)", 0.06)

            pose_results = predict_pose(video_frames, pose_models, start_time=start_time, log_callback=log_callback, yolo_device=POSE_DEVICE)

            # The keypoints are saved next to the keypoint video (temp folder, same timestamp)
            keypoints_json_path, keypoints_video_path = new_keypoints_paths()
            save_keypoints_json(pose_results, keypoints_json_path, emit)

            # Logs its own result; returns "" if rendering failed
            keypoints_video_path = render_keypoints_video(video_frames, pose_results["keypoints"], fps=fps, out_path=keypoints_video_path, start_time=start_time, log_callback=log_callback)

        emit("2. Converting keypoints to tensors...", 0.92)
        src_input = process_pose_data_in_memory(pose_results, args)

        emit("3. Generating translation with Uni-Sign...", 0.95)
        result = run_translation(src_input)
        emit(f"4. Translation: {result!r}", 1.0)
        if not result:
            result = "The model was unable to generate a translation. Please try a different video."
        return result, keypoints_video_path

    except Exception as e:
        # Raised rather than returned as text, so a translation can never be mistaken for an error
        raise RuntimeError(f"Could not process the video: {e}") from e
