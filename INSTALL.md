# Installation

How to run the demo on your own PC and on Hugging Face Spaces. For how the code works, see [TECHNICAL.md](TECHNICAL.md).

The same code runs in three places. All package versions are pinned to the tested setup.

| Where | Python | Packages |
| --- | --- | --- |
| Local (conda `slt-demo`) | 3.11 | [environment.yml](environment.yml) → [requirements.txt](requirements.txt) |
| [Hugging Face CPU Space](https://huggingface.co/spaces/plice13/SLT) | 3.11 | requirements.txt as it is |
| [Hugging Face ZeroGPU Space](https://huggingface.co/spaces/plice13/SLT-gpu) | 3.10 (ZeroGPU ignores `python_version`) | requirements.txt without torch/torchvision, older numpy and scipy ([section 4](#4--hugging-face-spaces)) |

## 1 · Local (conda, Windows or Linux)

```
conda env create -f environment.yml
conda activate slt-demo
python app.py
```

Then open the address Gradio prints (by default http://127.0.0.1:7860).

- **One environment for every PC.** [environment.yml](environment.yml) installs the CUDA build of torch, which also runs without a graphics card. The app uses an NVIDIA GPU if one is available, otherwise the CPU ([TECHNICAL.md, section 7.2](TECHNICAL.md#72--handle_cpu_gpupy)).
- [requirements.txt](requirements.txt) lists only the packages the app imports directly; everything else is installed as their dependency.
- **Clean environment.** environment.yml sets `PYTHONNOUSERSITE=1`, so packages installed with `pip install --user` (in `%APPDATA%\Python\Python311` on Windows) cannot leak into the environment.

### PC without an NVIDIA GPU (optional, smaller download)

The default environment works on every PC, but the CUDA build of torch is a large download (about 2.5 GB). On a PC that will never use an NVIDIA GPU, you can install the much smaller CPU-only build instead. **Before** `conda env create`, open [environment.yml](environment.yml) and change `cu126` to `cpu` in three lines:

Default (CUDA build, every PC):

```yaml
  - pip:
      - --extra-index-url https://download.pytorch.org/whl/cu126
      - torch==2.12.1+cu126
      - torchvision==0.27.1+cu126
      - -r requirements.txt
```

CPU-only build:

```yaml
  - pip:
      - --extra-index-url https://download.pytorch.org/whl/cpu
      - torch==2.12.1+cpu
      - torchvision==0.27.1+cpu
      - -r requirements.txt
```

Nothing else changes. If the environment already exists, rebuild it (next section). Do not commit this change: the file in git stays on `cu126`, so it works everywhere.

### Update or rebuild the environment

```
conda env update -f environment.yml --prune
```

or remove it and create it again:

```
conda env remove -n slt-demo
conda env create -f environment.yml
```

## 2 · Model files

The app needs these files. Only the Uni-Sign checkpoint is not in git (too large, see [.gitignore](.gitignore)):

| File | Used for | Where it comes from |
| --- | --- | --- |
| `Uni_Sign/unisign_model/best_checkpoint-wlasl.pth` | the translation model (about 1 GB) | downloaded automatically at startup from the Hugging Face model repo `plice13/sign-language-weights` if the file is missing ([app.py](app.py)) |
| `Uni_Sign/unisign_model/config.json`, `spiece.model`, ... | mT5-base config and tokenizer | in git |
| `checkpoints/pose/yolov8n-pose.pt` | YOLO person detection | in git |
| `checkpoints/pose/pose_landmarker_full.task`, `hand_landmarker.task`, `face_landmarker.task` | MediaPipe keypoints | in git |

To use another Uni-Sign checkpoint, put it at `Uni_Sign/unisign_model/best_checkpoint-wlasl.pth` (app.py always sets `UNISIGN_WEIGHTS` itself, so setting that variable has no effect).

## 3 · Optional settings (`.env`)

A `.env` file in the repo root (not in git) or environment variables:

| Variable | Values | Default |
| --- | --- | --- |
| `SLT_DEVICE` | `auto` \| `cuda` \| `cpu` | `auto`: GPU if available |
| `SLT_DTYPE` | `auto` \| `bf16` \| `float32` | `auto`: BF16 on GPU (as in training), FP32 on CPU |

## 4 · Hugging Face Spaces

The Space's own README starts with a YAML header; it needs `sdk_version: 5.50.0` (the same Gradio version as in requirements.txt) and `python_version: '3.11'`. Only the CPU Space really runs Python 3.11: **ZeroGPU always builds with Python 3.10**, so its requirements.txt differs (see the table). Below the header it can hold the text of this repo's README.md.

| Space | requirements.txt |
| --- | --- |
| CPU | [requirements.txt](requirements.txt) as it is; [packages.txt](packages.txt) adds the system packages (ffmpeg, OpenGL libraries) |
| ZeroGPU | the same file, but **without** the `torch` and `torchvision` lines (ZeroGPU installs its own CUDA build of torch) and with `numpy==2.2.6` and `scipy==1.15.3`: ZeroGPU builds with Python 3.10 whatever `python_version` says, and the newer versions need 3.11 |

The Space needs the code files, `Uni_Sign/` (without `*.pth` and `__pycache__/`), `checkpoints/pose/`, `examples/`, `examples.json`, `logo/`, `style.css`, `embedded_info.md`, `requirements.txt` and `packages.txt`. The Uni-Sign checkpoint is downloaded at startup (section 2). The documentation (`*.md`, `info_graphs/`, `LICENSE`, `environment.yml`) is optional.
