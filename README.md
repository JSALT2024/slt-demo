# Sign Language Translation (SLT) Demo

Gradio demo that translates American Sign Language videos into English text with a Uni-Sign model running on MediaPipe keypoints.

![Overview: video → keypoints → Uni-Sign model → text](info_graphs/00_overview.png)

**Try it online:** [Hugging Face Space (CPU)](https://huggingface.co/spaces/plice13/SLT) · [Hugging Face Space (GPU)](https://huggingface.co/spaces/plice13/SLT-gpu)

## How it works

1. **You choose a video** of a single sign: upload one, record one with the webcam (and trim it), or pick an example.
2. **Keypoints:** YOLO finds the signer, MediaPipe finds the body, hand and face points in every frame.
3. **Translation:** the Uni-Sign model (graph network over the keypoints + mT5), fine-tuned on isolated signs, writes the English word.
4. **Result:** the text appears on the Translation card. SHOW KEYPOINTS plays the video with the detected skeleton drawn on it.

The progress bar and log show every step while it runs. Examples have precomputed keypoints, so they are translated faster.

## Quick start

```
conda env create -f environment.yml
conda activate slt-demo
python app.py
```

Details, model files, CPU-only PCs and Hugging Face Spaces: [INSTALL.md](INSTALL.md).

## Documentation

| File | For whom |
| --- | --- |
| [README.md](README.md) | everyone: what the demo does and how to start it |
| [INSTALL.md](INSTALL.md) | installing and running it, locally and on Hugging Face Spaces |
| [TECHNICAL.md](TECHNICAL.md) | maintainers: files, pipeline, keypoints, page layout (CSS), model settings, examples, code origin |
| [info_graphs/](info_graphs/) | one diagram per file and the whole pipeline (PNG) |
| [Uni_Sign/UPSTREAM.md](Uni_Sign/UPSTREAM.md) | what changed in the vendored Uni-Sign code |

## Acknowledgements

Developed at the **University of West Bohemia (ZČU), Department of Cybernetics, Computer Vision group**, with support from the **2026 ZČU internal mini-project programme for the development and wider use of artificial intelligence**.

## Built on

- [zeleznyt/Uni-Sign](https://github.com/zeleznyt/Uni-Sign): the translation model.
- [JSALT2024/slt-demo](https://github.com/JSALT2024/slt-demo) and [JSALT2024/PoseEstimation](https://github.com/JSALT2024/PoseEstimation): the earlier demo and the keypoint extraction used for the training data.

Details per function: [TECHNICAL.md, 'Code origin'](TECHNICAL.md#11--code-origin). License: [MIT](LICENSE).
