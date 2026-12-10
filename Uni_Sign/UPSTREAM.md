# Uni_Sign: vendored copy of zeleznyt/Uni-Sign

This folder is a copy of [zeleznyt/Uni-Sign](https://github.com/zeleznyt/Uni-Sign) at commit
[`49af48c`](https://github.com/zeleznyt/Uni-Sign/commit/49af48cbc14073b056efd0d2c0f2c78169c1dfbb)
(2026-03-31, "support loading more generic dataset structure").

Keep it as close to upstream as possible. Every change is listed below and marked in the code with a
`# slt-demo change:` comment.

| File | Status |
| --- | --- |
| `normalization.py` | unchanged |
| `deformable_attention_2d.py` | unchanged |
| `stgcn_layers/__init__.py`, `gcn_utils.py`, `stgcn_block.py` | unchanged |
| `datasets.py` | modified (imports only, see below) |
| `models.py` | modified (imports and mT5 loading, see below) |
| `unisign_model/` | mT5-base config and tokenizer files, identical to upstream `pretrained_weight/mt5-base`; plus the demo checkpoints |

## Changes

**`datasets.py`**
- `import utils as utils` and `from config import rgb_dirs, pose_dirs` removed; `normalization` is imported as `Uni_Sign.normalization`.
- `load_dataset_file()` copied in from upstream `utils.py` (used only by the training loader `S2T_Dataset`).

**`models.py`**
- Package-relative imports (`Uni_Sign.stgcn_layers`, `Uni_Sign.deformable_attention_2d`); `MT5Config` imported.
- `mt5_path = "./Uni_Sign/unisign_model"` defined in the file instead of `from config import mt5_path`.
- mT5 is built from `config.json` (`MT5ForConditionalGeneration(MT5Config...)`) instead of `from_pretrained()`,
  because every mT5 weight is loaded from the Uni-Sign checkpoint afterwards (`load_state_dict(strict=True)` in `backend.py`).
- `try/except` around the `fusion_gate` initialisation (RGB branch only; the demo is pose-only).
- `get_requires_grad_dict()` (training helper) removed.

`forward()`, `generate()`, the ST-GCN graph and all functions the demo calls from `datasets.py`
(`load_part_kp_YTASL`, `_fill_missing_landmarks`, `select_frame_indices`, `sign_space_normalization`, `YTASL_GROUP_SIZES`)
are identical to upstream, and still identical to the current upstream `main` (`a9018da`).