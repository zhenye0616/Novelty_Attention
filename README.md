# novelty_attention

## Installation

```bash
pip install -r requirements.txt
# the CLIP repo is declared as a git dependency; if you install manually:
# pip install git+https://github.com/openai/CLIP.git
```

## DVS Gesture dataloader

The `novetly_attention/data/dvsgesture.py` module wraps the
[DVS Gesture dataset](https://research.ibm.com/projects/dvs-gesture-dataset)
through the `tonic` neuromorphic toolbox and exposes ready-to-use PyTorch
`DataLoader` instances.

```python
from novetly_attention.data import (
    DVSGestureLoaderConfig,
    build_dvsgesture_dataloaders,
)

config = DVSGestureLoaderConfig(
    data_dir="/path/to/cache/directory",
    batch_size=32,
    n_time_bins=5,  # frames per sample; set to None to keep raw events
)

train_loader, test_loader = build_dvsgesture_dataloaders(config)

for frames, labels in train_loader:
    # frames: [B, T, H, W]
    # labels: gesture class IDs
    pass
```

Setting `n_time_bins=None` returns raw event arrays `(num_events, 4)` with
`(x, y, polarity, timestamp)` entries.

## EventCLIP encoding for DVSGesture

The `model.eventclip` module adds a thin wrapper around the
[EventCLIP](https://huggingface.co/Eavn/event-clip) checkpoints. It provides:

- `EventCLIPConfig` and `load_eventclip_backbone` to download and load
  EventCLIP weights on top of OpenAI CLIP backbones.
- `EventFrameToImage` / `frames_to_clip_input` to turn the temporal DVS bins
  into CLIP-ready 3-channel images.

A ready-to-run example script lives at
`scripts/encode_dvsgesture_eventclip.py`:

```bash
python scripts/encode_dvsgesture_eventclip.py \
  --data-dir /path/to/dvs_cache \
  --split train \
  --checkpoint vitb.pt \
  --backbone ViT-B/32 \
  --save-path outputs/dvsgesture_eventclip_train.pt
```

Flags such as `--threshold`, `--clamp`, and `--stack-size` control how event
bins are accumulated prior to encoding. The script normalizes embeddings and
optionally serializes them (features + labels) for downstream few-shot or
linear-probe experiments.
