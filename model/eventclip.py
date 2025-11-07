"""EventCLIP backbone utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from huggingface_hub import hf_hub_download
from torchvision.transforms import functional as TF


def _import_clip():
    try:
        import clip  # type: ignore
    except ImportError as exc:  # pragma: no cover - helpful message only
        raise ImportError(
            "EventCLIP integration requires the OpenAI CLIP package.\n"
            "Install it via `pip install git+https://github.com/openai/CLIP.git`."
        ) from exc

    return clip


@dataclass
class EventCLIPConfig:
    """Configuration for loading EventCLIP backbones."""

    repo_id: str = "Eavn/event-clip"
    checkpoint: str = "vitb.pt"
    backbone: str = "ViT-B/32"
    cache_dir: Optional[str] = None
    device: Optional[str] = None
    download_kwargs: Optional[dict] = None

    def resolve_device(self) -> str:
        if self.device is not None:
            return self.device
        return "cuda" if torch.cuda.is_available() else "cpu"


def load_eventclip_backbone(
    config: EventCLIPConfig,
) -> Tuple["clip.model.CLIP", torch.nn.Module]:
    """Load an EventCLIP backbone and return the model plus preprocess transform."""

    clip = _import_clip()
    device = config.resolve_device()
    model, preprocess = clip.load(config.backbone, device=device)

    ckpt_path = hf_hub_download(
        repo_id=config.repo_id,
        filename=config.checkpoint,
        cache_dir=config.cache_dir,
        **(config.download_kwargs or {}),
    )

    checkpoint = torch.load(ckpt_path, map_location=device)
    state_dict = checkpoint.get("checkpoint", checkpoint)

    prefix = "encoder_k."
    filtered = {k.replace(prefix, ""): v for k, v in state_dict.items() if k.startswith(prefix)}

    missing, unexpected = model.load_state_dict(filtered, strict=False)
    if missing:  # pragma: no cover - informational logging only
        print(f"[EventCLIP] Missing keys: {missing}")
    if unexpected:  # pragma: no cover - informational logging only
        print(f"[EventCLIP] Unexpected keys: {unexpected}")

    return model, preprocess


@dataclass
class EventFrameToImage:
    """Convert stacks of DVS frames into 3-channel tensors for CLIP."""

    stack_size: Optional[int] = None
    threshold: float = 0.0
    clamp: Optional[float] = 10.0
    eps: float = 1e-6

    def __call__(self, frames: torch.Tensor) -> torch.Tensor:
        """Convert `[T, H, W]` frames into a normalized 3xHxW tensor."""

        # Allow either [T, H, W] or [T, C, H, W] (e.g., polarity bins).
        if frames.ndim == 4:
            frames = frames.sum(dim=1)
        elif frames.ndim != 3:
            raise ValueError("Expected frames with shape [T, H, W] or [T, C, H, W]")

        frames = frames.float()
        if self.stack_size is not None:
            frames = frames[: self.stack_size]

        if frames.shape[0] < 2:
            event = frames.sum(dim=0)
        else:
            diffs = torch.abs(frames[1:] - frames[:-1])
            if self.threshold > 0:
                mask = diffs > self.threshold
                diffs = diffs * mask
            event = diffs.sum(dim=0)

        if self.clamp is not None:
            event = event.clamp(min=0.0, max=self.clamp)

        event = event / (event.max() + self.eps)
        rgb = event.unsqueeze(0).repeat(3, 1, 1)
        return rgb


def frames_to_clip_input(
    frames: torch.Tensor,
    preprocess: torch.nn.Module,
    converter: Optional[EventFrameToImage] = None,
    return_rgb: bool = False,
):
    """Convert T,H,W frames into a CLIP-ready tensor (3x224x224).

    Args:
        frames: Tensor with shape [T, H, W] or [T, C, H, W].
        preprocess: CLIP preprocessing transform.
        converter: Optional EventFrameToImage instance.
        return_rgb: If True, also return the normalized 3xHxW tensor.
    """

    converter = converter or EventFrameToImage()
    rgb = converter(frames)
    pil_image = TF.to_pil_image(rgb)
    clip_tensor = preprocess(pil_image)
    if return_rgb:
        return clip_tensor, rgb
    return clip_tensor


__all__ = [
    "EventCLIPConfig",
    "EventFrameToImage",
    "frames_to_clip_input",
    "load_eventclip_backbone",
]
