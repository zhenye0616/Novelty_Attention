"""Extract EventCLIP embeddings for the DVSGesture dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from tqdm import tqdm

from data import (
    DVSGestureLoaderConfig,
    build_dvsgesture_dataloader,
)
from model import EventCLIPConfig, EventFrameToImage, load_eventclip_backbone
from model.eventclip import frames_to_clip_input


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=str, required=True, help="Directory where DVS Gesture is cached")
    parser.add_argument("--split", choices=["train", "test"], default="train", help="Dataset split to encode")
    parser.add_argument("--batch-size", type=int, default=32, help="Dataloader batch size")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of dataloader workers")
    parser.add_argument("--n-time-bins", type=int, default=5, help="Bins per sample for ToFrame transform")
    parser.add_argument("--stack-size", type=int, default=None, help="Limit number of frames per sample before differencing")
    parser.add_argument("--threshold", type=float, default=0.0, help="Per-pixel diff threshold before accumulation")
    parser.add_argument("--clamp", type=float, default=10.0, help="Clamp accumulated event image to [0, clamp]")
    parser.add_argument("--repo-id", type=str, default="Eavn/event-clip", help="HuggingFace repo containing EventCLIP checkpoints")
    parser.add_argument("--checkpoint", type=str, default="vitb.pt", help="Checkpoint filename inside the repo")
    parser.add_argument("--backbone", type=str, default="ViT-B/32", help="CLIP backbone variant")
    parser.add_argument("--device", type=str, default=None, help="Device for encoding (defaults to CUDA if available)")
    parser.add_argument("--max-batches", type=int, default=None, help="Encode at most this many batches for quick tests")
    parser.add_argument("--save-path", type=str, default=None, help="Optional path to store features + labels as a .pt file")
    parser.add_argument(
        "--rgb-save-dir",
        type=str,
        default=None,
        help="Optional directory to store the pseudo-RGB tensors used as EventCLIP input",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data_cfg = DVSGestureLoaderConfig(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        n_time_bins=args.n_time_bins,
    )
    train_mode = args.split == "train"
    loader = build_dvsgesture_dataloader(data_cfg, train=train_mode)

    convert = EventFrameToImage(
        stack_size=args.stack_size,
        threshold=args.threshold,
        clamp=args.clamp,
    )

    clip_cfg = EventCLIPConfig(
        repo_id=args.repo_id,
        checkpoint=args.checkpoint,
        backbone=args.backbone,
        device=args.device,
    )
    model, preprocess = load_eventclip_backbone(clip_cfg)
    device = clip_cfg.resolve_device()
    model.eval()

    features = []
    labels = []
    rgb_batches = []
    rgb_labels = []
    capture_rgb = args.rgb_save_dir is not None

    with torch.no_grad():
        for batch_idx, (frames, y) in enumerate(tqdm(loader, desc="Encoding", unit="batch")):
            clip_inputs = []
            rgb_to_save = []
            for sample in frames:
                if capture_rgb:
                    clip_tensor, rgb = frames_to_clip_input(
                        sample,
                        preprocess,
                        converter=convert,
                        return_rgb=True,
                    )
                    rgb_to_save.append(rgb)
                else:
                    clip_tensor = frames_to_clip_input(sample, preprocess, converter=convert)
                clip_inputs.append(clip_tensor)

            batch_tensor = torch.stack(clip_inputs).to(device)
            embeddings = model.encode_image(batch_tensor)
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
            features.append(embeddings.cpu())
            labels.append(y.clone())

            if capture_rgb:
                rgb_stack = torch.stack(rgb_to_save).cpu()
                rgb_batches.append(rgb_stack)
                rgb_labels.append(y.clone())

            if args.max_batches is not None and (batch_idx + 1) >= args.max_batches:
                break

    features_tensor = torch.cat(features, dim=0)
    labels_tensor = torch.cat(labels, dim=0)
    print(f"Encoded {features_tensor.shape[0]} samples into {features_tensor.shape[1]}-D features")

    if args.save_path:
        save_path = Path(args.save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "features": features_tensor,
            "labels": labels_tensor,
            "backbone": args.backbone,
            "checkpoint": args.checkpoint,
            "split": args.split,
        }, save_path)
        print(f"Saved embeddings to {save_path}")

    if capture_rgb:
        rgb_tensor = torch.cat(rgb_batches, dim=0)
        rgb_labels_tensor = torch.cat(rgb_labels, dim=0)
        rgb_dir = Path(args.rgb_save_dir)
        rgb_dir.mkdir(parents=True, exist_ok=True)
        rgb_path = rgb_dir / f"dvsgesture_rgb_{args.split}_thr{args.threshold}.pt"
        torch.save(
            {
                "rgb": rgb_tensor,
                "labels": rgb_labels_tensor,
                "n_time_bins": args.n_time_bins,
                "threshold": args.threshold,
                "stack_size": args.stack_size,
            },
            rgb_path,
        )
        print(f"Saved pseudo-RGB tensors to {rgb_path}")


if __name__ == "__main__":
    main()
