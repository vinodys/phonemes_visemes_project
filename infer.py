import argparse
import os
from pathlib import Path
from typing import List

import torch
from torchvision.io import read_video
import torchvision.transforms.functional as TF

from lipreader.model.ctc_lipreader import LipreadingCTC
from lipreader.utils.ctc import TextTokenizer, ctc_greedy_decode


def load_video_tensor(path: str, img_size: int, max_frames: int) -> torch.Tensor:
    video, _, _ = read_video(path, pts_unit="sec")  # [T, H, W, C], RGB, uint8
    video = video.float() / 255.0
    # Center-crop to square then resize
    h, w = video.shape[1], video.shape[2]
    side = min(h, w)
    top = (h - side) // 2
    left = (w - side) // 2
    video = video[:, top:top+side, left:left+side]
    # Resize and normalize the same way as training
    frames = []
    for i in range(video.shape[0]):
        frame = video[i].permute(2, 0, 1)
        frame = TF.resize(frame, [img_size, img_size])
        frame = (frame - 0.5) / 0.5
        frames.append(frame)
    video = torch.stack(frames, dim=0)
    if video.shape[0] > max_frames:
        # Uniform sample max_frames indices
        idx = torch.linspace(0, video.shape[0]-1, steps=max_frames).long()
        video = video.index_select(0, idx)
    return video.permute(0, 2, 3, 1)  # [T, H, W, C]


def predict_on_paths(ckpt: str, paths: List[str]) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(ckpt, map_location=device)
    tokenizer = TextTokenizer()
    if "tokenizer" in state:
        tokenizer.load_state_dict(state["tokenizer"])  # type: ignore[index]
    model = LipreadingCTC(num_classes=tokenizer.num_classes).to(device)
    model.load_state_dict(state["model"])  # type: ignore[index]
    model.eval()

    img_size = state.get("img_size", 112)
    frames = state.get("frames", 64)

    with torch.no_grad():
        for p in paths:
            vid = load_video_tensor(p, img_size=img_size, max_frames=frames)  # [T,H,W,C]
            vid = vid.permute(3, 0, 1, 2).unsqueeze(0).to(device)  # [B=1, C, T, H, W]
            logits = model(vid)
            text = ctc_greedy_decode(logits, tokenizer)[0]
            print(f"{p}: {text}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Infer lipreading from video(s)")
    ap.add_argument("--ckpt", required=True, type=str)
    ap.add_argument("--video", type=str, default="")
    ap.add_argument("--folder", type=str, default="")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    paths: List[str] = []
    if args.video:
        paths.append(args.video)
    if args.folder:
        for ext in ("*.mp4", "*.mpg", "*.avi", "*.mov"):
            paths.extend([str(p) for p in Path(args.folder).glob(ext)])
    if not paths:
        raise SystemExit("Provide --video or --folder with video files")
    predict_on_paths(args.ckpt, paths)


if __name__ == "__main__":
    main()


