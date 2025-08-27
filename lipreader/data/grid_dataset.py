import os
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import torch
from torch.utils.data import Dataset
from torchvision.io import read_video


class GridDataset(Dataset):
    """GRID subset dataset that reads videos and transcripts.

    Expects structure:
      root/
        video/*.mpg
        align/*.align

    Split is created by a deterministic filename split.
    """

    def __init__(
        self,
        root: str,
        split: str,
        tokenizer,
        max_frames: int = 64,
        transform=None,
        val_ratio: float = 0.1,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.split = split
        self.tokenizer = tokenizer
        self.max_frames = max_frames
        self.transform = transform

        video_dir = self.root / "video"
        align_dir = self.root / "align"
        self.samples: List[Tuple[str, str]] = []
        for v in sorted(video_dir.glob("*.mpg")):
            stem = v.stem
            a = align_dir / f"{stem}.align"
            if a.exists():
                self.samples.append((str(v), str(a)))

        # Deterministic split by hash of filename
        train_samples, val_samples = [], []
        for v, a in self.samples:
            h = abs(hash(Path(v).name)) % 100
            if h < int(val_ratio * 100):
                val_samples.append((v, a))
            else:
                train_samples.append((v, a))

        if split == "train":
            self.samples = train_samples
        elif split == "val":
            self.samples = val_samples
        else:
            raise ValueError("split must be 'train' or 'val'")

    def __len__(self) -> int:
        return len(self.samples)

    def _read_align_to_text(self, path: str) -> str:
        # GRID .align format: start end word per line, including <sil>
        words: List[str] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 3:
                    continue
                word = parts[2]
                if word == "<sil>":
                    continue
                words.append(word)
        text = " ".join(words)
        text = text.lower()
        return text

    def _sample_frames(self, video: torch.Tensor) -> torch.Tensor:
        # video: [T, H, W, C] float in [0,1]
        t = video.shape[0]
        if t <= self.max_frames:
            return video
        idx = torch.linspace(0, t - 1, steps=self.max_frames).long()
        return video.index_select(0, idx)

    def __getitem__(self, index: int):
        vpath, apath = self.samples[index]
        # Read video [T, H, W, C]
        video, _, _ = read_video(vpath, pts_unit="sec")
        video = video.float() / 255.0
        if self.transform is not None:
            video = self.transform(video)  # [T, H, W, C]
        video = self._sample_frames(video)
        text = self._read_align_to_text(apath)
        targets = self.tokenizer.encode(text)
        return video.permute(3, 0, 1, 2), torch.tensor(video.shape[0], dtype=torch.long), torch.tensor(targets, dtype=torch.long), torch.tensor(len(targets), dtype=torch.long)

    def collate(self, batch):
        videos, v_lens, targets, t_lens = zip(*batch)
        # Pad videos to max T
        max_t = max(v_lens).item()
        bsz = len(batch)
        c, h, w = videos[0].shape[0], videos[0].shape[2], videos[0].shape[3]
        padded_v = torch.zeros(bsz, c, max_t, h, w, dtype=videos[0].dtype)
        for i, (v, l) in enumerate(zip(videos, v_lens)):
            padded_v[i, :, : l.item()] = v[:, : l.item()]

        # Concatenate targets (no padding) for CTC
        concat_targets = torch.cat([t[: l.item()] for t, l in zip(targets, t_lens)], dim=0)

        v_lens_tensor = torch.stack(v_lens)
        t_lens_tensor = torch.stack(t_lens)
        return padded_v, v_lens_tensor, concat_targets, t_lens_tensor


