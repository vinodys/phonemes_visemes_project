from typing import Optional

import torch
import torchvision.transforms.functional as TF


class VideoAugment:
    def __init__(self, img_size: int = 112, is_train: bool = True) -> None:
        self.img_size = img_size
        self.is_train = is_train

    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        # video: [T, H, W, C] in [0,1]
        t, h, w, c = video.shape
        side = min(h, w)
        top = (h - side) // 2
        left = (w - side) // 2
        video = video[:, top:top+side, left:left+side]

        # Resize each frame and apply light augmentation
        frames = []
        for i in range(video.shape[0]):
            frame = video[i].permute(2, 0, 1)  # [C,H,W]
            frame = TF.resize(frame, [self.img_size, self.img_size])
            if self.is_train:
                if torch.rand(1).item() < 0.5:
                    frame = TF.hflip(frame)
            # Normalize to mean=0.5, std=0.5
            frame = (frame - 0.5) / 0.5
            frames.append(frame)
        out = torch.stack(frames, dim=0).permute(0, 2, 3, 1)  # [T,H,W,C]
        return out


