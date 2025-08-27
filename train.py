import argparse
import os
from pathlib import Path
from typing import Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from lipreader.data.grid_dataset import GridDataset
from lipreader.data.transforms import VideoAugment
from lipreader.model.ctc_lipreader import LipreadingCTC
from lipreader.utils.ctc import TextTokenizer, ctc_greedy_decode, sequence_error_rates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CTC lipreading on GRID subset")
    parser.add_argument("--data-root", type=str, default="datasets/grid/s1", help="Path to GRID s1 root containing video/ and align/")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--frames", type=int, default=64, help="Max frames per clip (uniformly sampled if longer)")
    parser.add_argument("--img-size", type=int, default=112)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save-dir", type=str, default="runs")
    parser.add_argument("--resume", type=str, default="", help="Optional checkpoint to resume")
    return parser.parse_args()


def create_dataloaders(data_root: str, tokenizer: TextTokenizer, img_size: int, frames: int, batch_size: int, num_workers: int) -> Tuple[DataLoader, DataLoader]:
    train_t = VideoAugment(img_size=img_size, is_train=True)
    val_t = VideoAugment(img_size=img_size, is_train=False)
    train_ds = GridDataset(root=data_root, split="train", tokenizer=tokenizer, max_frames=frames, transform=train_t)
    val_ds = GridDataset(root=data_root, split="val", tokenizer=tokenizer, max_frames=frames, transform=val_t)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, collate_fn=train_ds.collate)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True, collate_fn=val_ds.collate)
    return train_loader, val_loader


def save_checkpoint(state: dict, save_path: str) -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(state, save_path)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Tokenizer: a-z and space
    tokenizer = TextTokenizer()

    train_loader, val_loader = create_dataloaders(
        data_root=args.data_root,
        tokenizer=tokenizer,
        img_size=args.img_size,
        frames=args.frames,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    model = LipreadingCTC(num_classes=tokenizer.num_classes)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)

    start_epoch = 0
    best_val_cer = 1e9
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])  # type: ignore[index]
        optimizer.load_state_dict(ckpt["optimizer"])  # type: ignore[index]
        scheduler.load_state_dict(ckpt["scheduler"])  # type: ignore[index]
        start_epoch = ckpt.get("epoch", 0) + 1
        best_val_cer = ckpt.get("best_val_cer", best_val_cer)

    for epoch in range(start_epoch, args.epochs):
        model.train()
        train_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [train]"):
            video, video_lengths, targets, target_lengths = [x.to(device) if torch.is_tensor(x) else x for x in batch]

            optimizer.zero_grad(set_to_none=True)
            logits = model(video)  # [B, T, C]
            log_probs = logits.log_softmax(dim=-1)
            input_lengths = video_lengths
            loss = criterion(
                log_probs.permute(1, 0, 2),  # [T, B, C]
                targets,
                input_lengths,
                target_lengths,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()
        avg_train_loss = train_loss / max(1, len(train_loader))

        # Validation
        model.eval()
        val_loss = 0.0
        all_preds, all_targets = [], []
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{args.epochs} [val]"):
                video, video_lengths, targets, target_lengths = [x.to(device) if torch.is_tensor(x) else x for x in batch]
                logits = model(video)
                log_probs = logits.log_softmax(dim=-1)
                input_lengths = video_lengths
                loss = criterion(
                    log_probs.permute(1, 0, 2),
                    targets,
                    input_lengths,
                    target_lengths,
                )
                val_loss += loss.item()

                # Decode greedy
                pred_texts = ctc_greedy_decode(logits, tokenizer)
                target_texts = tokenizer.batch_decode_targets(targets, target_lengths)
                all_preds.extend(pred_texts)
                all_targets.extend(target_texts)

        avg_val_loss = val_loss / max(1, len(val_loader))
        cer, wer = sequence_error_rates(all_preds, all_targets)

        print(f"Epoch {epoch+1}: train_loss={avg_train_loss:.4f} val_loss={avg_val_loss:.4f} CER={cer:.3f} WER={wer:.3f}")

        is_best = cer < best_val_cer
        if is_best:
            best_val_cer = cer

        save_path = Path(args.save_dir) / ("best.pt" if is_best else f"epoch_{epoch+1}.pt")
        save_checkpoint(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_val_cer": best_val_cer,
                "tokenizer": tokenizer.state_dict(),
                "img_size": args.img_size,
                "frames": args.frames,
            },
            str(save_path),
        )


if __name__ == "__main__":
    main()


