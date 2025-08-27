## Lipreading (Letters and Words) with 3D-CNN + BiLSTM + CTC

This project trains a lipreading model on the GRID dataset subset found in `datasets/grid/s1` and can run inference on your custom videos in `dataset/`.

### Setup

1) Install dependencies (Python 3.9+ recommended):

```bash
pip install -r requirements.txt
```

2) Ensure FFmpeg is available on your system (TorchVision uses it to decode videos). On Windows, install FFmpeg and make sure it is in PATH.

### Data

- Training data: `datasets/grid/s1/video/*.mpg` with transcripts from `datasets/grid/s1/align/*.align`.
- Inference-only data: `dataset/*/*.mp4` (e.g., A/B/C letters).

The align files provide word-level transcripts. We use characters (a–z and space) as targets for CTC.

### Train

```bash
python train.py --data-root datasets/grid/s1 --epochs 20 --batch-size 4 --num-workers 2
```

Key args:
- `--frames 64` caps frames per clip with uniform sampling.
- `--img-size 112` sets spatial resolution.

### Inference

Predict characters/words from a video file or a folder of videos:

```bash
python infer.py --ckpt runs/best.pt --video dataset/A/A1.mp4
python infer.py --ckpt runs/best.pt --folder dataset/A
```

### Notes

- This is a baseline without face landmark-based mouth cropping. For higher accuracy, integrate a lip ROI extractor (e.g., face alignment + mouth crop) and consider pretraining.
- CTC greedy decoding is used by default; you can add a beam search decoder for better word accuracy.

