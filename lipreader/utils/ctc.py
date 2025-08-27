from typing import Dict, List, Tuple

import torch


class TextTokenizer:
    """Character-level tokenizer with CTC blank at index 0.

    Alphabet: space + a-z
    """

    def __init__(self) -> None:
        self.blank_idx = 0
        self.alphabet = " abcdefghijklmnopqrstuvwxyz"
        self.char2idx: Dict[str, int] = {ch: i + 1 for i, ch in enumerate(self.alphabet)}
        self.char2idx["<blank>"] = self.blank_idx
        self.idx2char: Dict[int, str] = {i + 1: ch for i, ch in enumerate(self.alphabet)}
        self.idx2char[self.blank_idx] = ""

    @property
    def num_classes(self) -> int:
        # include blank
        return len(self.alphabet) + 1

    def normalize_text(self, text: str) -> str:
        text = text.lower()
        filtered = []
        for ch in text:
            if ch in self.alphabet:
                filtered.append(ch)
            elif ch == "\t":
                filtered.append(" ")
        return "".join(filtered)

    def encode(self, text: str) -> List[int]:
        text = self.normalize_text(text)
        return [self.char2idx[ch] for ch in text]

    def decode(self, ids: List[int]) -> str:
        return "".join(self.idx2char.get(i, "") for i in ids)

    def batch_decode_targets(self, targets: torch.Tensor, target_lengths: torch.Tensor) -> List[str]:
        """Decode concatenated 1D targets using lengths.

        targets: 1D tensor of concatenated targets
        target_lengths: [B]
        """
        texts: List[str] = []
        offset = 0
        for l in target_lengths.tolist():
            seq = targets[offset : offset + l].tolist()
            texts.append(self.decode(seq))
            offset += l
        return texts

    def state_dict(self) -> Dict[str, object]:
        return {"alphabet": self.alphabet}

    def load_state_dict(self, state: Dict[str, object]) -> None:
        # For future compatibility
        self.alphabet = state.get("alphabet", self.alphabet)  # type: ignore[assignment]


def ctc_greedy_decode(logits: torch.Tensor, tokenizer: TextTokenizer) -> List[str]:
    """Greedy CTC decoding.

    logits: [B, T, C]
    """
    probs = logits.softmax(dim=-1)
    best = probs.argmax(dim=-1)  # [B, T]
    texts: List[str] = []
    for b in range(best.shape[0]):
        prev = tokenizer.blank_idx
        seq: List[int] = []
        for t in range(best.shape[1]):
            idx = best[b, t].item()
            if idx != tokenizer.blank_idx and idx != prev:
                seq.append(idx)
            prev = idx
        texts.append(tokenizer.decode(seq))
    return texts


def _edit_distance(a: List[str], b: List[str]) -> int:
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        dp[i][0] = i
    for j in range(len(b) + 1):
        dp[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[-1][-1]


def sequence_error_rates(pred_texts: List[str], tgt_texts: List[str]) -> Tuple[float, float]:
    # CER: per-character edit distance
    tot_chars = 0
    char_errs = 0
    tot_words = 0
    word_errs = 0
    for p, t in zip(pred_texts, tgt_texts):
        pc, tc = list(p), list(t)
        char_errs += _edit_distance(pc, tc)
        tot_chars += max(1, len(tc))
        pw, tw = p.split(), t.split()
        word_errs += _edit_distance(pw, tw)
        tot_words += max(1, len(tw))
    cer = char_errs / tot_chars if tot_chars > 0 else 0.0
    wer = word_errs / tot_words if tot_words > 0 else 0.0
    return cer, wer


