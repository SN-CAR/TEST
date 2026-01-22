# src/utils/vocab.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

from collections import Counter


@dataclass
class Vocab:
    """
    Minimal vocabulary helper for integer-token datasets.

    This class is optional. The project assumes tokens are already ids.
    It can still be useful to infer vocab_size from data and validate ranges.
    """
    pad_id: int = 0
    unk_id: int = 1

    @staticmethod
    def infer_vocab_size(seqs: Iterable[List[int]], min_size: int = 2) -> int:
        mx = -1
        for s in seqs:
            if not s:
                continue
            m = max(s)
            if m > mx:
                mx = m
        return max(min_size, mx + 1)

    @staticmethod
    def token_histogram(seqs: Iterable[List[int]], topk: int = 20) -> List[Tuple[int, int]]:
        cnt = Counter()
        for s in seqs:
            cnt.update(s)
        return cnt.most_common(topk)

    @staticmethod
    def validate_token_range(seqs: Iterable[List[int]], vocab_size: int) -> Dict[str, int]:
        """Returns counts of out-of-range tokens for sanity checks."""
        bad = 0
        total = 0
        for s in seqs:
            for t in s:
                total += 1
                if t < 0 or t >= vocab_size:
                    bad += 1
        return {"total_tokens": total, "out_of_range": bad}
