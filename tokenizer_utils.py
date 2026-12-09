"""Unified tokenizer interface and character-level Chinese ASR vocab builder."""

from __future__ import annotations

import argparse
import json
from abc import ABC, abstractmethod
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from text_norm import normalize_text


class BaseTokenizer(ABC):
    """Common interface shared by SentencePiece and Character tokenizers."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def pad_id(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def blank_id(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def unk_id(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def bos_id(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def eos_id(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def encode(self, text: str) -> List[int]:
        raise NotImplementedError

    @abstractmethod
    def decode(self, ids: Sequence[int]) -> str:
        raise NotImplementedError

    @abstractmethod
    def id_to_piece(self, idx: int) -> str:
        raise NotImplementedError


class SentencePieceTokenizer(BaseTokenizer):
    """Wrapper around sentencepiece.SentencePieceProcessor."""

    def __init__(self, model_path: str | Path) -> None:
        import sentencepiece as spm

        self.model_path = str(model_path)
        self.sp = spm.SentencePieceProcessor(model_file=self.model_path)

        raw_pad = self.sp.pad_id()
        raw_unk = self.sp.unk_id()
        raw_bos = self.sp.bos_id()
        raw_eos = self.sp.eos_id()

        self._pad_id = raw_pad if raw_pad >= 0 else 0
        self._blank_id = self._pad_id
        self._unk_id = raw_unk if raw_unk >= 0 else 1
        self._bos_id = raw_bos if raw_bos >= 0 else 2
        self._eos_id = raw_eos if raw_eos >= 0 else 3

    @property
    def vocab_size(self) -> int:
        return int(self.sp.vocab_size())

    @property
    def pad_id(self) -> int:
        return int(self._pad_id)

    @property
    def blank_id(self) -> int:
        return int(self._blank_id)

    @property
    def unk_id(self) -> int:
        return int(self._unk_id)

    @property
    def bos_id(self) -> int:
        return int(self._bos_id)

    @property
    def eos_id(self) -> int:
        return int(self._eos_id)

    def encode(self, text: str) -> List[int]:
        ids = self.sp.encode_as_ids(text)
        return [t if t >= 0 else self._unk_id for t in ids]

    def decode(self, ids: Sequence[int]) -> str:
        skip = {self._pad_id, self._blank_id, self._bos_id, self._eos_id}
        filtered: List[int] = []
        for idx in ids:
            val = int(idx)
            if val == self._eos_id:
                break
            if val not in skip:
                filtered.append(val)
        return self.sp.decode_ids(filtered).strip()

    def id_to_piece(self, idx: int) -> str:
        return self.sp.id_to_piece(int(idx))


class CharTokenizer(BaseTokenizer):
    """Character-level tokenizer for Chinese + alphanumeric/English ASR."""

    SPECIAL_TOKENS = ["<blank>", "<unk>", "<sos>", "<eos>", "<space>"]

    def __init__(self, vocab_path: str | Path) -> None:
        self.vocab_path = str(vocab_path)
        self.id2token: List[str] = []
        with open(self.vocab_path, "r", encoding="utf-8") as f:
            for line in f:
                tok = line.rstrip("\r\n")
                if not tok:
                    continue
                # Support either "token" or "token\tid" / "token\tscore"
                piece = tok.split("\t")[0]
                self.id2token.append(piece)

        self.token2id: Dict[str, int] = {
            tok: idx for idx, tok in enumerate(self.id2token)
        }
        self._pad_id = self.token2id.get("<blank>", self.token2id.get("<pad>", 0))
        self._blank_id = self._pad_id
        self._unk_id = self.token2id.get("<unk>", 1)
        self._bos_id = self.token2id.get("<sos>", self.token2id.get("<s>", 2))
        self._eos_id = self.token2id.get("<eos>", self.token2id.get("</s>", 3))
        self._space_id: Optional[int] = self.token2id.get("<space>")

    @property
    def vocab_size(self) -> int:
        return len(self.id2token)

    @property
    def pad_id(self) -> int:
        return int(self._pad_id)

    @property
    def blank_id(self) -> int:
        return int(self._blank_id)

    @property
    def unk_id(self) -> int:
        return int(self._unk_id)

    @property
    def bos_id(self) -> int:
        return int(self._bos_id)

    @property
    def eos_id(self) -> int:
        return int(self._eos_id)

    def encode(self, text: str) -> List[int]:
        ids: List[int] = []
        for ch in text:
            if ch == " ":
                if self._space_id is not None:
                    ids.append(self._space_id)
            else:
                ids.append(self.token2id.get(ch, self._unk_id))
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        skip = {self._pad_id, self._blank_id, self._bos_id, self._eos_id}
        chars: List[str] = []
        for idx in ids:
            val = int(idx)
            if val == self._eos_id:
                break
            if val in skip or val < 0 or val >= len(self.id2token):
                continue
            tok = self.id2token[val]
            if tok == "<space>":
                chars.append(" ")
            elif tok == "<unk>":
                continue
            else:
                chars.append(tok)
        return "".join(chars).strip()

    def id_to_piece(self, idx: int) -> str:
        if 0 <= idx < len(self.id2token):
            return self.id2token[idx]
        return "<unk>"

    @classmethod
    def build_from_manifests(
        cls,
        manifest_paths: Iterable[str | Path],
        output_vocab_path: str | Path,
        min_freq: int = 1,
        max_vocab_size: int = 6500,
        normalize: bool = True,
    ) -> "CharTokenizer":
        """Build a clean character vocabulary from unified JSONL manifests."""
        counter: Counter[str] = Counter()
        total_lines = 0
        for mpath in manifest_paths:
            with open(mpath, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    total_lines += 1
                    rec = json.loads(line)
                    txt = rec.get("text", "")
                    if normalize:
                        txt = normalize_text(txt, keep_punc=False)
                    for ch in txt:
                        if ch != " ":
                            counter[ch] += 1

        vocab: List[str] = list(cls.SPECIAL_TOKENS)
        seen = set(vocab)

        # Guarantee ASCII digits and uppercase letters
        for ch in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            if ch not in seen:
                vocab.append(ch)
                seen.add(ch)

        for ch, freq in counter.most_common():
            if len(vocab) >= max_vocab_size:
                break
            if freq < min_freq:
                continue
            if ch not in seen:
                vocab.append(ch)
                seen.add(ch)

        out_path = Path(output_vocab_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            for tok in vocab:
                f.write(tok + "\n")

        total_chars = sum(counter.values())
        covered_chars = sum(freq for ch, freq in counter.items() if ch in seen)
        oov_rate = (
            1.0 - (covered_chars / float(total_chars)) if total_chars > 0 else 0.0
        )
        print(
            f"[CharTokenizer] Built {out_path} from {total_lines} records: "
            f"vocab_size={len(vocab)}, unique_chars={len(counter)}, "
            f"token_coverage={(1.0 - oov_rate) * 100:.3f}% (OOV={oov_rate * 100:.3f}%)"
        )
        return cls(out_path)


def load_tokenizer(path: str | Path) -> BaseTokenizer:
    """Auto-detect and load SentencePiece (.model) or CharTokenizer (.txt/.vocab)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Tokenizer file not found: {p}")
    if p.suffix.lower() == ".model":
        return SentencePieceTokenizer(p)
    return CharTokenizer(p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build a Chinese character-level ASR vocabulary from JSONL manifests."
    )
    parser.add_argument(
        "--manifests",
        nargs="+",
        required=True,
        help="Input JSONL manifest file(s).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="tokenizer/zh_char_vocab.txt",
        help="Output vocabulary file path.",
    )
    parser.add_argument("--min-freq", type=int, default=1)
    parser.add_argument("--max-vocab-size", type=int, default=6500)
    args = parser.parse_args()

    CharTokenizer.build_from_manifests(
        manifest_paths=args.manifests,
        output_vocab_path=args.out,
        min_freq=args.min_freq,
        max_vocab_size=args.max_vocab_size,
    )
