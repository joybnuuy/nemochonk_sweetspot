"""Fast Tekken v15 BPE tokenizer & Mistral chat-template formatter for NemoChonk."""

from __future__ import annotations

import base64
import json
from typing import Iterable, Optional

import regex


class TekkenTokenizer:
    """Authentic Tekken v15 byte-level BPE tokenizer reading model/tekken.json."""

    BOS_ID = 1
    EOS_ID = 2
    INST_START_ID = 3
    INST_END_ID = 4
    PAD_ID = 11
    SYS_START_ID = 17
    SYS_END_ID = 18
    THINK_START_ID = 34
    THINK_END_ID = 35

    def __init__(self, tekken_path: str):
        with open(tekken_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        cfg = data["config"]
        self.version: str = cfg.get("version", "v15")
        self.num_special: int = int(cfg["default_num_special_tokens"])
        self.vocab_size: int = int(cfg["default_vocab_size"])
        self.pattern = regex.compile(cfg["pattern"])

        self.special_to_id: dict[str, int] = {}
        self.id_to_special: dict[int, str] = {}
        self.id_to_bytes: list[bytes] = [b""] * self.vocab_size

        for sp in data["special_tokens"]:
            tid = int(sp["rank"])
            s = sp["token_str"]
            self.special_to_id[s] = tid
            self.id_to_special[tid] = s
            if tid < self.vocab_size:
                self.id_to_bytes[tid] = s.encode("utf-8")

        # mergeable_ranks maps raw token bytes -> BPE rank (0..261143); token_id = rank + num_special
        self.mergeable_ranks: dict[bytes, int] = {}
        for v in data["vocab"]:
            rank = int(v["rank"])
            raw = base64.b64decode(v["token_bytes"])
            tid = rank + self.num_special
            if tid < self.vocab_size:
                self.id_to_bytes[tid] = raw
            if raw not in self.mergeable_ranks:
                self.mergeable_ranks[raw] = rank

        # Regex for splitting out explicit non-placeholder special tokens in raw text
        named_specials = [
            s for s in self.special_to_id if not s.startswith("<SPECIAL_")
        ]
        named_specials.sort(key=len, reverse=True)
        self._special_re = regex.compile(
            "(" + "|".join(regex.escape(s) for s in named_specials) + ")"
        )

    def _bpe_encode_piece(self, piece: bytes) -> list[int]:
        ranks = self.mergeable_ranks
        direct = ranks.get(piece)
        if direct is not None:
            return [direct + self.num_special]

        if len(piece) <= 1:
            return [ranks[piece] + self.num_special]

        # Standard tiktoken byte-pair merge algorithm
        parts = [bytes([b]) for b in piece]
        while len(parts) > 1:
            best_rank = None
            best_idx = -1
            for i in range(len(parts) - 1):
                r = ranks.get(parts[i] + parts[i + 1])
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_idx = i
            if best_idx == -1:
                break
            parts[best_idx] = parts[best_idx] + parts[best_idx + 1]
            del parts[best_idx + 1]

        off = self.num_special
        return [ranks[p] + off for p in parts]

    def encode(
        self,
        text: str,
        add_bos: bool = True,
        allow_special: bool = True,
    ) -> list[int]:
        ids: list[int] = [self.BOS_ID] if add_bos else []
        if not text:
            return ids

        segments = self._special_re.split(text) if allow_special else [text]
        for seg in segments:
            if not seg:
                continue
            if allow_special and seg in self.special_to_id:
                ids.append(self.special_to_id[seg])
                continue
            for match in self.pattern.finditer(seg):
                piece_bytes = match.group(0).encode("utf-8")
                ids.extend(self._bpe_encode_piece(piece_bytes))
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        buf = bytearray()
        for tid in ids:
            tid = int(tid)
            if skip_special_tokens and tid < self.num_special:
                if tid not in (self.THINK_START_ID, self.THINK_END_ID):
                    continue
            if 0 <= tid < self.vocab_size:
                buf.extend(self.id_to_bytes[tid])
        return buf.decode("utf-8", errors="replace")

    def decode_token_bytes(self, tid: int, skip_special_tokens: bool = True) -> bytes:
        tid = int(tid)
        if skip_special_tokens and tid < self.num_special:
            if tid not in (self.THINK_START_ID, self.THINK_END_ID):
                return b""
        if 0 <= tid < self.vocab_size:
            return self.id_to_bytes[tid]
        return b""

    def format_chat(
        self,
        messages: list[dict[str, str]],
        add_generation_prompt: bool = True,
        thinking: bool = False,
    ) -> list[int]:
        """Encode OpenAI-style chat messages using Mistral v15 Tekken control tokens."""
        ids: list[int] = [self.BOS_ID]
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                ids.append(self.SYS_START_ID)
                ids.extend(self.encode(content, add_bos=False, allow_special=False))
                ids.append(self.SYS_END_ID)
            elif role == "user":
                ids.append(self.INST_START_ID)
                ids.extend(self.encode(content, add_bos=False, allow_special=False))
                ids.append(self.INST_END_ID)
            elif role == "assistant":
                ids.extend(self.encode(content, add_bos=False, allow_special=True))
                ids.append(self.EOS_ID)
        if add_generation_prompt and thinking:
            ids.append(self.THINK_START_ID)
        return ids


class StreamDecoder:
    """UTF-8 safe incremental token-by-token decoder."""

    def __init__(self, tokenizer: TekkenTokenizer, skip_special_tokens: bool = True):
        self.tokenizer = tokenizer
        self.skip_special_tokens = skip_special_tokens
        self._pending = bytearray()

    def push(self, tid: int) -> str:
        raw = self.tokenizer.decode_token_bytes(tid, self.skip_special_tokens)
        if not raw:
            return ""
        self._pending.extend(raw)
        # Try decoding longest valid UTF-8 prefix
        for trim in range(min(4, len(self._pending))):
            end = len(self._pending) - trim
            try:
                text = bytes(self._pending[:end]).decode("utf-8")
                del self._pending[:end]
                return text
            except UnicodeDecodeError:
                continue
        return ""

    def flush(self) -> str:
        if not self._pending:
            return ""
        text = bytes(self._pending).decode("utf-8", errors="replace")
        self._pending.clear()
        return text
