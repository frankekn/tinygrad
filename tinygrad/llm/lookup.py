from __future__ import annotations
"""O(1) suffix n-gram prompt/history lookup for lossless hybrid speculative decoding."""

_BITS = 18  # Inkling-2-Mini valid vocab 200,058 < 2^18 (262,144)
_MASK = (1 << _BITS) - 1


class PromptLookupSlot:
  """Incremental suffix n-gram index (n=4, 3) mapping n-gram -> latest continuation start index."""
  __slots__ = ("tokens", "idx4", "idx3", "max_index_toks")

  def __init__(self, max_index_toks:int=65536):
    self.tokens: list[int] = []
    self.idx4: dict[int, int] = {}
    self.idx3: dict[int, int] = {}
    self.max_index_toks = max_index_toks

  def reset(self, toks:list[int]|None=None) -> None:
    self.tokens = []
    self.idx4.clear()
    self.idx3.clear()
    if toks:
      self.extend(toks)

  def extend(self, new_toks:list[int]) -> None:
    if not new_toks:
      return
    toks = self.tokens
    old_n = len(toks)
    toks.extend(int(t) for t in new_toks)
    n = len(toks)
    # Index every n-gram ending at position p (continuation starts at p, so p < n -> >= 1 token exists after).
    # For very large prompts (> max_index_toks), index the most recent max_index_toks window.
    start_p = max(3, old_n, n - self.max_index_toks)
    idx3 = self.idx3
    idx4 = self.idx4
    for p in range(start_p, n):
      t1 = toks[p - 1] & _MASK
      t2 = toks[p - 2] & _MASK
      t3 = toks[p - 3] & _MASK
      k3 = (t3 << (2 * _BITS)) | (t2 << _BITS) | t1
      idx3[k3] = p
      if p >= 4:
        t4 = toks[p - 4] & _MASK
        idx4[(t4 << (3 * _BITS)) | k3] = p

  def query(self, pending_tok:int, draft_len:int=7, min_n:int=3) -> list[int]|None:
    toks = self.tokens
    n = len(toks)
    if n < 3 + draft_len:
      return None
    t0 = int(pending_tok) & _MASK
    t1 = toks[-1] & _MASK
    t2 = toks[-2] & _MASK
    # Prefer 4-gram match first (highest precision), then 3-gram if min_n <= 3.
    if n >= 4 + draft_len:
      t3 = toks[-3] & _MASK
      k4 = (t3 << (3 * _BITS)) | (t2 << (2 * _BITS)) | (t1 << _BITS) | t0
      pos = self.idx4.get(k4)
      if pos is not None and pos + draft_len <= n:
        return toks[pos:pos + draft_len]
    if min_n <= 3:
      k3 = (t2 << (2 * _BITS)) | (t1 << _BITS) | t0
      pos = self.idx3.get(k3)
      if pos is not None and pos + draft_len <= n:
        return toks[pos:pos + draft_len]
    return None


class PromptLookupManager:
  """Per-slot prompt/history n-gram lookup manager."""
  def __init__(self, max_batch:int, min_n:int=3):
    self.slots = [PromptLookupSlot() for _ in range(max_batch)]
    self.min_n = min_n

  def reset_slot(self, slot_id:int) -> None:
    self.slots[slot_id].reset()

  def set_slot_tokens(self, slot_id:int, toks:list[int]) -> None:
    self.slots[slot_id].reset(toks)

  def append_slot_tokens(self, slot_id:int, toks:list[int]) -> None:
    self.slots[slot_id].extend(toks)

  def query(self, slot_id:int, pending_tok:int, draft_len:int=7) -> list[int]|None:
    return self.slots[slot_id].query(pending_tok, draft_len=draft_len, min_n=self.min_n)
