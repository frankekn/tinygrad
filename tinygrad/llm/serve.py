from __future__ import annotations
import numpy as np
import collections, functools, json, os, pathlib, queue, re, socket, socketserver, threading, time, traceback, typing, uuid
from tinygrad.helpers import DEBUG, colored, getenv, stderr_log
from tinygrad.viz.serve import TCPServerWithReuse, Handler as VizHandler
from tinygrad.llm.tokenizer import SimpleTokenizer
from tinygrad.llm.model import Transformer

DSML = "\uff5cDSML\uff5c"  # the DeepSeek tool call tags, between fullwidth bars

def parse_tool_call(s:str) -> tuple[str, typing.Any]|None:
  s = s.strip()
  # Kimi-K3 format: tool="name" index="1"<|sep|><|open|>argument key="key" type="string"<|sep|>value<|close|>argument<|sep|>...
  if (m := re.fullmatch(r'tool="([^"]+)"(?: index="\d+")?<\|sep\|>(.*)', s, re.DOTALL)):
    pattern = r'<\|open\|>argument key="([^"]+)" type="([^"]+)"<\|sep\|>(.*?)<\|close\|>argument<\|sep\|>'
    if re.sub(pattern, '', m[2], flags=re.DOTALL).strip(): return None
    def unescape(v:str) -> str: return v.replace('&quot;', '"').replace('&amp;', '&')
    try: return unescape(m[1]), {unescape(a[1]): a[3] if a[2] == "string" else json.loads(a[3]) for a in re.finditer(pattern, m[2], re.DOTALL)}
    except json.JSONDecodeError: return None
  # DeepSeek DSML format: name="name">\n<{DSML}parameter name="key" string="true|false">value</{DSML}parameter>..., V4.1 puts a space after DSML
  if (m := re.fullmatch(r'name="([^"]+)">(.*)', s, re.DOTALL)):
    pattern = rf'<{DSML} ?parameter name="([^"]+)" string="(true|false)">(.*?)</{DSML} ?parameter>'
    if re.sub(pattern, '', m[2], flags=re.DOTALL).strip(): return None
    try: return m[1], {a[1]: a[3] if a[2] == "true" else json.loads(a[3]) for a in re.finditer(pattern, m[2], re.DOTALL)}
    except json.JSONDecodeError: return None
  if s.startswith("{"):  # hermes JSON format: {"name": ..., "arguments": {...}}
    try:
      call = json.loads(s)
      return call["name"], call.get("arguments", call.get("parameters", {}))
    except (json.JSONDecodeError, KeyError): return None
  # XML format: <function=name>\n<parameter=key>\nvalue\n</parameter>...</function>
  # GLM format: name<arg_key>key</arg_key><arg_value>value</arg_value>...
  patterns = (
    (r"<function=([^>]+)>\s*(.*?)\s*(?:</function>)?$", r"<parameter=([^>]+)>(.*?)</parameter>"),
    (r"([\w.-]+)\s*((?:<arg_key>[^<]+</arg_key>\s*<arg_value>.*?</arg_value>\s*)*)$", r"<arg_key>([^<]+)</arg_key>\s*<arg_value>(.*?)</arg_value>"))
  for call_pattern, arg_pattern in patterns:
    if (fm := re.match(call_pattern, s, re.DOTALL)):
      args = {}
      for pm in re.finditer(arg_pattern, fm.group(2), re.DOTALL):
        value = re.sub(r"^\r?\n|\r?\n\Z", "", pm.group(2))
        try: args[pm.group(1)] = json.loads(value)
        except json.JSONDecodeError: args[pm.group(1)] = value
      return fm.group(1), args
  return None

def normalize_messages(messages:list[dict], is_inkling:bool=False) -> None:
  # chat templates expect tool_call arguments as dicts (OpenAI clients send JSON strings)
  for m in messages:
    if m.get("role") == "developer": m["role"] = "system"
    if not m.get("reasoning_content") and isinstance(m.get("reasoning"), str):
      m["reasoning_content"] = m["reasoning"]
    for tc in m.get("tool_calls") or []:
      if "function" in tc:
        args = tc["function"].get("arguments")
        if args is None or args == "": tc["function"]["arguments"] = {}
        elif isinstance(args, str):
          try:
            parsed = json.loads(args)
            tc["function"]["arguments"] = parsed if isinstance(parsed, dict) else {}
          except json.JSONDecodeError: tc["function"]["arguments"] = {}
    # string-only templates need text parts joined and explicit null content emptied
    if m.get("content", "") is None: m["content"] = ""
    elif isinstance(c := m.get("content"), list) and all(p.get("type") == "text" for p in c): m["content"] = "".join(p["text"] for p in c)

def disconnected(conn:socket.socket) -> bool:
  # non-blocking peek, b'' means the client closed (or half-closed). assumes no socket timeout is set.
  try: return conn.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b''
  except BlockingIOError: return False
  except OSError: return True

class StreamRouter:
  # routes streamed output text to (field, text) deltas, keeping tool_call regions in .buf for the final parse
  # (start think, end think, end content, tool call, special token that selects the format)
  FORMATS = (("<think>", "</think>", "<tool_call>", r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", "<tool_call>"),
             ("<|open|>think<|sep|>", "<|close|>think<|sep|><|open|>response<|sep|>", "<|close|>response<|sep|>",
              r"<\|open\|>call \s*(.*?)\s*(?:<\|close\|>call<\|sep\|>|$)", "<|close|>"),
             # the calls block is function_calls (V3.2), tool_calls (V4) or " calls" (V4.1)
             ("<think>", "</think>", f"\n\n<{DSML}", rf"<{DSML} ?invoke (.*?)\s*(?:</{DSML} ?invoke>|$)", DSML))
  def __init__(self, special_tokens:dict[str, int], reasoning:bool=False):
    self.think, self.end_think, self.end_content, self.call = next((f for f in self.FORMATS if f[-1] in special_tokens),
                                                                   self.FORMATS[0])[:-1]
    self.buf = ""
    self.mode = "reasoning" if reasoning else "undecided"  # output inside a think block is sent as reasoning_content
  def split(self, tag:str, final:bool) -> tuple[str, bool]:
    # split buf on the first full tag, holding back a partial tag at the end unless final
    if tag in self.buf:
      before, self.buf = self.buf.split(tag, 1)
      return before, True
    hold = max((i for i in range(1, min(len(self.buf), len(tag))+1) if tag.startswith(self.buf[-i:])), default=0) if not final else 0
    emit, self.buf = self.buf[:len(self.buf)-hold], self.buf[len(self.buf)-hold:]
    return emit, False
  def route(self, piece:str, final:bool=False) -> typing.Iterator[tuple[str, str]]:
    self.buf += piece
    if self.mode == "undecided":  # decide whether the output starts with a think block
      if not final and len(self.buf) < len(self.think) and self.think.startswith(self.buf): return
      self.mode, self.buf = ("reasoning", self.buf[len(self.think):]) if self.buf.startswith(self.think) else ("content", self.buf)
    if self.mode == "reasoning":
      emit, done = self.split(self.end_think, final)
      if emit: yield "reasoning_content", emit
      if not done: return
      self.mode = "content"
    if self.mode == "tool": return
    emit, found = self.split(self.end_content, final)
    if emit: yield "content", emit
    if found: self.mode, self.buf = "tool", self.end_content + self.buf

class InklingStreamRouter:
  """Streams Inkling 2 multi-block turns (<|message_model|><|content_*|>...<|end_message|>)."""
  HEADER = "<|message_model|>"
  THINK = "<|content_thinking|>"
  TEXT = "<|content_text|>"
  TOOL_JSON = "<|content_invoke_tool_json|>"
  TOOL_TEXT = "<|content_invoke_tool_text|>"
  END = "<|end_message|>"
  OPEN_TAGS = (THINK, TEXT, TOOL_JSON, TOOL_TEXT)

  def __init__(self):
    self.mode = "idle"
    self.buf = ""
    self._pending_tool_name = ""
    self.tool_calls: list[tuple[str, typing.Any]] = []
    self.call = r"(?!)"  # handled directly via self.tool_calls

  def _split_end(self, final:bool) -> tuple[str, bool]:
    tag = self.END
    if tag in self.buf:
      before, self.buf = self.buf.split(tag, 1)
      return before, True
    hold = 0 if final else max((i for i in range(1, min(len(self.buf), len(tag)) + 1) if tag.startswith(self.buf[-i:])), default=0)
    emit, self.buf = self.buf[:len(self.buf)-hold], self.buf[len(self.buf)-hold:]
    return emit, False

  def route(self, piece:str, final:bool=False) -> typing.Iterator[tuple[str, str]]:
    self.buf += piece
    while True:
      if self.mode == "idle":
        best_idx, best_tag = -1, ""
        for tag in self.OPEN_TAGS:
          idx = self.buf.find(tag)
          if idx != -1 and (best_idx == -1 or idx < best_idx): best_idx, best_tag = idx, tag
        if best_idx != -1:
          prefix = self.buf[:best_idx]
          self.buf = self.buf[best_idx + len(best_tag):]
          if best_tag == self.THINK: self.mode = "thinking"
          elif best_tag == self.TEXT: self.mode = "text"
          else:
            name = prefix.rsplit(self.HEADER, 1)[1].strip() if self.HEADER in prefix else prefix.strip()
            self._pending_tool_name = name
            self.mode = "tool_json" if best_tag == self.TOOL_JSON else "tool_text"
          continue
        if final:
          leftover = self.buf.replace(self.HEADER, "").replace(self.END, "").strip()
          self.buf = ""
          if leftover: yield "content", leftover
        return
      if self.mode in ("thinking", "text"):
        field = "reasoning_content" if self.mode == "thinking" else "content"
        emit, done = self._split_end(final)
        if emit: yield field, emit
        if done:
          self.mode = "idle"
          continue
        return
      if self.mode in ("tool_json", "tool_text"):
        if self.END in self.buf or final:
          if self.END in self.buf: raw, self.buf = self.buf.split(self.END, 1)
          else: raw, self.buf = self.buf, ""
          raw_s = raw.strip()
          if self.mode == "tool_json":
            try:
              obj = json.loads(raw_s)
              if isinstance(obj, dict) and (name := (obj.get("name") or self._pending_tool_name)):
                args = obj.get("args", obj.get("arguments", obj.get("parameters", {})))
                self.tool_calls.append((str(name), args if isinstance(args, (dict, str)) else {}))
              elif raw_s: yield "content", raw_s
            except json.JSONDecodeError:
              stderr_log(f"{colored('failed to parse inkling tool call', 'red')}: {raw_s[:200]}\n")
              if raw_s: yield "content", raw_s
          else:
            if self._pending_tool_name: self.tool_calls.append((self._pending_tool_name, {"input": raw_s}))
            elif raw_s: yield "content", raw_s
          self._pending_tool_name = ""
          self.mode = "idle"
          if not final: continue
        return

class Request:
  def __init__(self, ids:list[int], disconnected:typing.Callable[[], bool], max_tokens:int|None=None, temperature:float=0.0,
               log_prefix:str="", top_p:float=1.0, top_k:int=0, min_p:float=0.0, presence_penalty:float=0.0,
               seed:int|None=None, thinking_token_budget:int|None=None, in_thinking:bool=False, msg_cut:int|None=None):
    self.ids, self.disconnected, self.max_tokens, self.temperature, self.log_prefix = ids, disconnected, max_tokens, temperature, log_prefix
    self.top_p, self.top_k, self.min_p, self.presence_penalty, self.seed = top_p, top_k, min_p, presence_penalty, seed
    self.thinking_token_budget, self.in_thinking = thinking_token_budget, in_thinking
    self.msg_cut = msg_cut
    self.finish_reason = "stop"
    self.cached_tokens = 0
    self.error: Exception|None = None
    self.out: queue.Queue[int|None] = queue.Queue()

class SlotState:
  def __init__(self, slot_id:int, snap:typing.Any=None):
    self.slot_id = slot_id
    self.snap = snap
    self.req: Request|None = None
    self.prefilling: bool = False
    self.pos: int = 0
    self.next_tok: int = 0
    self.n_gen: int = 0
    self.decode_t0: float = 0.0
    self.req_t0: float = 0.0
    self.cached_tokens: list[int] = []
    self.snap_tokens: list[int] = []
    self.last_used: float = 0.0
    self.seed: int = 0
    self.rng: typing.Any = None
    self.seen_tokens: set[int] = set()
    self.thinking: bool = False
    self.think_count: int = 0
    self.think_budget: int | None = None

class _PrefillJob:
  def __init__(self, slot:SlotState, req:Request, reusable:int, restore_cp:typing.Any, need_snap_restore:bool,
               cuts:list[int], on_cut:typing.Callable[[int], None]|None, on_taps:typing.Any,
               cur_parent:list[typing.Any], cut_save_dt:list[float], mode_str:str, t_admit0:float, restore_dt:float,
               sched_bins:int=5):
    self.slot = slot
    self.req = req
    self.reusable = reusable
    self.restore_cp = restore_cp
    self.need_snap_restore = need_snap_restore
    self.cuts = cuts
    self.on_cut = on_cut
    self.on_taps = on_taps
    self.cur_parent = cur_parent
    self.cut_save_dt = cut_save_dt
    self.mode_str = mode_str
    self.t_admit0 = t_admit0
    self.restore_dt = restore_dt
    self.sp: int = reusable
    self.pf_dt: float = 0.0
    self.stall_slot_s: float = 0.0
    self.block_wall_s: float = 0.0
    self.uncontested_wall_s: float = 0.0
    self.active_slot_s: list[float] = [0.0] * sched_bins

def _lcp(a:list[int], b:list[int]) -> int:
  n = min(len(a), len(b))
  i = 0
  while i + 64 <= n and a[i:i+64] == b[i:i+64]: i += 64
  while i < n and a[i] == b[i]: i += 1
  return i

class KVBlock:
  def __init__(self, buf:typing.Any, tok_start:int, tok_len:int, refcount:int=1):
    self.buf, self.tok_start, self.tok_len, self.refcount = buf, tok_start, tok_len, refcount

class Checkpoint:
  def __init__(self, tokens:list[int], swa_buf:typing.Any, blocks:list[KVBlock], last_used:float,
               dflash_buf:typing.Any=None, dflash_span:tuple[int, int]=(0, 0)):
    self.tokens, self.swa_buf, self.blocks, self.last_used = tokens, swa_buf, blocks, last_used
    self.dflash_buf, self.dflash_span = dflash_buf, dflash_span
    self.hits: int = 0

class PrefixCachePool:
  def __init__(self, model:Transformer, max_bytes:int, drafter:typing.Any=None):
    self.model = model
    self.drafter = drafter
    self.max_bytes = max_bytes
    self.checkpoints: list[Checkpoint] = []
    self.free_swa: list[typing.Any] = []
    self.free_kv: list[typing.Any] = []
    self.free_df: list[typing.Any] = []
    self.alloc_bytes: int = 0
    self.recent_prompts: collections.deque[list[int]] = collections.deque(maxlen=32)

  def _evict_one(self, protected:set[int]) -> bool:
    cand: tuple[float, int] | None = None
    for idx, cp in enumerate(self.checkpoints):
      if id(cp) in protected: continue
      if cand is None or cp.last_used < cand[0]: cand = (cp.last_used, idx)
    if cand is None: return False
    cp = self.checkpoints.pop(cand[1])
    self.free_swa.append(cp.swa_buf)
    if cp.dflash_buf is not None: self.free_df.append(cp.dflash_buf)
    for b in cp.blocks:
      b.refcount -= 1
      if b.refcount <= 0: self.free_kv.append(b.buf)
    return True

  def _acquire_df(self, protected:set[int]) -> typing.Any:
    if self.drafter is None: return None
    df_bytes = self.drafter.ckpt_ring_bytes
    while not self.free_df and self.alloc_bytes + df_bytes > self.max_bytes:
      if not self._evict_one(protected): break
    if self.free_df: return self.free_df.pop()
    if self.alloc_bytes + df_bytes > self.max_bytes: return None
    buf = self.drafter.alloc_ring_ckpt()
    self.alloc_bytes += df_bytes
    return buf

  def _acquire_swa(self, protected:set[int]) -> typing.Any:
    swa_bytes = self.model.swa_ckpt_bytes
    while not self.free_swa and self.alloc_bytes + swa_bytes > self.max_bytes:
      if not self._evict_one(protected): break
    if self.free_swa: return self.free_swa.pop()
    if self.alloc_bytes + swa_bytes > self.max_bytes: return None
    buf = self.model.alloc_swa_checkpoint()
    self.alloc_bytes += swa_bytes
    return buf

  def _acquire_kv(self, protected:set[int]) -> typing.Any:
    kv_bytes = self.model.full_kv_block_bytes
    while not self.free_kv and self.alloc_bytes + kv_bytes > self.max_bytes:
      if not self._evict_one(protected): break
    if self.free_kv: return self.free_kv.pop()
    if self.alloc_bytes + kv_bytes > self.max_bytes: return None
    buf = self.model.alloc_full_kv_block()
    self.alloc_bytes += kv_bytes
    return buf

  def lookup(self, ids:list[int]) -> Checkpoint|None:
    L = len(ids)
    best: Checkpoint|None = None
    best_len = 0
    for cp in self.checkpoints:
      cl = len(cp.tokens)
      if best_len < cl <= L - 1 and ids[:cl] == cp.tokens:
        best, best_len = cp, cl
    return best

  def touch(self, cp:Checkpoint) -> None:
    cp.last_used = time.perf_counter()
    cp.hits += 1

  def save(self, slot_id:int, tokens:list[int], parent_cp:Checkpoint|None=None) -> Checkpoint|None:
    L = len(tokens)
    if L <= 0 or self.max_bytes <= 0: return None
    for cp in self.checkpoints:
      if len(cp.tokens) == L and cp.tokens == tokens:
        self.touch(cp)
        return cp
    blk_toks = self.model.kv_block_toks
    # Find the longest exact-prefix ancestor checkpoint to share complete 1024-token Full-KV blocks
    anc: Checkpoint|None = None
    anc_full = 0
    for cand in self.checkpoints:
      cl = len(cand.tokens)
      cf = cl // blk_toks
      if cf > anc_full and cl <= L and tokens[:cl] == cand.tokens:
        anc, anc_full = cand, cf
    shared_blocks = anc.blocks[:anc_full] if anc is not None else []
    n_total = (L + blk_toks - 1) // blk_toks if self.model.full_kv_block_bytes > 0 else 0
    n_new = max(0, n_total - anc_full)
    protected: set[int] = {id(anc)} if anc is not None else set()
    if parent_cp is not None and parent_cp in self.checkpoints: protected.add(id(parent_cp))
    swa_buf = self._acquire_swa(protected)
    if swa_buf is None: return None
    new_bufs: list[typing.Any] = []
    for _ in range(n_new):
      b = self._acquire_kv(protected)
      if b is None:
        self.free_swa.append(swa_buf)
        self.free_kv.extend(new_bufs)
        return None
      new_bufs.append(b)
    new_blocks: list[KVBlock] = []
    to_copy: list[tuple[int, int, typing.Any]] = []
    for i, b in enumerate(new_bufs):
      bi = anc_full + i
      ts = bi * blk_toks
      tl = min(blk_toks, L - ts)
      new_blocks.append(KVBlock(b, ts, tl, refcount=1))
      to_copy.append((ts, tl, b))
    self.model.save_checkpoint(slot_id, swa_buf, to_copy, swa_pos=L)
    df_buf, df_span = None, (0, 0)
    lag = getattr(self.drafter, "end_of_prompt_ring_lag", 0) if self.drafter is not None else 0
    if self.drafter is not None and self.drafter.ring_end[slot_id] in (L, L - lag) and self.drafter.ring_end[slot_id] > self.drafter.ring_from[slot_id]:
      df_buf = self._acquire_df(protected)
      if df_buf is not None:
        df_span = self.drafter.save_ring_ckpt(slot_id, df_buf)
    for sb in shared_blocks: sb.refcount += 1
    cp = Checkpoint(list(tokens), swa_buf, list(shared_blocks) + new_blocks, time.perf_counter(),
                    dflash_buf=df_buf, dflash_span=df_span)
    self.checkpoints.append(cp)
    return cp

  def restore(self, slot_id:int, cp:Checkpoint, skip_full_toks:int=0) -> None:
    self.model.restore_checkpoint(slot_id, cp.swa_buf, [(b.tok_start, b.tok_len, b.buf) for b in cp.blocks], skip_full_toks=skip_full_toks, swa_pos=len(cp.tokens))
    if self.drafter is not None:
      lag = getattr(self.drafter, "end_of_prompt_ring_lag", 0)
      if cp.dflash_buf is not None and cp.dflash_span[1] in (len(cp.tokens), len(cp.tokens) - lag) and cp.dflash_span[1] > cp.dflash_span[0]:
        self.drafter.restore_ring_ckpt(slot_id, cp.dflash_buf, cp.dflash_span[0], cp.dflash_span[1])
      else:
        self.drafter.reset_slot(slot_id)
    self.touch(cp)

  def compute_cut_points(self, ids:list[int], reusable:int, pending_ids:list[list[int]],
                         extra_cuts:list[int]|None=None) -> list[int]:
    L = len(ids)
    if L - reusable < 128: return []
    max_save_len = int(getenv("PREFIX_CACHE_MAX_SAVE_LEN", 65536 if getattr(self.model, "_amd_batched", False) else 16384))
    lcps: set[int] = set()
    for other in (*self.recent_prompts, *pending_ids):
      if other is ids: continue
      l = _lcp(ids, other)
      if reusable + 64 <= l < L - 1: lcps.add(l)
    for ec in (extra_cuts or ()):
      if reusable + 64 <= ec < L - 1 and ec <= max_save_len: lcps.add(ec)
    chosen: list[int] = []
    for l in sorted(lcps, reverse=True):
      if all(abs(l - c) >= 64 for c in chosen):
        chosen.append(l)
        if len(chosen) >= 2: break
    if not chosen and reusable == 0 and 1024 <= L < max_save_len:
      cold_cuts = (2048, 4096) if (getenv("CUDA_PREFILL_CHUNK", 1024) >= 2048 and L >= 2112) else (1024, 2048, 4096)
      for c in cold_cuts:
        if c < L - 64: chosen.append(c)
    return sorted(chosen)

  def record_prompt(self, ids:list[int]) -> None:
    if not self.recent_prompts or self.recent_prompts[-1] != ids:
      self.recent_prompts.append(list(ids))

  def stats(self) -> tuple[int, int]:
    return len(self.checkpoints), self.alloc_bytes

  def warmup(self) -> None:
    if self.max_bytes <= 0: return
    self.model._ensure_snap_desc()
    if self.model.swa_ckpt_bytes <= 0: return
    protected: set[int] = set()
    swa = self._acquire_swa(protected)
    kv = self._acquire_kv(protected) if self.model.full_kv_block_bytes > 0 else None
    df = self._acquire_df(protected) if self.drafter is not None else None
    if swa is not None:
      self.model.save_checkpoint(0, swa, [(0, 1, kv)] if kv is not None else [], swa_pos=1)
      self.free_swa.append(swa)
    if kv is not None: self.free_kv.append(kv)
    if df is not None: self.free_df.append(df)

class Handler(VizHandler):
  server: LLMServer
  def log_request(self, code='-', size='-'): pass
  def do_GET(self):
    if self.path == "/v1/models": self.send_data(json.dumps({"object":"list","data":[{"id":self.server.model_name,"object":"model"}]}).encode())
    elif self.path == "/health": self.send_data(json.dumps({"status":"ok"}).encode())
    elif self.path == "/metrics": self.send_data(self.server.render_metrics().encode(), content_type="text/plain; version=0.0.4")
    elif self.path.startswith("/assets/"): super().do_GET()
    else: self.send_data((pathlib.Path(__file__).parent / "chat.html").read_bytes(), content_type="text/html")
  def run_model(self, req:Request, model_name:str, include_usage:bool=False, reasoning:bool=False, continuous_usage:bool=False):
    tok = self.server.tok
    prompt_tokens = len(req.ids)
    tmpl = {"id":f"chatcmpl-{uuid.uuid4().hex[:24]}", "object":"chat.completion.chunk", "created":int(time.time()), "model":model_name}
    out: list[int] = []
    def usage():
      return {"prompt_tokens": prompt_tokens, "completion_tokens": len(out), "total_tokens": prompt_tokens + len(out),
              "prompt_tokens_details": {"cached_tokens": req.cached_tokens}}
    def chunk(d:dict, finish_reason:str|None=None):
      ret = {"choices": [{"index":0, "delta":d, "finish_reason":finish_reason}], **tmpl}
      if continuous_usage: ret["usage"] = usage()
      return ret
    dec = tok.stream_decoder()
    is_inkling = self.server.is_inkling
    router: StreamRouter | InklingStreamRouter = InklingStreamRouter() if is_inkling else StreamRouter(tok._special_tokens, reasoning)
    self.server.waiting.put(req)
    yield chunk({"role":"assistant", "content":""})
    while (next_id := req.out.get()) is not None:
      out.append(next_id)
      for field, delta in router.route(dec(next_id)): yield chunk({field:delta})
    if req.error is not None:
      yield {"error":{"message":f"{type(req.error).__name__}: {req.error}", "type":"server_error", "code":"generation_failed"}}
      return
    finish_reason = req.finish_reason
    for field, delta in router.route(dec(), final=True): yield chunk({field:delta})
    tool_calls: list[dict] = []
    if isinstance(router, InklingStreamRouter):
      for name, args in router.tool_calls:
        tool_calls.append({"index":len(tool_calls), "id":f"call_{uuid.uuid4().hex[:24]}", "type":"function",
                           "function":{"name":name, "arguments":args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}})
    else:
      for m in re.finditer(router.call, router.buf, re.DOTALL):
        if (parsed := parse_tool_call(m.group(1))) is None:
          stderr_log(f"{colored('failed to parse tool call', 'red')}: {m.group(1)[:200]}\n")
          yield chunk({"content":m.group(0)})  # don't silently drop output the client can't use
        else:
          name, args = parsed
          tool_calls.append({"index":len(tool_calls), "id":f"call_{uuid.uuid4().hex[:24]}", "type":"function",
                             "function":{"name":name, "arguments":args if isinstance(args, str) else json.dumps(args)}})
    if tool_calls:
      yield chunk({"tool_calls":tool_calls})
      if finish_reason == "stop": finish_reason = "tool_calls"
    yield chunk({}, finish_reason)
    if include_usage: yield {"choices": [], "usage": usage(), **tmpl}
  def do_POST(self):
    request_st = time.perf_counter()
    log_prefix = f"{self.path}  {colored('--', 'BLACK')}  "
    raw_body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
    body: dict[str, typing.Any] = json.loads(raw_body.decode("utf-8"))
    if DEBUG >= 1: print(json.dumps(body, indent=2))
    if self.path == "/v1/chat/completions":
      # render and tokenize
      normalize_messages(body["messages"], is_inkling=self.server.is_inkling)
      ct_kwargs = body.get("chat_template_kwargs") or {}
      preserve_thinking = ct_kwargs.get("preserve_thinking", True)
      render_kw: dict[str, typing.Any] = dict(messages=body["messages"], tools=body.get("tools"),
                                              add_generation_prompt=True, preserve_thinking=preserve_thinking)
      effort = body.get("reasoning_effort") if body.get("reasoning_effort") is not None else ct_kwargs.get("reasoning_effort", self.server.default_reasoning_effort)
      enable_thinking = ct_kwargs.get("enable_thinking")
      if enable_thinking is False or effort == "none":
        render_kw["enable_thinking"] = False
      else:
        if enable_thinking is True: render_kw["enable_thinking"] = True
        if effort is not None:
          if getattr(self.server.model, "_is_qwen35", False) and effort == "high": effort = "xhigh"
          render_kw["reasoning_effort"] = effort
      rendered = self.server.template.render(**render_kw)
      ids: list[int] = self.server.tok.encode(rendered)
      log_prefix += f"prep:{(time.perf_counter()-request_st)*1e3:5.0f} ms  {colored('--', 'BLACK')}  "
      if len(ids) == 0 or len(ids) >= self.server.model.max_context:
        stderr_log(log_prefix + f"{colored('context length exceeded', 'red')}  in:{len(ids):5d}  max:{self.server.model.max_context:5d}\n")
        return self.send_data(json.dumps({"error":{"message":f"prompt has {len(ids)} tokens, but the model context is "
          f"{self.server.model.max_context}", "type":"invalid_request_error", "param":"messages", "code":"context_length_exceeded"}}).encode(),
          status_code=400)

      # reply
      max_tokens = body.get("max_completion_tokens") or body.get("max_tokens")
      temp = float(body["temperature"]) if body.get("temperature") is not None else self.server.default_temperature
      top_p = float(body["top_p"]) if body.get("top_p") is not None else self.server.default_top_p
      top_k = int(body["top_k"]) if body.get("top_k") is not None else self.server.default_top_k
      min_p = float(body["min_p"]) if body.get("min_p") is not None else self.server.default_min_p
      presence_penalty = float(body["presence_penalty"]) if body.get("presence_penalty") is not None else self.server.default_presence_penalty
      seed = int(body["seed"]) if body.get("seed") is not None else None
      if "thinking_token_budget" in body:
        raw_b = body["thinking_token_budget"]
        thinking_budget = int(raw_b) if (raw_b is not None and int(raw_b) > 0) else None
      else:
        thinking_budget = self.server.default_thinking_token_budget
      in_thinking = rendered.rstrip().endswith(tuple(f[0] for f in StreamRouter.FORMATS))
      msg_cut: int | None = None
      if (len(body["messages"]) >= 2 and body["messages"][-1].get("role") == "user"
          and self.server.prefix_cache_gb > 0 and len(ids) >= 1024):
        try:
          p_kw = {k: v for k, v in render_kw.items() if k != "messages"}
          p_kw["messages"] = body["messages"][:-1] + [{"role": "user", "content": ""}]
          p_ids = self.server.tok.encode(self.server.template.render(**p_kw))
          c_lcp = _lcp(ids, p_ids)
          if 512 <= c_lcp < len(ids) - 1:
            msg_cut = c_lcp
        except Exception:
          pass
      req = Request(ids, functools.partial(disconnected, self.connection), max_tokens=max_tokens, temperature=temp,
                    log_prefix=log_prefix, top_p=top_p, top_k=top_k, min_p=min_p, presence_penalty=presence_penalty,
                    seed=seed, thinking_token_budget=thinking_budget, in_thinking=in_thinking, msg_cut=msg_cut)
      stream_options = body.get("stream_options", {})
      include_usage = not body.get("stream") or stream_options.get("include_usage", False)
      continuous_usage = include_usage and stream_options.get("continuous_usage_stats", False)
      chunks = self.run_model(req, body["model"], include_usage, continuous_usage=continuous_usage, reasoning=in_thinking)
      if body.get("stream"): self.stream_json(chunks)
      else:
        out, reasoning, tool_calls, finish_reason = [], [], [], "stop"
        for c in chunks:
          if "error" in c: return self.send_data(json.dumps(c).encode(), status_code=500)
          if not c["choices"]: continue
          choice = c["choices"][0]
          if (delta := choice.get("delta", {})):
            if delta.get("content"): out.append(delta["content"])
            if delta.get("reasoning_content"): reasoning.append(delta["reasoning_content"])
            tool_calls += [{k:v for k, v in tc.items() if k != "index"} for tc in delta.get("tool_calls", [])]
          if choice.get("finish_reason"): finish_reason = choice["finish_reason"]
        message: dict[str, typing.Any] = {"role":"assistant", "content":"".join(out) or None}
        if reasoning: message["reasoning_content"] = "".join(reasoning)
        if tool_calls: message["tool_calls"] = tool_calls
        try:
          self.send_data(json.dumps({**c, "object":"chat.completion",
            "choices":[{"index":0, "message":message, "finish_reason":finish_reason}]}).encode())
        except (BrokenPipeError, ConnectionResetError): pass
    else:
      raise RuntimeError(f"unhandled path {self.path}")

class LLMServer(socketserver.ThreadingMixIn, TCPServerWithReuse):
  daemon_threads = True
  def __init__(self, server_address:tuple, model:Transformer, model_name:str, tok:SimpleTokenizer, template:typing.Any,
               default_temperature:float|None=None, prefix_cache_gb:float|None=None, drafter:typing.Any=None,
               default_top_p:float=1.0, default_top_k:int=0, default_min_p:float=0.0, default_presence_penalty:float=0.0,
               default_reasoning_effort:str|None=None, default_thinking_token_budget:int|None=None):
    self.model, self.model_name, self.tok, self.template, self.drafter = model, model_name, tok, template, drafter
    self.is_inkling = ("<|content_thinking|>" in tok._special_tokens and "<|message_model|>" in tok._special_tokens)
    self.default_temperature = float(default_temperature) if default_temperature is not None else (1.0 if self.is_inkling else 0.0)
    self.default_top_p = float(default_top_p)
    self.default_top_k = int(default_top_k)
    self.default_min_p = float(default_min_p)
    self.default_presence_penalty = float(default_presence_penalty)
    self.default_reasoning_effort = default_reasoning_effort
    self.default_thinking_token_budget = int(default_thinking_token_budget) if (default_thinking_token_budget is not None and int(default_thinking_token_budget) > 0) else None
    self.prefix_cache_gb = float(prefix_cache_gb) if prefix_cache_gb is not None else float(os.environ.get("PREFIX_CACHE_GB", "4.0"))
    self.waiting: queue.Queue[Request|None] = queue.Queue()
    self._metrics_lock = threading.Lock()
    self._m_prompt_tokens = 0
    self._m_cached_tokens = 0
    self._m_prompt_seconds = 0.0
    self._m_gen_tokens = 0
    self._m_decode_seconds = 0.0
    self._m_n_tokens_max = 0
    self._m_prefill_calls = 0
    self._m_decode_steps = 0
    self._m_decode_slot_steps = 0
    self._m_spec_accepted = 0
    self._m_spec_steps = 0
    self._m_processing = 0
    self._m_prefix_cache_states = 0
    self._m_prefix_cache_bytes = 0
    self._m_prefix_cache_hits = 0
    self._m_prefix_cache_live_hits = 0
    self._m_prefix_cache_misses = 0
    self._sched_bins = max(5, int(getattr(model, "max_batch", 1)) + 1)
    self._m_sched_active_slot_s = [0.0] * self._sched_bins
    self._m_sched_prefill_stall_slot_s = 0.0
    self._m_sched_prefill_block_wall_s = 0.0
    self._m_sched_prefill_uncontested_wall_s = 0.0
    self._m_sched_prefill_restore_s = 0.0
    self._m_sched_prefill_save_s = 0.0
    self._m_sched_prefill_small_s = 0.0
    self._m_sched_prefill_small_calls = 0
    self._m_sched_prefill_large_s = 0.0
    self._m_sched_prefill_large_calls = 0
    self._m_sched_dec_wall_s = [0.0] * self._sched_bins
    self._m_sched_dec_steps = [0] * self._sched_bins
    self._m_sched_dec_accepted = [0] * self._sched_bins
    self._m_sched_idle_gap_slot_s = 0.0
    super().__init__(server_address, Handler)

  def render_metrics(self) -> str:
    with self._metrics_lock:
      pt, ct, ps = self._m_prompt_tokens, self._m_cached_tokens, self._m_prompt_seconds
      gt, ds, mx = self._m_gen_tokens, self._m_decode_seconds, self._m_n_tokens_max
      pc, dst, dss, proc = self._m_prefill_calls, self._m_decode_steps, self._m_decode_slot_steps, self._m_processing
      sa, ss = self._m_spec_accepted, self._m_spec_steps
      pcs, pcb, pch, pclh, pcm = (self._m_prefix_cache_states, self._m_prefix_cache_bytes,
                                  self._m_prefix_cache_hits, self._m_prefix_cache_live_hits, self._m_prefix_cache_misses)
      s_act = list(self._m_sched_active_slot_s)
      s_pf_stall, s_pf_blk, s_pf_unc = (self._m_sched_prefill_stall_slot_s, self._m_sched_prefill_block_wall_s,
                                        self._m_sched_prefill_uncontested_wall_s)
      s_pf_rest, s_pf_save = self._m_sched_prefill_restore_s, self._m_sched_prefill_save_s
      s_pf_sm_s, s_pf_sm_c = self._m_sched_prefill_small_s, self._m_sched_prefill_small_calls
      s_pf_lg_s, s_pf_lg_c = self._m_sched_prefill_large_s, self._m_sched_prefill_large_calls
      s_dec_w, s_dec_st, s_dec_ac = list(self._m_sched_dec_wall_s), list(self._m_sched_dec_steps), list(self._m_sched_dec_accepted)
      s_idle_gap = self._m_sched_idle_gap_slot_s
    wt = self.waiting.qsize()
    lines = [
      f"tinygrad:prompt_tokens_total {pt}",
      f"tinygrad:prompt_tokens_cached_total {ct}",
      f"tinygrad:prompt_seconds_total {ps:.6f}",
      f"tinygrad:generation_tokens_total {gt}",
      f"tinygrad:request_decode_seconds_sum {ds:.6f}",
      f"tinygrad:n_tokens_max {mx}",
      f"tinygrad:prefill_calls_total {pc}",
      f"tinygrad:decode_steps_total {dst}",
      f"tinygrad:decode_slot_steps_total {dss}",
      f"tinygrad:spec_accepted_tokens_total {sa}",
      f"tinygrad:spec_draft_steps_total {ss}",
      f"tinygrad:requests_processing {proc}",
      f"tinygrad:requests_waiting {wt}",
      f"tinygrad:prefix_cache_states {pcs}",
      f"tinygrad:prefix_cache_bytes {pcb}",
      f"tinygrad:prefix_cache_hits_total {pch}",
      f"tinygrad:prefix_cache_live_hits_total {pclh}",
      f"tinygrad:prefix_cache_misses_total {pcm}",
      *[f"tinygrad:sched_active_slot_seconds_{bi} {s_act[bi]:.6f}" for bi in range(len(s_act))],
      f"tinygrad:sched_prefill_stall_slot_seconds {s_pf_stall:.6f}",
      f"tinygrad:sched_prefill_block_wall_seconds {s_pf_blk:.6f}",
      f"tinygrad:sched_prefill_uncontested_wall_seconds {s_pf_unc:.6f}",
      f"tinygrad:sched_prefill_restore_seconds {s_pf_rest:.6f}",
      f"tinygrad:sched_prefill_save_seconds {s_pf_save:.6f}",
      f"tinygrad:sched_prefill_small_seconds {s_pf_sm_s:.6f}",
      f"tinygrad:sched_prefill_small_calls {s_pf_sm_c}",
      f"tinygrad:sched_prefill_large_seconds {s_pf_lg_s:.6f}",
      f"tinygrad:sched_prefill_large_calls {s_pf_lg_c}",
      *[f"tinygrad:sched_dec_wall_seconds_{bi} {s_dec_w[bi]:.6f}" for bi in range(1, len(s_dec_w))],
      *[f"tinygrad:sched_dec_steps_{bi} {s_dec_st[bi]}" for bi in range(1, len(s_dec_st))],
      *[f"tinygrad:sched_dec_accepted_{bi} {s_dec_ac[bi]}" for bi in range(1, len(s_dec_ac))],
      f"tinygrad:sched_idle_gap_slot_seconds {s_idle_gap:.6f}",
      f"llamacpp:prompt_tokens_total {pt}",
      f"llamacpp:prompt_tokens_cached_total {ct}",
      f"llamacpp:prompt_seconds_total {ps:.6f}",
      f"llamacpp:tokens_predicted_total {gt}",
      f"llamacpp:tokens_predicted_seconds_total {ds:.6f}",
      f"llamacpp:n_tokens_max {mx}",
      f"llamacpp:requests_processing {proc}",
      f"llamacpp:requests_deferred {wt}",
    ]
    return "\n".join(lines) + "\n"

  def _pick_slot_and_cache(self, slots:list[SlotState], pool:PrefixCachePool|None, ids:list[int]) -> tuple[SlotState, int, Checkpoint|None, bool]:
    L = len(ids)
    idle = [s for s in slots if s.req is None and not s.prefilling]
    assert idle
    # 1. Check live idle slots for exact continuation (0 ms restore!)
    best_live: tuple[int, float, SlotState] | None = None
    for s in idle:
      cl = len(s.cached_tokens)
      if 0 < cl <= L - 1 and ids[:cl] == s.cached_tokens:
        key = (cl, -s.last_used)
        if best_live is None or key > (best_live[0], best_live[1]): best_live = (cl, -s.last_used, s)
    if pool is not None:
      pool_cp = pool.lookup(ids)
      pool_len = len(pool_cp.tokens) if pool_cp is not None else 0
      if best_live is not None and best_live[0] >= pool_len:
        return best_live[2], best_live[0], None, False
      lru_slot = min(idle, key=lambda s: s.last_used)
      if pool_cp is not None:
        # Prefer an idle slot that already shares prefix tokens in-place to minimize Full-KV copy
        best_restore = max(idle, key=lambda s: (_lcp(s.cached_tokens, pool_cp.tokens) // self.model.kv_block_toks, -s.last_used))
        return best_restore, pool_len, pool_cp, False
      return lru_slot, 0, None, False
    # Legacy Stage 3C fallback when pool is disabled (prefix_cache_gb <= 0)
    best: tuple[int, float, SlotState, bool] | None = None
    for s in idle:
      reusable, need_restore = 0, False
      cl = len(s.cached_tokens)
      if 0 < cl <= L - 1 and ids[:cl] == s.cached_tokens:
        reusable, need_restore = cl, False
      else:
        sl = len(s.snap_tokens)
        if 0 < sl <= L - 1 and ids[:sl] == s.snap_tokens:
          reusable, need_restore = sl, True
      key = (reusable, -s.last_used)
      if best is None or key > (best[0], best[1]): best = (reusable, -s.last_used, s, need_restore)
    assert best is not None
    return best[2], best[0], None, best[3]

  def _finish_slot(self, s:SlotState, reason:str|None=None, finished:bool=True) -> None:
    req = s.req
    if req is None: return
    if reason is not None: req.finish_reason = reason
    et = time.perf_counter()
    dec_dt = (et - s.decode_t0) if s.decode_t0 > 0.0 else 0.0
    with self._metrics_lock:
      self._m_gen_tokens += s.n_gen
      self._m_decode_seconds += dec_dt
      self._m_n_tokens_max = max(self._m_n_tokens_max, s.pos)
      self._m_processing = max(0, self._m_processing - 1)
    total = f"total:{et - s.req_t0:6.2f}s"
    stderr_log(f"[slot {s.slot_id}] gen:{s.n_gen/dec_dt if s.n_gen > 1 and dec_dt > 0 else 0:5.1f} tok/s  {colored('--', 'BLACK')}  "
               f"out:{s.n_gen:5d}  {colored('--', 'BLACK')}  {colored(total, 'red') if not finished else total}\n")
    req.out.put(None)
    s.req = None
    s.last_used = et

  def _serve_batched_loop(self, pool:PrefixCachePool|None=None):
    if pool is None and self.prefix_cache_gb > 0:
      pool = PrefixCachePool(self.model, int(self.prefix_cache_gb * (1024 ** 3)), drafter=self.drafter)
      pool.warmup()
    slots = [SlotState(i, snap=None if pool is not None else self.model.alloc_slot_snapshot()) for i in range(self.model.max_batch)]
    pending: collections.deque[Request] = collections.deque()
    shutdown = False
    seed_seq = 0
    eos_ids = {t for t in (self.tok.eos_id, self.tok.eot_id, self.tok.eom_id) if t is not None}
    amd_batched = bool(getattr(self.model, "_amd_batched", False))
    think_start_id = self.tok._special_tokens.get("<think>")
    think_end_id = self.tok._special_tokens.get("</think>")
    max_save_len = int(getenv("PREFIX_CACHE_MAX_SAVE_LEN", 65536 if amd_batched else 16384))
    def _slot_sampler(st:SlotState, rq:Request) -> dict:
      return {"temperature": rq.temperature, "top_k": rq.top_k, "top_p": rq.top_p, "min_p": rq.min_p,
              "presence_penalty": rq.presence_penalty, "seen_tokens": st.seen_tokens, "rng": st.rng}
    def _apply_think_budget(st:SlotState, tok_id:int) -> int:
      if st.thinking and st.think_budget is not None and st.think_count >= st.think_budget and think_end_id is not None:
        st.thinking = False
        tok_id = int(think_end_id)
      else:
        if think_start_id is not None and tok_id == think_start_id: st.thinking = True
        elif think_end_id is not None and tok_id == think_end_id: st.thinking = False
        elif st.thinking: st.think_count += 1
      st.seen_tokens.add(tok_id)
      return tok_id
    interleave_en = bool(getenv("SERVE_INTERLEAVE_PREFILL", 1))
    interleave_chunk = max(256, int(getenv("SERVE_INTERLEAVE_CHUNK", 2048)))
    interleave_dec_steps = max(1, int(getenv("SERVE_INTERLEAVE_DECODE_STEPS", 1)))
    pf_job: _PrefillJob | None = None
    pf_dec_budget = 0

    def _abort_pf_job(job:_PrefillJob, err:Exception|None=None) -> None:
      s_j = job.slot
      s_j.prefilling = False
      s_j.cached_tokens, s_j.snap_tokens, s_j.pos = [], [], 0
      if self.drafter is not None: self.drafter.reset_slot(s_j.slot_id)
      if err is not None: job.req.error = err
      job.req.out.put(None)

    while not shutdown:
      active = [s for s in slots if s.req is not None and not s.prefilling]
      # 1. Drain waiting queue into pending so concurrent arrivals can share exact LCP cuts on pass 1
      if not active and pf_job is None and not pending:
        req_in = self.waiting.get()
        if req_in is None: shutdown = True
        else: pending.append(req_in)
      while not shutdown:
        try: req_in = self.waiting.get_nowait()
        except queue.Empty: break
        if req_in is None: shutdown = True
        else: pending.append(req_in)
      if shutdown:
        if pf_job is not None:
          _abort_pf_job(pf_job)
          pf_job = None
        for s in active: self._finish_slot(s, reason="stop", finished=False)
        break

      # Admit pending requests into idle slots and/or advance chunked prefill job
      while (pf_job is not None and (not active or pf_dec_budget <= 0)) or (pf_job is None and len(active) < len(slots) and pending):
        if pf_job is None:
          req = pending.popleft()
          if req.disconnected():
            stderr_log(req.log_prefix + f"{colored('cancelled while queued', 'red')}\n")
            req.out.put(None)
            continue
          # Drain any new arrivals that landed while the previous slot prefilled
          while not shutdown:
            try: req_in = self.waiting.get_nowait()
            except queue.Empty: break
            if req_in is None: shutdown = True
            else: pending.append(req_in)
          s, reusable, restore_cp, need_snap_restore = self._pick_slot_and_cache(slots, pool, req.ids)
          req.cached_tokens = reusable
          L = len(req.ids)
          s.req_t0 = time.perf_counter()
          t_admit0 = s.req_t0
          restore_dt = 0.0
          seed_seq += 1
          s.seed = (seed_seq * 0x9E3779B97F4A7C15) & 0xffffffffffffffff
          s.rng = np.random.default_rng(req.seed) if req.seed is not None else None
          s.seen_tokens = set()
          s.thinking = bool(req.in_thinking)
          s.think_count = 0
          s.think_budget = int(req.thinking_token_budget) if (req.thinking_token_budget is not None and int(req.thinking_token_budget) >= 0) else None
          cuts: list[int] = []
          mode_str = "cold"
          on_taps = None
          on_cut_fn: typing.Callable[[int], None] | None = None
          cur_parent: list[Checkpoint|None] = [restore_cp]
          cut_save_dt: list[float] = [0.0]
          s.prefilling = True
          try:
            if pool is not None:
              if restore_cp is not None:
                skip_full = min(_lcp(s.cached_tokens, restore_cp.tokens), len(restore_cp.tokens))
                t_r0 = time.perf_counter()
                pool.restore(s.slot_id, restore_cp, skip_full_toks=skip_full)
                restore_dt += time.perf_counter() - t_r0
                mode_str = f"pool@{reusable}"
              elif reusable > 0:
                mode_str = "live"
              if self.drafter is not None:
                if (reusable > 0 and reusable < L and getattr(self.drafter, "end_of_prompt_ring_lag", 0) == 1
                    and self.drafter.ring_end[s.slot_id] == reusable - 1):
                  self.drafter.ingest_pending_last_h(s.slot_id, reusable - 1, req.ids[reusable])
                if reusable == 0 or self.drafter.ring_end[s.slot_id] != reusable:
                  self.drafter.reset_slot(s.slot_id)
              cuts = pool.compute_cut_points(req.ids, reusable, [p.ids for p in pending],
                                             extra_cuts=[req.msg_cut] if req.msg_cut is not None else None)
              if self.drafter is not None:
                on_taps = self.drafter.make_prefill_on_taps(s.slot_id, req.ids, cut_points=cuts)
              def _on_cut(cut_pos:int, _s=s, _req=req, _cp=cur_parent, _csdt=cut_save_dt, _L=L) -> None:
                t_sv0 = time.perf_counter()
                saved = pool.save(_s.slot_id, _req.ids[:cut_pos], parent_cp=_cp[0])
                _csdt[0] += time.perf_counter() - t_sv0
                if saved is not None: _cp[0] = saved
                if (self.drafter is not None and getattr(self.drafter, "end_of_prompt_ring_lag", 0) == 1
                    and cut_pos < _L and self.drafter.ring_end[_s.slot_id] == cut_pos - 1):
                  self.drafter.ingest_pending_last_h(_s.slot_id, cut_pos - 1, _req.ids[cut_pos])
              on_cut_fn = _on_cut
            else:
              if need_snap_restore and s.snap is not None:
                t_r0 = time.perf_counter()
                self.model.restore_slot(s.slot_id, s.snap)
                restore_dt += time.perf_counter() - t_r0
                mode_str = "snap"
              elif reusable > 0:
                mode_str = "live"
              if self.drafter is not None:
                if (not need_snap_restore and reusable > 0 and reusable < L and getattr(self.drafter, "end_of_prompt_ring_lag", 0) == 1
                    and self.drafter.ring_end[s.slot_id] == reusable - 1):
                  self.drafter.ingest_pending_last_h(s.slot_id, reusable - 1, req.ids[reusable])
                if need_snap_restore or reusable == 0 or self.drafter.ring_end[s.slot_id] != reusable:
                  self.drafter.reset_slot(s.slot_id)
                on_taps = self.drafter.make_prefill_on_taps(s.slot_id, req.ids)
          except Exception as e:
            traceback.print_exc()
            s.prefilling = False
            s.cached_tokens, s.snap_tokens, s.pos = [], [], 0
            if self.drafter is not None: self.drafter.reset_slot(s.slot_id)
            req.error = e
            req.out.put(None)
            continue
          pf_job = _PrefillJob(s, req, reusable, restore_cp, need_snap_restore, cuts, on_cut_fn, on_taps,
                               cur_parent, cut_save_dt, mode_str, t_admit0, restore_dt, sched_bins=self._sched_bins)
          n_act_r = len(active)
          pf_job.active_slot_s[min(n_act_r, self._sched_bins - 1)] += restore_dt
          if n_act_r > 0:
            pf_job.stall_slot_s += restore_dt * n_act_r
            pf_job.block_wall_s += restore_dt
          else:
            pf_job.uncontested_wall_s += restore_dt

        assert pf_job is not None
        s, req = pf_job.slot, pf_job.req
        if req.disconnected():
          stderr_log(req.log_prefix + f"{colored('cancelled during prefill', 'red')}\n")
          _abort_pf_job(pf_job)
          pf_job = None
          continue
        L = len(req.ids)
        rem_tot = L - pf_job.sp
        if (not active) or (not interleave_en) or (rem_tot <= interleave_chunk + 64):
          step_end = L
        else:
          step_end = pf_job.sp + interleave_chunk
        first_emitted = False
        save_dt = 0.0
        try:
          t_pf0 = time.perf_counter()
          pf_kw = {"sampler": _slot_sampler(s, req)} if amd_batched else {}
          first_tok = self.model.prefill_slot(req.ids, pf_job.sp, s.slot_id, temperature=req.temperature,
                                              cut_points=pf_job.cuts if pool is not None else None,
                                              on_cut=pf_job.on_cut if pool is not None else None,
                                              on_taps=pf_job.on_taps, seed=s.seed, end_pos=step_end, **pf_kw)
          chunk_dt = time.perf_counter() - t_pf0
          pf_job.pf_dt += chunk_dt
          pf_job.sp = step_end
          n_act_c = len(active)
          pf_job.active_slot_s[min(n_act_c, self._sched_bins - 1)] += chunk_dt
          if n_act_c > 0:
            pf_job.stall_slot_s += chunk_dt * n_act_c
            pf_job.block_wall_s += chunk_dt
          else:
            pf_job.uncontested_wall_s += chunk_dt
          if step_end < L:
            pf_dec_budget = interleave_dec_steps
            break
          s.prefilling = False
          s.cached_tokens = list(req.ids)
          s.pos = L
          if amd_batched: first_tok = _apply_think_budget(s, first_tok)
          if not self.tok.is_end(first_tok):
            req.out.put(first_tok)
            first_emitted = True
          reusable = pf_job.reusable
          uncached = L - reusable
          save_dt += pf_job.cut_save_dt[0]
          t_end_sv0 = time.perf_counter()
          if pool is not None:
            save_end = (L <= max_save_len or bool(pending) or pf_job.restore_cp is not None)
            if save_end and (pf_job.restore_cp is not None or reusable == 0 or uncached >= 128):
              t_sv0 = time.perf_counter()
              pool.save(s.slot_id, req.ids, parent_cp=pf_job.cur_parent[0])
              save_dt += time.perf_counter() - t_sv0
            pool.record_prompt(req.ids)
          elif s.snap is not None:
            t_sv0 = time.perf_counter()
            self.model.snapshot_slot(s.slot_id, s.snap)
            save_dt += time.perf_counter() - t_sv0
            s.snap_tokens = list(req.ids)
          end_sv_dt = time.perf_counter() - t_end_sv0
          pf_job.active_slot_s[min(n_act_c, self._sched_bins - 1)] += end_sv_dt
          if n_act_c > 0:
            pf_job.stall_slot_s += end_sv_dt * n_act_c
            pf_job.block_wall_s += end_sv_dt
          else:
            pf_job.uncontested_wall_s += end_sv_dt
        except Exception as e:
          traceback.print_exc()
          _abort_pf_job(pf_job, err=e)
          pf_job = None
          continue
        pf_dt = pf_job.pf_dt
        with self._metrics_lock:
          self._m_prompt_tokens += uncached
          self._m_cached_tokens += reusable
          self._m_prompt_seconds += pf_dt
          self._m_prefill_calls += 1
          self._m_n_tokens_max = max(self._m_n_tokens_max, L)
          self._m_processing += 1
          for bi in range(self._sched_bins): self._m_sched_active_slot_s[bi] += pf_job.active_slot_s[bi]
          self._m_sched_prefill_stall_slot_s += pf_job.stall_slot_s
          self._m_sched_prefill_block_wall_s += pf_job.block_wall_s
          self._m_sched_prefill_uncontested_wall_s += pf_job.uncontested_wall_s
          self._m_sched_prefill_restore_s += pf_job.restore_dt
          self._m_sched_prefill_save_s += save_dt
          if uncached <= 256:
            self._m_sched_prefill_small_s += pf_dt
            self._m_sched_prefill_small_calls += 1
          else:
            self._m_sched_prefill_large_s += pf_dt
            self._m_sched_prefill_large_calls += 1
          if pool is not None:
            self._m_prefix_cache_states, self._m_prefix_cache_bytes = pool.stats()
          if pf_job.restore_cp is not None or pf_job.need_snap_restore: self._m_prefix_cache_hits += 1
          elif reusable > 0: self._m_prefix_cache_live_hits += 1
          else: self._m_prefix_cache_misses += 1
        cut_info = f" cuts={pf_job.cuts}" if pf_job.cuts else ""
        stderr_log(req.log_prefix + f"[slot {s.slot_id}] in:{colored(f'{reusable:5d}', 'green')} +{uncached:5d}  "
                   f"{colored('--', 'BLACK')}  prefill:{uncached/pf_dt if pf_dt > 0 else 0:5.0f} tok/s ({pf_job.mode_str}{cut_info})\n")
        pf_job = None
        s.req = req
        s.decode_t0 = time.perf_counter()
        if self.tok.is_end(first_tok):
          s.n_gen = 0
          self._finish_slot(s, reason="stop", finished=True)
        elif req.max_tokens is not None and req.max_tokens <= 1:
          if not first_emitted: req.out.put(first_tok)
          s.n_gen = 1
          self._finish_slot(s, reason="length", finished=True)
        elif s.pos >= self.model.max_context - 1:
          if not first_emitted: req.out.put(first_tok)
          s.n_gen = 1
          self._finish_slot(s, reason="length", finished=True)
        else:
          if not first_emitted: req.out.put(first_tok)
          s.next_tok = first_tok
          s.n_gen = 1
          active.append(s)

      if shutdown:
        if pf_job is not None:
          _abort_pf_job(pf_job)
          pf_job = None
        for s in active: self._finish_slot(s, reason="stop", finished=False)
        break

      # 2. Drop disconnected clients before decoding
      still_active: list[SlotState] = []
      for s in active:
        assert s.req is not None
        if s.req.disconnected(): self._finish_slot(s, reason="stop", finished=False)
        else: still_active.append(s)
      active = still_active
      if not active: continue

      # 3. Run ONE batched decode (or DFlash 2 speculative) step across all active slots
      if self.drafter is not None:
        max_emits: list[int] = []
        for s in active:
          assert s.req is not None
          rem_ctx = max(1, self.model.max_context - 1 - s.pos)
          rem_tok = max(1, s.req.max_tokens - s.n_gen) if s.req.max_tokens is not None else rem_ctx
          max_emits.append(min(rem_ctx, rem_tok))
        try:
          t_dec0 = time.perf_counter()
          emitted_list, _, _, n_keeps, _ = self.drafter.speculative_step_slots(
            [s.slot_id for s in active],
            [s.next_tok for s in active],
            [s.pos for s in active],
            [s.req.temperature for s in active if s.req is not None],
            [s.seed for s in active],
            eos_ids=eos_ids,
            max_emits=max_emits,
          )
          step_dt = time.perf_counter() - t_dec0
        except Exception as e:
          traceback.print_exc()
          for s in active:
            if s.req is not None:
              s.req.error = e
              self._finish_slot(s, reason="stop", finished=False)
            s.cached_tokens, s.snap_tokens, s.pos = [], [], 0
            self.drafter.reset_slot(s.slot_id)
          continue
        b_idx = min(len(active), self._sched_bins - 1)
        tot_nk = sum(n_keeps)
        with self._metrics_lock:
          self._m_decode_steps += 1
          self._m_decode_slot_steps += len(active)
          self._m_spec_steps += len(active)
          self._m_spec_accepted += tot_nk
          self._m_sched_active_slot_s[b_idx] += step_dt
          self._m_sched_dec_wall_s[b_idx] += step_dt
          self._m_sched_dec_steps[b_idx] += 1
          self._m_sched_dec_accepted[b_idx] += tot_nk
          if 0 < len(active) < len(slots) and not pending and pf_job is None:
            self._m_sched_idle_gap_slot_s += (len(slots) - len(active)) * step_dt
        if pf_dec_budget > 0: pf_dec_budget -= 1
        for s, em, nk in zip(active, emitted_list, n_keeps):
          assert s.req is not None
          s.cached_tokens.extend([s.next_tok] + em[:-1])
          s.pos += nk
          done = False
          for tok_i, nxt in enumerate(em):
            if self.tok.is_end(nxt):
              self._finish_slot(s, reason="stop", finished=True)
              done = True
              break
            s.req.out.put(nxt)
            s.n_gen += 1
            if s.req.max_tokens is not None and s.n_gen >= s.req.max_tokens:
              self._finish_slot(s, reason="length", finished=True)
              done = True
              break
            if tok_i == len(em) - 1 and s.pos >= self.model.max_context - 1:
              self._finish_slot(s, reason="length", finished=True)
              done = True
              break
            if s.req.disconnected():
              self._finish_slot(s, reason="stop", finished=False)
              done = True
              break
          if not done:
            s.next_tok = em[-1]
        continue

      try:
        t_dec0 = time.perf_counter()
        dec_kw = {"samplers": [_slot_sampler(s, s.req) for s in active if s.req is not None]} if amd_batched else {}
        next_toks = self.model.decode_step_slots(
          [s.slot_id for s in active],
          [s.next_tok for s in active],
          [s.pos for s in active],
          [s.req.temperature for s in active if s.req is not None],
          **dec_kw,
        )
        step_dt = time.perf_counter() - t_dec0
      except Exception as e:
        traceback.print_exc()
        for s in active:
          if s.req is not None:
            s.req.error = e
            self._finish_slot(s, reason="stop", finished=False)
          s.cached_tokens, s.snap_tokens, s.pos = [], [], 0
        continue
      b_idx = min(len(active), self._sched_bins - 1)
      with self._metrics_lock:
        self._m_decode_steps += 1
        self._m_decode_slot_steps += len(active)
        self._m_sched_active_slot_s[b_idx] += step_dt
        self._m_sched_dec_wall_s[b_idx] += step_dt
        self._m_sched_dec_steps[b_idx] += 1
        self._m_sched_dec_accepted[b_idx] += len(active)
        if 0 < len(active) < len(slots) and not pending and pf_job is None:
          self._m_sched_idle_gap_slot_s += (len(slots) - len(active)) * step_dt
      if pf_dec_budget > 0: pf_dec_budget -= 1
      for s, nxt in zip(active, next_toks):
        assert s.req is not None
        if amd_batched: nxt = _apply_think_budget(s, nxt)
        s.cached_tokens.append(s.next_tok)
        s.pos += 1
        if self.tok.is_end(nxt):
          self._finish_slot(s, reason="stop", finished=True)
        elif s.pos >= self.model.max_context - 1:
          s.req.out.put(nxt)
          s.n_gen += 1
          self._finish_slot(s, reason="length", finished=True)
        elif s.req.max_tokens is not None and s.n_gen + 1 >= s.req.max_tokens:
          s.req.out.put(nxt)
          s.n_gen += 1
          self._finish_slot(s, reason="length", finished=True)
        elif s.req.disconnected():
          self._finish_slot(s, reason="stop", finished=False)
        else:
          s.req.out.put(nxt)
          s.next_tok = nxt
          s.n_gen += 1

  def serve_forever(self, poll_interval:float=0.5):
    batched = (getattr(self.model, "_pos_buf", None) is not None or getattr(self.model, "_amd_batched", False)) and (getattr(self.model, "max_batch", 1) > 1 or self.drafter is not None)
    pool: PrefixCachePool | None = None
    if batched and self.prefix_cache_gb > 0:
      pool = PrefixCachePool(self.model, int(self.prefix_cache_gb * (1024 ** 3)), drafter=self.drafter)
      pool.warmup()
    # inference runs on the caller's thread: BEAM with PARALLEL=0 uses SIGALRM, which only works on the main thread
    threading.Thread(target=super().serve_forever, args=(poll_interval,), daemon=True, name="HTTPServer").start()
    if batched:
      self._serve_batched_loop(pool=pool)
      return
    while (req := self.waiting.get()) is not None:
      try:
        if req.disconnected(): stderr_log(req.log_prefix + f"{colored('cancelled while queued', 'red')}\n")
        else:
          for next_id in self.generate(req): req.out.put(next_id)
      except Exception as e:
        traceback.print_exc()
        req.error = e
      req.out.put(None)

  def shutdown(self):
    # a request queued after the sentinel is never picked up, so its handler thread waits forever. fine since handlers are daemon threads
    super().shutdown()
    self.waiting.put(None)

  def generate(self, req:Request):
    n, finished = 0, False
    req.cached_tokens = cache_start_pos = self.model.get_start_pos(req.ids)
    stderr_log(req.log_prefix + f"in:{colored(f'{cache_start_pos:5d}', 'green')} +{len(req.ids)-cache_start_pos:5d}  {colored('--', 'BLACK')}  ")
    prompt_tokens = len(req.ids)
    st = pt = time.perf_counter()
    try:
      for next_id in self.model.generate(
          req.ids, temperature=req.temperature, top_k=req.top_k, top_p=req.top_p, min_p=req.min_p,
          presence_penalty=req.presence_penalty, seed=req.seed, thinking_token_budget=req.thinking_token_budget,
          think_start_id=self.tok._special_tokens.get("<think>"), think_end_id=self.tok._special_tokens.get("</think>"),
          in_thinking=req.in_thinking):
        if n == 0: stderr_log(f"prefill:{(prompt_tokens-cache_start_pos)/((pt:=time.perf_counter())-st):4.0f} tok/s  {colored('--', 'BLACK')}  ")
        if self.tok.is_end(next_id): break
        if req.disconnected(): return
        yield next_id
        n += 1
        if req.max_tokens is not None and n >= req.max_tokens:
          req.finish_reason = "length"
          break
      finished = True
    finally:
      et = time.perf_counter()
      total = f"total:{et-st:6.2f}s"
      stderr_log(f"gen:{n/(et-pt) if n > 1 else 0:4.0f} tok/s  {colored('--', 'BLACK')}  "
                 f"out:{n:5d}  {colored('--', 'BLACK')}  {colored(total, 'red') if not finished else total}\n")
