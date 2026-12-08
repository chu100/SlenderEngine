"""RAM / SSD conversation parking index, prefix-hash matcher, and LRU budget manager."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import struct
import time
import uuid
from pathlib import Path
from typing import Any

VALID_PARK_MODES = ("ram", "ssd", "both", "off")
DEFAULT_PARK_DIR = Path.home() / ".cache" / "slenderengine" / "park"
CHECKPOINT_STRIDE = 512


def build_model_key(cfg: dict[str, Any] | None, max_context: int = 0) -> str:
    """Build a deterministic compatibility key (model + kv + context + lora digest)."""
    c = cfg or {}
    model = str(c.get("model") or "").strip()
    if model:
        try:
            model = str(Path(model).resolve())
        except OSError:
            pass
    kv = str(c.get("kv") or "default").strip().lower()
    ikv = str(c.get("inkling_kv") or "").strip().lower()
    ctx = int(max_context or c.get("max_context") or 0)
    raw_loras = c.get("lora")
    if isinstance(raw_loras, str):
        loras = [raw_loras.strip()] if raw_loras.strip() else []
    elif isinstance(raw_loras, (list, tuple)):
        loras = [str(x).strip() for x in raw_loras if str(x).strip()]
    else:
        loras = []
    lora_digest = hashlib.sha256("\n".join(loras).encode("utf-8")).hexdigest()[:12] if loras else "none"
    return f"{model}|kv={kv}|ikv={ikv}|ctx={ctx}|lora={lora_digest}"


def compute_prefix_hashes(
    tokens: list[int], stride: int = CHECKPOINT_STRIDE, extra_points: tuple[int, ...] = (),
) -> list[list[Any]]:
    """Compute incremental SHA-256 prefix digests at stride multiples, extra_points, and full length."""
    n = len(tokens)
    if n <= 0:
        return []
    pts = set(range(stride, n + 1, stride)) if stride > 0 else set()
    pts.add(n)
    for p in extra_points:
        if 0 < p < n:
            pts.add(int(p))
    out: list[list[Any]] = []
    h = hashlib.sha256()
    prev = 0
    for pos in sorted(pts):
        seg = tokens[prev:pos]
        h.update(struct.pack(f"<{len(seg)}I", *(t & 0xFFFFFFFF for t in seg)))
        out.append([pos, h.hexdigest()[:32]])
        prev = pos
    return out


def _hash_prompt_at_lengths(prompt_ids: list[int], lengths: list[int]) -> dict[int, str]:
    """Single-pass incremental SHA-256 of prompt_ids at sorted target prefix lengths."""
    out: dict[int, str] = {}
    h = hashlib.sha256()
    prev = 0
    for pos in lengths:
        if pos <= prev:
            continue
        seg = prompt_ids[prev:pos]
        h.update(struct.pack(f"<{len(seg)}I", *(t & 0xFFFFFFFF for t in seg)))
        out[pos] = h.hexdigest()[:32]
        prev = pos
    return out


@dataclasses.dataclass
class ParkEntry:
    id: str
    path: str
    size_bytes: int
    mtime: float
    last_used: float
    model_key: str
    n_tokens: int
    prefix_hashes: list[list[Any]]
    matched_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "path": self.path,
            "size_bytes": int(self.size_bytes),
            "mtime": float(self.mtime),
            "last_used": float(self.last_used),
            "model_key": self.model_key,
            "n_tokens": int(self.n_tokens),
            "prefix_hashes": self.prefix_hashes,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ParkEntry:
        ph_raw = raw.get("prefix_hashes") or []
        ph = [[int(x[0]), str(x[1])] for x in ph_raw if isinstance(x, (list, tuple)) and len(x) >= 2]
        return cls(
            id=str(raw["id"]),
            path=str(raw["path"]),
            size_bytes=max(0, int(raw.get("size_bytes") or 0)),
            mtime=float(raw.get("mtime") or 0.0),
            last_used=float(raw.get("last_used") or raw.get("mtime") or 0.0),
            model_key=str(raw.get("model_key") or ""),
            n_tokens=max(0, int(raw.get("n_tokens") or 0)),
            prefix_hashes=ph,
        )


def _normalize_mode(mode: str | None) -> str:
    m = str(mode or "ram").strip().lower()
    return m if m in VALID_PARK_MODES else "ram"


def _resolve_park_dir(park_dir: str | Path | None) -> Path:
    raw = str(park_dir).strip() if park_dir is not None and str(park_dir).strip() else str(DEFAULT_PARK_DIR)
    if "\n" in raw or "\r" in raw:
        raise ValueError("park_dir must not contain newline characters")
    return Path(raw).expanduser()


class ConversationParker:
    """Manages persistent SSD `.ses` snapshots with atomic index.json and LRU size eviction."""

    def __init__(
        self,
        mode: str = "ram",
        park_dir: str | Path | None = None,
        max_gb: float = 20.0,
        min_tokens: int = 2048,
        save_stride: int = 16384,
        console: Any = None,
    ):
        self.mode: str = _normalize_mode(mode)
        self.park_dir: Path = _resolve_park_dir(park_dir)
        self.max_gb: float = max(0.0, float(max_gb))
        self.min_tokens: int = max(1, int(min_tokens))
        self.save_stride: int = max(0, int(save_stride))
        self.console = console
        self._entries: dict[str, ParkEntry] = {}
        self.hits = 0
        self.saves = 0
        self.restores = 0
        self._load_index()

    @property
    def ssd_enabled(self) -> bool:
        return self.mode in ("ssd", "both")

    @property
    def max_bytes(self) -> int:
        return int(self.max_gb * (1024 ** 3))

    @property
    def index_path(self) -> Path:
        return self.park_dir / "index.json"

    def configure(
        self,
        *,
        mode: str | None = None,
        park_dir: str | Path | None = None,
        max_gb: float | None = None,
        min_tokens: int | None = None,
        save_stride: int | None = None,
    ) -> None:
        if mode is not None and str(mode).strip():
            self.mode = _normalize_mode(mode)
        if max_gb is not None and str(max_gb).strip() != "":
            self.max_gb = max(0.0, float(max_gb))
        if min_tokens is not None and str(min_tokens).strip() != "":
            self.min_tokens = max(1, int(min_tokens))
        if save_stride is not None and str(save_stride).strip() != "":
            self.save_stride = max(0, int(save_stride))
        if park_dir is not None and str(park_dir).strip():
            new_dir = _resolve_park_dir(park_dir)
            if new_dir != self.park_dir:
                self.park_dir = new_dir
                self._entries.clear()
                self._load_index()

    def _load_index(self) -> None:
        self._entries.clear()
        if not self.index_path.is_file():
            return
        try:
            doc = json.loads(self.index_path.read_text(encoding="utf-8"))
        except Exception:
            return
        items = doc.get("entries", []) if isinstance(doc, dict) else []
        changed = False
        for raw in items:
            if not isinstance(raw, dict) or not raw.get("id") or not raw.get("path"):
                changed = True
                continue
            try:
                entry = ParkEntry.from_dict(raw)
            except Exception:
                changed = True
                continue
            if os.path.isfile(entry.path):
                self._entries[entry.id] = entry
            else:
                changed = True
        if changed:
            self._save_index()

    def _save_index(self) -> None:
        self.park_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.park_dir / f"index.{uuid.uuid4().hex[:8]}.tmp"
        payload = {"version": 1, "entries": [e.to_dict() for e in self._entries.values()]}
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, self.index_path)

    def _prune_missing(self) -> bool:
        stale = [eid for eid, e in self._entries.items() if not os.path.isfile(e.path)]
        for eid in stale:
            self._entries.pop(eid, None)
        if stale and self.index_path.is_file():
            self._save_index()
        return bool(stale)

    def allocate_path(self, entry_id: str | None = None) -> tuple[str, str]:
        self.park_dir.mkdir(parents=True, exist_ok=True)
        eid = entry_id or uuid.uuid4().hex[:12]
        return eid, str(self.park_dir / f"{eid}.ses")

    def find_best_match(
        self,
        prompt_ids: list[int],
        model_key: str,
        current_live_prefix_len: int = 0,
        min_gain: int | None = None,
    ) -> ParkEntry | None:
        """Return valid snapshot with longest matching prefix exceeding live prefix, or None."""
        if not self.ssd_enabled or not prompt_ids or not model_key:
            return None
        self._prune_missing()
        cands = [e for e in self._entries.values() if e.model_key == model_key and e.prefix_hashes]
        if not cands:
            return None
        plen = len(prompt_ids)
        target_lens = sorted({int(p) for e in cands for p, _ in e.prefix_hashes if 0 < int(p) <= plen})
        if not target_lens:
            return None
        p_hashes = _hash_prompt_at_lengths(prompt_ids, target_lens)
        min_match = min(self.min_tokens, CHECKPOINT_STRIDE)
        gain_req = min(256, self.min_tokens) if min_gain is None else max(1, int(min_gain))

        best: ParkEntry | None = None
        best_key: tuple[int, int, float] = (-1, 0, 0.0)
        best_matched = 0
        for e in cands:
            matched = 0
            for pos, digest in e.prefix_hashes:
                if pos > matched and p_hashes.get(pos) == digest:
                    matched = pos
            if matched < min_match or matched <= current_live_prefix_len:
                continue
            if (matched - current_live_prefix_len) < gain_req:
                continue
            cand_key = (matched, -abs(e.n_tokens - matched), e.last_used)
            if cand_key > best_key:
                best, best_key, best_matched = e, cand_key, matched
        if best is None:
            return None
        best.matched_tokens = best_matched
        return best

    def record_saved(self, entry: ParkEntry) -> list[str]:
        """Record a saved snapshot and enforce max_gb budget via LRU eviction."""
        if os.path.isfile(entry.path):
            st = os.stat(entry.path)
            if entry.size_bytes <= 0:
                entry.size_bytes = st.st_size
            entry.mtime = st.st_mtime
        self._entries[entry.id] = entry
        self.saves += 1
        evicted: list[str] = []
        budget = self.max_bytes
        if budget > 0:
            used = sum(e.size_bytes for e in self._entries.values())
            if used > budget:
                order = sorted(
                    (e for e in self._entries.values() if e.id != entry.id),
                    key=lambda x: (x.last_used, x.mtime),
                )
                for victim in order:
                    if used <= budget:
                        break
                    self._entries.pop(victim.id, None)
                    used -= victim.size_bytes
                    evicted.append(victim.id)
                    try:
                        os.remove(victim.path)
                    except OSError:
                        pass
        self._save_index()
        return evicted

    def mark_restored(self, entry_id: str) -> None:
        self.hits += 1
        self.restores += 1
        if entry := self._entries.get(entry_id):
            entry.last_used = time.time()
            self._save_index()

    def delete(self, entry_id: str) -> bool:
        entry = self._entries.pop(entry_id, None)
        if entry is None:
            return False
        try:
            os.remove(entry.path)
        except OSError:
            pass
        self._save_index()
        return True

    def clear(self) -> int:
        removed = 0
        paths = {e.path for e in self._entries.values()}
        if self.park_dir.is_dir():
            for p in self.park_dir.glob("*.ses"):
                paths.add(str(p))
        for p in paths:
            try:
                os.remove(p)
                removed += 1
            except OSError:
                pass
        self._entries.clear()
        if self.index_path.is_file() or self.park_dir.is_dir():
            self._save_index()
        return removed

    def list_entries(self) -> list[dict[str, Any]]:
        self._prune_missing()
        ordered = sorted(self._entries.values(), key=lambda e: e.last_used, reverse=True)
        return [
            {
                "id": e.id,
                "tokens": e.n_tokens,
                "size_bytes": e.size_bytes,
                "size_mb": round(e.size_bytes / (1024 * 1024), 2),
                "model": e.model_key,
                "mtime": e.mtime,
                "last_used": e.last_used,
                "path": e.path,
            }
            for e in ordered
        ]

    def stats(self) -> dict[str, Any]:
        self._prune_missing()
        used = sum(e.size_bytes for e in self._entries.values())
        return {
            "mode": self.mode,
            "ssd_enabled": self.ssd_enabled,
            "dir": str(self.park_dir),
            "count": len(self._entries),
            "used_bytes": used,
            "max_bytes": self.max_bytes,
            "max_gb": self.max_gb,
            "min_tokens": self.min_tokens,
            "save_stride": self.save_stride,
            "hits": self.hits,
            "saves": self.saves,
            "restores": self.restores,
        }
