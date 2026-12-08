"""Mock C++ `--serve` subprocess implementing generate.cpp, runtime/serve.cpp, and sfnx.cpp wire protocols."""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from collections import deque

SFNX_KEYS = {
    "temperature", "top_p", "top_k", "min_p", "penalty_repeat", "penalty_freq",
    "penalty_present", "penalty_last_n", "seed", "img_keys", "keep", "ckpt",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--mode", default="slenderengine", choices=("slenderengine", "serve_cpp", "sfnx"))
    ap.add_argument("--ctx", "--max-context", type=int, default=8192, dest="ctx")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--vision", action="store_true")
    ap.add_argument("--reply-tokens", default="10,11,12")
    ap.add_argument("--eos-id", type=int, default=2)
    ap.add_argument("--delay-ms", type=float, default=0.0)
    ap.add_argument("--log-file", default="")
    # Ignore standard engine pass-through flags if launched via build_engine_argv
    args, _unknown = ap.parse_known_args()

    reply_toks = [int(x) for x in args.reply_tokens.split(",") if x.strip()]
    log_fh = open(args.log_file, "a", encoding="utf-8", buffering=1) if args.log_file else None

    def say(line: str) -> None:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()

    def log(line: str) -> None:
        if log_fh is not None:
            log_fh.write(line + "\n")
            log_fh.flush()

    sys.stderr.write("mock-engine: loading weights 50%\n")
    sys.stderr.flush()
    info_parts = ["INFO"]
    if args.mode == "sfnx":
        info_parts.append("engine=sfnx version=0.2")
    if args.batch > 1:
        info_parts.append(f"batch_slots={args.batch} slot_cache=1")
    if args.vision:
        info_parts.append("vision=inproc")
    if len(info_parts) > 1:
        say(" ".join(info_parts))
    say(f"READY {args.ctx} stop")

    stop_flag = threading.Event()
    bstop_set: set[int] = set()
    lock = threading.Lock()
    cmd_queue: deque[str] = deque()
    eof = threading.Event()

    def reader() -> None:
        for raw in sys.stdin:
            line = raw.rstrip("\r\n")
            log(line)
            if line == "STOP":
                stop_flag.set()
                continue
            if line.startswith("BSTOP "):
                try:
                    bstop_set.add(int(line.split()[1]))
                except Exception:
                    pass
                continue
            with lock:
                cmd_queue.append(line)
        eof.set()

    t = threading.Thread(target=reader, daemon=True)
    t.start()

    # Active batch slots: slot -> {"pos": int, "max_new": int, "produced": int}
    slots: dict[int, dict] = {}
    slot_cache: dict[int, list[int]] = {}
    co_pending: list[tuple[int, list[int]]] = []
    last_prompt: list[int] = []

    def parse_req(line: str):
        parts = line.split()
        cmd = parts[0]
        is_batch = cmd in ("BGEN", "BGENI")
        is_img = cmd in ("GENI", "BGENI")
        idx = 1
        slot = -1
        if is_batch:
            slot = int(parts[idx])
            idx += 1
        max_new = int(parts[idx])
        idx += 1
        kvs: dict[str, str] = {}
        while idx < len(parts) and "=" in parts[idx]:
            k, v = parts[idx].split("=", 1)
            if args.mode == "sfnx" and k not in SFNX_KEYS:
                return None, f"ERR {cmd}: unknown key {k}"
            kvs[k] = v
            idx += 1
        media = None
        if is_img:
            media = parts[idx]
            idx += 1
            for mp in media.split("|"):
                if not os.path.isfile(mp):
                    return None, f"ERR {cmd}: image file not found: {mp}"
        ids = [int(x) for x in parts[idx].split(",") if x]
        return (cmd, slot, max_new, kvs, media, ids), None

    def step_batch_once() -> None:
        for s in sorted(list(slots.keys())):
            st = slots[s]
            if s in bstop_set:
                bstop_set.discard(s)
                if args.mode == "sfnx":
                    say(f"BDONE {s} {st['produced']} cancel 10.0 0 0 1")
                else:
                    say(f"BDONE {s} {st['produced']} cancel 10.0")
                del slots[s]
                continue
            if args.delay_ms > 0:
                time.sleep(args.delay_ms / 1000.0)
            if s in bstop_set:
                bstop_set.discard(s)
                if args.mode == "sfnx":
                    say(f"BDONE {s} {st['produced']} cancel 10.0 0 0 1")
                else:
                    say(f"BDONE {s} {st['produced']} cancel 10.0")
                del slots[s]
                continue
            pos = st["pos"]
            tok = reply_toks[pos] if pos < len(reply_toks) else args.eos_id
            st["pos"] += 1
            st["produced"] += 1
            say(f"BT {s} {tok}")
            fin = None
            if tok == args.eos_id:
                fin = "stop"
            elif st["produced"] >= st["max_new"]:
                fin = "length"
            if fin is not None:
                if args.mode == "sfnx":
                    say(f"BDONE {s} {st['produced']} {fin} 12.5 1 2 3")
                else:
                    say(f"BDONE {s} {st['produced']} {fin} 12.5")
                del slots[s]

    while True:
        line = None
        with lock:
            if cmd_queue:
                line = cmd_queue.popleft()
        if line is None:
            if slots:
                step_batch_once()
                continue
            if eof.is_set():
                break
            time.sleep(0.002)
            continue

        if not line:
            continue
        if line.startswith("VRAM"):
            say("VRAM used_mib=1024 free_mib=7168 total_mib=8192")
            continue
        if line.startswith("BCO "):
            bparts = line.split()
            if len(bparts) >= 3:
                c_slot = int(bparts[1])
                c_ids = [int(x) for x in bparts[2].split(",") if x]
                if len(c_ids) >= 3:
                    co_pending.append((c_slot, c_ids))
            continue

        parsed, err = parse_req(line)
        if err:
            say(err)
            continue
        assert parsed is not None
        cmd, slot, max_new, _kvs, _media, ids = parsed
        stop_flag.clear()
        bstop_set.discard(slot)

        # Process any pending BCO co-reads before this BGEN finishes prefill
        if cmd in ("BGEN", "BGENI") and co_pending:
            for c_slot, c_ids in co_pending:
                if c_slot != slot and c_slot not in slots:
                    slot_cache[c_slot] = list(c_ids[:-1])
                    say(f"BCOK {c_slot} {len(c_ids) - 1}")
            co_pending.clear()

        # Compute simulated prefix reuse (per-slot cache for BGEN/BGENI when present, else last_prompt)
        prev_ids = slot_cache.get(slot, last_prompt) if cmd in ("BGEN", "BGENI") else last_prompt
        reuse = 0
        while reuse < len(prev_ids) and reuse < len(ids) and prev_ids[reuse] == ids[reuse]:
            reuse += 1
        last_prompt = list(ids)
        if cmd in ("BGEN", "BGENI"):
            slot_cache[slot] = list(ids)
        if reuse > 0:
            say(f"RESUME {reuse}")
        say(f"PP {len(ids) - reuse} {len(ids) - reuse} 5 1000.0")

        if cmd in ("BGEN", "BGENI"):
            tok0 = reply_toks[0] if reply_toks else args.eos_id
            say(f"T {tok0}")
            fin = "stop" if tok0 == args.eos_id else ("length" if max_new <= 1 else "length")
            cont = (tok0 != args.eos_id) and (max_new > 1) and not stop_flag.is_set()
            if args.mode == "sfnx":
                say(f"DONE 1 {len(ids)} 5.0 1.0 {fin} 0 0 {reuse}")
            else:
                say(f"DONE 1 {len(ids)} 5.0 1.0 {fin} 0 0 {reuse} 0 0 0 0 0.0 {len(ids) - reuse} 0 chunk=64 experts_streamed=0")
            if cont:
                slots[slot] = {"pos": 1, "max_new": max_new, "produced": 1}
                say(f"BADM {slot} 1")
            else:
                say(f"BADM {slot} 0")
            continue

        # Solo GEN / GENI
        produced = 0
        finish = "length"
        seq = list(reply_toks) + [args.eos_id]
        for tok in seq:
            if produced >= max_new:
                finish = "length"
                break
            if args.delay_ms > 0:
                time.sleep(args.delay_ms / 1000.0)
            if stop_flag.is_set():
                finish = "cancel"
                break
            say(f"T {tok}")
            produced += 1
            if tok == args.eos_id:
                finish = "stop"
                break
            if stop_flag.is_set():
                finish = "cancel"
                break
        if args.mode == "sfnx":
            say(f"DONE {produced} {len(ids)} 5.0 10.0 {finish} 2 3 {reuse}")
        elif args.mode == "serve_cpp":
            say(f"DONE {produced} {len(ids)} 5.0 10.0 {finish} 2 3 {reuse} 0 0 0 0 0.0 {len(ids) - reuse} 0")
        else:
            say(f"DONE {produced} {len(ids)} 5.0 10.0 {finish} 2 3 {reuse} 0 0 0 0 0.0 {len(ids) - reuse} 0 chunk=64 experts_streamed=0")

    if log_fh is not None:
        log_fh.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
