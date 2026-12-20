"""tools/qwen35/q36_serve_trace.py --exe E --args "..." --out F.json [--n 16]: the serve protocol's trace, for the MR-3c gate.

The engine protocol is a program: control lines in, PP / T / DONE / BT / BDONE / ERR out.  A refactor that moves the
loop must keep that program - the same requests answered with the same tokens, the same reply shapes, the same
progress reporting - or the server that speaks it breaks.  This tool drives it deterministically (greedy, one engine
per arm) and records every protocol line, so two builds are compared on the program rather than on prose.

Three request shapes, each chosen because it exercises a different part of the loop:
  solo      GEN alone: one prompt, the decode loop, the MTP/lookup paths when the build has them
  resume    GEN again with the same prompt plus a few tokens: the prefix reuse / checkpoint path
  batch     --batch N + BGEN into each slot: the admission path, the windows over several sessions

usage:
  python tools/qwen35/q36_serve_trace.py --exe build-refactor/slender-q36.exe --args "--model M --serve" --out a.json
  python tools/qwen35/q36_serve_trace.py --a a.json --b b.json        (compare; exit 0 = identical program)
"""
from pathlib import Path
import argparse, json, os, queue, shlex, subprocess, sys, threading, time

HERE = Path(__file__).resolve().parent
PROMPTS = HERE / "parity_prompts.ids"

# The protocol lines a trace keeps: the shapes the server parses, not timings.
KEEP = ("READY", "INFO", "PP", "T", "DONE", "BT", "BDONE", "BADM", "ERR")


def split_args(s):
    """The command line of an arm, whitespace separated; a quoted value loses its quotes but keeps its backslashes
    (POSIX shlex would eat a Windows path's separators)."""
    out, i = [], 0
    while i < len(s):
        while i < len(s) and s[i].isspace():
            i += 1
        if i >= len(s):
            break
        if s[i] in "\"'":
            q, i = s[i], i + 1
            j = s.find(q, i)
            j = len(s) if j < 0 else j
            out.append(s[i:j])
            i = j + 1
        else:
            j = i
            while j < len(s) and not s[j].isspace():
                j += 1
            out.append(s[i:j])
            i = j
    return out


def load_prompts():
    return [[int(x) for x in l.strip().split(",") if x] for l in open(PROMPTS) if l.strip()]


class Eng:
    """One engine process speaking the protocol; every line it writes is kept, in order."""

    def __init__(self, exe, args, env=None, log=None):
        e = dict(os.environ)
        e.update(env or {})
        # The engine's own diagnostics: a harness that hides them cannot say why an arm did not start.
        self.logf = open(log, "w", encoding="utf-8", errors="replace") if log else subprocess.DEVNULL
        self.p = subprocess.Popen([exe, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.logf, text=True, bufsize=1, env=e)
        self.q = queue.Queue()
        self.lines = []
        threading.Thread(target=self._pump, daemon=True).start()
        self.ready = None
        while True:
            l = self.line(1200)
            if l is None:
                raise SystemExit("engine ended before READY (see --log)")
            self.lines.append(l)
            if l.startswith("READY"):
                self.ready = l
                break

    def _pump(self):
        for l in self.p.stdout:
            self.q.put(l.rstrip("\n"))
        self.q.put(None)

    def line(self, timeout):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            raise SystemExit("engine silent for %ds" % timeout)

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def until(self, prefix):
        """Reads until a line starts with `prefix` (kept lines only, as the server sees them)."""
        while True:
            l = self.line(1800)
            if l is None:
                raise SystemExit("engine died")
            if l.startswith(KEEP):
                self.lines.append(l)
            if l.startswith(prefix) or l.startswith("ERR"):
                return l

    def solo(self, ids, n, keys=""):
        self.send("GEN %d%s %s" % (n, (" " + keys) if keys else "", ",".join(map(str, ids))))
        return self.until("DONE ")

    def batch(self, reqs):
        """Admit every BGEN in order, then read until every slot is done.  The starter's own GEN answers first."""
        done = [False] * len(reqs)
        by_slot = {r["slot"]: i for i, r in enumerate(reqs)}
        for i, r in enumerate(reqs):
            self.send("BGEN %d %d%s %s" % (r["slot"], r["n"], (" " + r["keys"]) if r.get("keys") else "",
                                          ",".join(map(str, r["ids"]))))
            while True:
                l = self.line(1800)
                if l is None:
                    raise SystemExit("engine died")
                if l.startswith(KEEP):
                    self.lines.append(l)
                if l.startswith("BT "):
                    continue
                if l.startswith("BDONE "):
                    done[by_slot[int(l.split()[1])]] = True
                    break
                if l.startswith("BADM "):
                    f = l.split()
                    if f[2] == "0":
                        done[i] = True
                    break
                if l.startswith("ERR"):
                    raise SystemExit("ERR: " + l)
        while not all(done):
            l = self.line(1800)
            if l is None:
                raise SystemExit("engine died")
            if l.startswith(KEEP):
                self.lines.append(l)
            if l.startswith("BDONE "):
                done[by_slot[int(l.split()[1])]] = True
            elif l.startswith("ERR"):
                raise SystemExit("ERR: " + l)

    def close(self):
        try:
            self.send("STOP")
            self.p.stdin.close()
        except Exception:  # noqa: BLE001 - a dead engine is the caller's finding, not this helper's
            pass
        try:
            self.p.wait(timeout=60)
        except Exception:  # noqa: BLE001
            self.p.kill()


def run(a):
    prompts = load_prompts()
    env = dict(kv.split("=", 1) for kv in a.env.split() if "=" in kv)
    res = {"args": a.args, "n": a.n, "requests": {}}
    eng = Eng(a.exe, split_args(a.args), env=env, log=a.log)
    res["ready"] = eng.ready
    res["info"] = [l for l in eng.lines if l.startswith("INFO")]

    # 1. solo: one prompt, the plain decode loop
    done = eng.solo(prompts[0], a.n)
    res["requests"]["solo"] = {"line": done, "trace": list(eng.lines)}

    # 2. resume: the same conversation plus two of its own tokens (the prefix / checkpoint path)
    gen = [l.split()[1] for l in eng.lines if l.startswith("T ")]
    cont = prompts[0] + [int(t) for t in gen[:2]]
    before = len(eng.lines)
    done = eng.solo(cont, a.n)
    res["requests"]["resume"] = {"line": done, "trace": eng.lines[before:]}

    # 3. batch: several slots admitted one after the other, then decoding together
    if a.slots > 1:
        before = len(eng.lines)
        eng.batch([{"ids": prompts[i], "n": a.n, "slot": i} for i in range(min(a.slots, len(prompts)))])
        res["requests"]["batch"] = {"trace": eng.lines[before:]}
    eng.close()
    json.dump(res, open(a.out, "w"), indent=1)
    print("trace: %d requests, %d protocol lines" % (len(res["requests"]), len(eng.lines)))


def _contract(line):
    """A protocol line without the fields that are timing, not behaviour: a token count and an outcome survive, a
    computed rate or a wall-clock duration does not (they differ between two runs of the same binary)."""
    f = line.split()
    if not f:
        return line
    if f[0] == "DONE":      # DONE produced prompt_tokens prompt_ms decode_ms finish accepted offered ...
        return " ".join(f[:3] + f[5:])
    if f[0] == "BDONE":     # BDONE slot produced finish wall_s
        return " ".join(f[:4])
    if f[0] == "PP":        # PP done fresh ms tok/s
        return " ".join(f[:2])
    return line


def compare(a):
    x, y = json.load(open(a.a)), json.load(open(a.b))
    bad = []
    for k in ("ready",):
        if x.get(k) != y.get(k):
            bad.append("%s: %r vs %r" % (k, x.get(k), y.get(k)))
    for name in sorted(set(x["requests"]) | set(y["requests"])):
        ra, rb = x["requests"].get(name), y["requests"].get(name)
        if ra is None or rb is None:
            bad.append(name + " (missing in one arm)")
            continue
        keep = ("T", "DONE", "BT", "BDONE", "BADM", "ERR", "READY")
        ta = [_contract(l) for l in ra["trace"] if l.split() and l.split()[0] in keep]
        tb = [_contract(l) for l in rb["trace"] if l.split() and l.split()[0] in keep]
        if ta != tb:
            k = next((i for i in range(min(len(ta), len(tb))) if ta[i] != tb[i]), min(len(ta), len(tb)))
            print("%s DIFFERENT at protocol line %d: %r vs %r" % (name, k, ta[k][:90] if k < len(ta) else None,
                                                                 tb[k][:90] if k < len(tb) else None))
            bad.append(name)
        else:
            print("%s identical (%d protocol lines, %d tokens)" % (name, len(ta), sum(1 for l in ta if l.startswith("T "))))
    print("PASS (the serve protocol's behaviour is unchanged)" if not bad else "FAIL: " + ", ".join(bad))
    return 0 if not bad else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe")
    ap.add_argument("--args", default="")
    ap.add_argument("--out")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--slots", type=int, default=0, help="0: read it off --args")
    ap.add_argument("--env", default="")
    ap.add_argument("--log", default=None)
    ap.add_argument("--a")
    ap.add_argument("--b")
    a = ap.parse_args()
    if a.a and a.b:
        return compare(a)
    if not (a.exe and a.out):
        ap.error("--exe and --out, or --a and --b")
    if a.slots <= 0:
        args = split_args(a.args)
        a.slots = 1
        for i, t in enumerate(args):
            if t in ("--batch", "--slots") and i + 1 < len(args):
                a.slots = int(args[i + 1])
    return run(a)


if __name__ == "__main__":
    sys.exit(main() or 0)
