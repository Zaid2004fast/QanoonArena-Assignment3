"""Keep only N secret-test runs active on this machine; pause the others (SIGSTOP) without losing progress.

    nohup python scripts/throttle.py --active 1 > throttle.log 2>&1 &

Free Colab machines have 2 CPU cores, so 3 runs at once are slower in total than one at a time. Paused
runs keep their memory, their place in the question file and their claim; when an active run ends, the
most advanced paused run is resumed (SIGCONT). Nothing in the harness or the outputs changes.
"""
import argparse
import os
import re
import signal
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def runs():
    out = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
            cmd = [c.decode() for c in cmd if c]
        except Exception:
            continue
        if "harness.evaluate" in cmd and "test" in cmd:
            g = cmd[cmd.index("--group") + 1]
            cfg = f"{cmd[cmd.index('--memory') + 1]}+{cmd[cmd.index('--adapter') + 1]}"
            stem = f"{g}_{cfg}_test_s{cmd[cmd.index('--seed') + 1]}"
            try:
                t = (ROOT / f"worker_{stem}.log").read_text(errors="ignore").replace("\r", "\n")
                m = re.findall(r"session (\d+)/", t)
                n = int(m[-1]) if m else 0
            except Exception:
                n = 0
            out.append((n, int(pid), stem))
    return sorted(out, reverse=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--active", type=int, default=1)
    a = p.parse_args()
    active = []          # pids we keep running, in order of start
    while True:
        rs = runs()
        live = {pid for _, pid, _ in rs}
        active = [pid for pid in active if pid in live]
        for n, pid, stem in rs:          # most advanced first
            if len(active) < a.active and pid not in active:
                active.append(pid)
        for n, pid, stem in rs:
            try:
                os.kill(pid, signal.SIGCONT if pid in active else signal.SIGSTOP)
            except ProcessLookupError:
                pass
        print(time.strftime("%H:%M"), " | ".join(f"{s[4:]} {n}/371 {'RUN' if pid in active else 'paused'}" for n, pid, s in rs), flush=True)
        time.sleep(30)


if __name__ == "__main__":
    main()
