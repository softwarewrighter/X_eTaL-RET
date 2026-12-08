#!/usr/bin/env -S uv run --no-project python3
"""Time every numbered demo in the browser.

The built runner (pages/run/, web/ret-run) is opened in headless Chrome
as run/?demo=NN-name&run, which runs the demo with X_eTaL's engine in
WebAssembly, measures the seconds it took with the page's own clock and
compares its output with the baseline (same, close: every number to 12
significant digits, or different). Chrome is driven through its DevTools
protocol on 127.0.0.1 (a WebSocket, spoken here with the standard library
alone), not with --dump-dom, whose virtual time stops the page's clock.
Writes demos/baselines/browser-times.txt, one line a demo: name, seconds,
verdict. The demo pages offer a Run button for the demos web/ret-play
lists in RUNNABLE (those under 10 seconds here) and give the others'
time. Serves pages/ on 127.0.0.1 only. Needs just pages and Google
Chrome (CHROME overrides).
  scripts/demo_times.py [NN...]
"""
import base64
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "demos" / "baselines" / "browser-times.txt"
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
PORT = int(os.environ.get("PORT", "8766"))
DEBUG = PORT + 1


class Socket:
    """A WebSocket client, enough for the DevTools protocol: text frames."""

    def __init__(self, url: str):
        rest = url.split("://", 1)[1]
        hostport, path = rest.split("/", 1)
        host, port = hostport.split(":")
        self.s = socket.create_connection((host, int(port)))
        key = base64.b64encode(os.urandom(16)).decode()
        self.s.sendall((f"GET /{path} HTTP/1.1\r\nHost: {hostport}\r\nUpgrade: websocket\r\n"
                        f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        head = b""
        while b"\r\n\r\n" not in head:
            head += self.s.recv(1)
        if b" 101 " not in head.split(b"\r\n")[0]:
            raise RuntimeError(head.decode(errors="replace"))
        self.n = 0

    def _exact(self, n: int) -> bytes:
        b = b""
        while len(b) < n:
            c = self.s.recv(n - len(b))
            if not c:
                raise RuntimeError("the browser closed the connection")
            b += c
        return b

    def send(self, data: str) -> None:
        p = data.encode()
        mask = os.urandom(4)
        n = len(p)
        head = bytes([0x81]) + (bytes([0x80 | n]) if n < 126 else bytes([0x80 | 126]) + struct.pack(">H", n) if n < 65536 else bytes([0x80 | 127]) + struct.pack(">Q", n))
        self.s.sendall(head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(p)))

    def recv(self) -> str:
        data = b""
        while True:
            b0, b1 = self._exact(2)
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._exact(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._exact(8))[0]
            data += self._exact(n)
            if b0 & 0x80:
                return data.decode()

    def call(self, method: str, **params):
        self.n += 1
        self.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            m = json.loads(self.recv())
            if m.get("id") == self.n:
                return m.get("result", {})


def wait_for(url: str, seconds: float):
    end = time.time() + seconds
    while True:
        try:
            return urllib.request.urlopen(url, timeout=2).read()
        except OSError:
            if time.time() > end:
                raise
            time.sleep(0.2)


def main() -> None:
    if not (ROOT / "pages" / "run" / "ret-run.js").exists():
        sys.exit("demo-times: no pages/run (just pages first)")
    progs = sorted((ROOT / "demos").glob("[0-9][0-9]-*.xtl"))
    if len(sys.argv) > 1:
        progs = [p for p in progs if p.name[:2] in sys.argv[1:]]
    times = {}
    if len(sys.argv) > 1 and OUT.exists():
        times = {l.split()[0]: l for l in OUT.read_text().splitlines() if l}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        (Path(tmp) / "X_eTaL-RET").symlink_to(ROOT / "pages")
        server = subprocess.Popen([sys.executable, "-m", "http.server", str(PORT), "--bind", "127.0.0.1"],
                                  cwd=tmp, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        chrome = subprocess.Popen([CHROME, "--headless=new", "--disable-gpu", "--no-first-run",
                                   f"--user-data-dir={tmp}/chrome", f"--remote-debugging-port={DEBUG}",
                                   "--remote-debugging-address=127.0.0.1", "about:blank"],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            wait_for(f"http://127.0.0.1:{PORT}/X_eTaL-RET/run/", 10)
            pages = json.loads(wait_for(f"http://127.0.0.1:{DEBUG}/json/list", 20))
            ws = Socket(next(p for p in pages if p["type"] == "page")["webSocketDebuggerUrl"])
            ws.call("Runtime.enable")
            for p in progs:
                name = p.stem
                ws.call("Page.navigate", url=f"http://127.0.0.1:{PORT}/X_eTaL-RET/run/?demo={name}&run")
                end = time.time() + 900
                while True:
                    time.sleep(0.5)
                    r = ws.call("Runtime.evaluate", expression="(e => e && [e.dataset.result, e.dataset.seconds].join(' '))(document.getElementById('demo-run'))", returnByValue=True)
                    v = (r.get("result", {}).get("value") or "").split()
                    if v and v[0] in ("same", "close", "different", "error"):
                        break
                    if time.time() > end:
                        sys.exit(f"demo-times: {name} did not finish")
                if v[0] != "same":
                    r = ws.call("Runtime.evaluate", expression="document.getElementById('demo-run-out').textContent", returnByValue=True)
                    got = Path(tmp).parent / f"demo-times-{name}.out"
                    got.write_text(r.get("result", {}).get("value") or "")
                    print(f"  (its output: {got})")
                secs = v[1] if len(v) > 1 else "-"
                line = f"{name} {secs} {v[0]}"
                print(line, flush=True)
                times[name] = line
        finally:
            chrome.terminate()
            server.terminate()
            chrome.wait(20)
    OUT.write_text("".join(times[k] + "\n" for k in sorted(times)))
    print(f"demo-times: wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
