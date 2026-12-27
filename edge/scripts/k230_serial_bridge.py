"""USB Serial <-> WebUI HTTP bridge (runs on Windows or Mac, requires `pip install pyserial`).

Usage:
  1. Start `board_agent_serial.py` on K230 (or copy it to `/sdcard/main.py` and press RST),
     and disconnect CanMV IDE so the COM / `/dev/cu.usbmodem*` port is free.
  2. Run on the computer plugged into K230's USB OTG port:
       python k230_serial_bridge.py --port COM5 --webui http://127.0.0.1:8766
"""
from __future__ import annotations

import argparse
import base64
import json
import threading
import time
import urllib.request


def http_json(base_url: str, method: str, path: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(base_url.rstrip("/") + path, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_bytes(base_url: str, path: str) -> bytes:
    with urllib.request.urlopen(base_url.rstrip("/") + path, timeout=15) as resp:
        return resp.read()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, help="e.g. COM5 on Windows or /dev/cu.usbmodemXXXX on Mac")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--webui", default="http://127.0.0.1:8766")
    args = ap.parse_args()

    try:
        import serial
    except ImportError:
        ap.error("Install pyserial to use the USB bridge (python -m pip install pyserial).")
    ser = serial.Serial(args.port, args.baud, timeout=0.5)
    write_lock = threading.Lock()
    active_req = {"id": None}

    def send_cmd(obj: dict) -> None:
        raw = ("HOST_CMD " + json.dumps(obj) + "\r\n").encode("utf-8")
        with write_lock:
            ser.write(raw)
            ser.flush()

    def reader() -> None:
        while True:
            try:
                raw = ser.readline()
                if not raw:
                    continue
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                print("[K230]", line)
                if line.startswith("K230_HELLO "):
                    info = json.loads(line[11:])
                    http_json(args.webui, "POST", "/api/board/register", info)
                elif line.startswith("K230_LOG "):
                    msg = json.loads(line[9:])
                    http_json(args.webui, "POST", "/api/board/log", {
                        "line": msg.get("line", ""),
                        "request_id": active_req["id"],
                    })
                elif line.startswith("K230_RESULT "):
                    res = json.loads(line[12:])
                    http_json(args.webui, "POST", "/api/board/result", res)
                    active_req["id"] = None
                elif line.startswith("K230_ERROR "):
                    err = json.loads(line[11:])
                    if err.get("request_id"):
                        http_json(args.webui, "POST", "/api/board/result", err)
                    else:
                        http_json(args.webui, "POST", "/api/board/log", {"line": "ERROR: " + str(err.get("error")), "level": "error"})
                    active_req["id"] = None
            except Exception as exc:
                print("[Bridge reader warn]", exc)
                time.sleep(1)

    threading.Thread(target=reader, daemon=True).start()
    time.sleep(0.5)
    send_cmd({"op": "ping"})
    last_ping = time.time()
    print(f"Bridge running: {args.port} <-> {args.webui}")

    while True:
        try:
            polled = http_json(args.webui, "GET", "/api/board/poll?wait=2")
            task = polled.get("task")
            if task:
                active_req["id"] = task["request_id"]
                urls = task["frame_urls"]
                early = task.get("early_urls") or []
                for i, u in enumerate(urls + early):
                    png = http_bytes(args.webui, u)
                    send_cmd({"op": "write_frame", "index": i, "b64": base64.b64encode(png).decode("ascii")})
                    time.sleep(0.08)
                send_cmd({
                    "op": "infer",
                    "request_id": task["request_id"],
                    "model_id": task["model_id"],
                    "num_frames": len(urls),
                    "num_early": len(early),
                    "frame_times_s": task.get("frame_times_s"),
                    "temp_c": task.get("temp_c", 28.0),
                    "frame_keys": urls,
                    "track_id": task.get("track_id"),
                    "current_time_days": task["current_time_days"],
                    "metadata": task.get("metadata"),
                })
                last_ping = time.time()
            elif time.time() - last_ping >= 20 and active_req["id"] is None:
                send_cmd({"op": "ping"})
                last_ping = time.time()
            else:
                time.sleep(0.5)
        except KeyboardInterrupt:
            break
        except Exception as exc:
            print("[Bridge poll warn]", exc)
            time.sleep(2)


if __name__ == "__main__":
    main()
