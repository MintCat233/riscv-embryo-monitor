"""CanMV K230 USB Serial Live Agent (zero Wi-Fi required!).

Run this script on K230 (or save as `/sdcard/main.py`), disconnect CanMV IDE,
and run `k230_serial_bridge.py --port COMx --webui http://<Mac_IP>:8766` on the
computer connected via USB.
"""
import binascii
import gc
import json
import os
import sys
import select
import nncase_runtime as nn

if "/sdcard/embryo_demo" not in sys.path:
    sys.path.append("/sdcard/embryo_demo")

from model_manager import ModelManager

DEMO_DIR = "/sdcard/embryo_demo"


def send_packet(tag, payload):
    print(tag + " " + json.dumps(payload))


def main():
    mgr = ModelManager(DEMO_DIR, log_fn=lambda m: send_packet("K230_LOG", {"line": m}))
    uname = os.uname()

    def report_models():
        gc.collect()
        send_packet("K230_HELLO", {
            "board_name": uname[4],
            "firmware": uname[2],
            "nncase": nn.version(),
            "transport": "serial",
            "gc_free_bytes": gc.mem_free(),
            "models": mgr.export_for_webui(),
        })

    report_models()
    poller = select.poll()
    poller.register(sys.stdin, select.POLLIN)

    while True:
        events = poller.poll(2000)
        if not events:
            continue
        line = sys.stdin.readline()
        if not line:
            continue
        line = line.strip()
        if not line.startswith("HOST_CMD "):
            continue
        try:
            cmd = json.loads(line[9:])
            op = cmd.get("op")
            if op == "ping":
                report_models()
            elif op == "scan":
                mgr.scan()
                report_models()
            elif op == "write_frame":
                dst = "{}/_ser_frame_{}.png".format(DEMO_DIR, int(cmd["index"]))
                raw = binascii.a2b_base64(cmd["b64"])
                with open(dst, "wb") as f:
                    f.write(raw)
                send_packet("K230_ACK", {"index": cmd["index"], "bytes": len(raw)})
            elif op == "infer":
                req_id = cmd["request_id"]
                n_f = int(cmd["num_frames"])
                paths = ["{}/_ser_frame_{}.png".format(DEMO_DIR, i) for i in range(n_f)]
                res = mgr.infer(
                    cmd["model_id"],
                    {
                        "frame_paths": paths,
                        "frame_times_s": cmd.get("frame_times_s"),
                        "early_paths": ["{}/_ser_frame_{}.png".format(DEMO_DIR, n_f+i)
                                        for i in range(int(cmd.get("num_early", 0)))],
                        "frame_keys": cmd.get("frame_keys"),
                        "current_time_days": cmd["current_time_days"],
                        "temp_c": cmd.get("temp_c", 28.0),
                        "metadata": cmd.get("metadata"),
                        "track_id": cmd.get("track_id"),
                    },
                )
                res["request_id"] = req_id
                send_packet("K230_RESULT", res)
        except Exception as exc:
            send_packet("K230_ERROR", {"request_id": cmd.get("request_id") if isinstance(cmd, dict) else None, "error": repr(exc)})


if __name__ == "__main__":
    main()
