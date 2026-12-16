"""CanMV K230 Wi-Fi / LAN Live Agent for WebUI (RT-Smart lwIP ENOTCONN-safe).

Set webui_host and webui_port in /sdcard/embryo_demo/wifi_config.json.
Use ap_password in wifi_ap mode, or ssid and password in wifi_sta mode.
"""
import gc
import json
import os
import socket
import sys
import time
import nncase_runtime as nn

if "/sdcard/embryo_demo" not in sys.path:
    sys.path.append("/sdcard/embryo_demo")

from model_manager import ModelManager
from wifi_connect import check_or_reconnect, ensure_network

DEMO_DIR = "/sdcard/embryo_demo"
CFG_PATH = DEMO_DIR + "/wifi_config.json"


def _safe_close(sock):
    try:
        sock.close()
    except Exception:
        pass


def http_request(host, port, method, path, body_bytes=None, content_type="application/json"):
    """RT-Smart lwIP-safe HTTP/1.1 client:
    - Never lets `s.close()` mask `s.connect()` errors with `ENOTCONN`;
    - Stops reading as soon as `Content-Length` bytes arrive so lwIP EOF never raises `ENOTCONN`.
    """
    addr = socket.getaddrinfo(host, port)[0][-1]
    s = socket.socket()
    s.settimeout(12)
    try:
        try:
            s.connect(addr)
        except Exception as conn_err:
            raise RuntimeError("TCP连接 {}:{} 失败 ({})".format(host, port, repr(conn_err)))

        hdrs = "{} {} HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\n".format(method, path, host, port)
        if body_bytes is not None:
            hdrs += "Content-Type: {}\r\nContent-Length: {}\r\n".format(content_type, len(body_bytes))
        hdrs += "\r\n"
        req_head = hdrs.encode("utf-8")
        if hasattr(s, "sendall"):
            s.sendall(req_head)
            if body_bytes is not None:
                s.sendall(body_bytes)
        else:
            s.write(req_head)
            if body_bytes is not None:
                s.write(body_bytes)

        raw = b""
        sep = -1
        expected_body_len = None
        while True:
            try:
                buf = s.recv(2048) if hasattr(s, "recv") else s.read(2048)
            except OSError as read_err:
                # On RT-Smart lwIP, peer FIN after sending full response often raises ENOTCONN (107/128)
                if sep >= 0:
                    break
                raise RuntimeError("读取响应异常 {}:{} ({})".format(host, port, repr(read_err)))
            if not buf:
                break
            raw += buf
            if sep < 0:
                sep = raw.find(b"\r\n\r\n")
                if sep >= 0:
                    head_text = raw[:sep].decode("utf-8", "ignore")
                    for line in head_text.split("\r\n")[1:]:
                        if line.lower().startswith("content-length:"):
                            try:
                                expected_body_len = int(line.split(":", 1)[1].strip())
                            except Exception:
                                expected_body_len = None
                            break
            if sep >= 0 and expected_body_len is not None:
                if len(raw) - (sep + 4) >= expected_body_len:
                    break
    finally:
        _safe_close(s)

    if sep < 0:
        raise RuntimeError("未收到有效 HTTP 响应头 ({}:{})".format(host, port))
    head = raw[:sep].decode("utf-8", "ignore")
    status_code = int(head.split(" ", 2)[1])
    payload = raw[sep + 4 :]
    if expected_body_len is not None:
        payload = payload[:expected_body_len]
    return status_code, payload


def post_json(host, port, path, obj):
    raw = json.dumps(obj).encode("utf-8")
    code, body = http_request(host, port, "POST", path, raw)
    if code >= 400:
        raise RuntimeError("HTTP {} on {}: {}".format(code, path, body.decode("utf-8", "ignore")))
    return json.loads(body.decode("utf-8"))


def get_json(host, port, path):
    code, body = http_request(host, port, "GET", path)
    if code >= 400:
        raise RuntimeError("HTTP {} on {}".format(code, path))
    return json.loads(body.decode("utf-8"))


def download_file(host, port, url_path, dst_path):
    code, body = http_request(host, port, "GET", url_path)
    if code != 200:
        raise RuntimeError("下载图片失败 {} -> HTTP {}".format(url_path, code))
    with open(dst_path, "wb") as f:
        f.write(body)


def _discover_ap_client_webui(board_ip, port):
    """In wifi_ap mode, automatically scan the AP subnet (.2 ~ .12) to find Mac's WebUI!"""
    parts = board_ip.split(".")
    if len(parts) != 4:
        return None
    prefix = "{}.{}.{}.".format(parts[0], parts[1], parts[2])
    last_octet = int(parts[3])
    for host_id in range(2, 15):
        if host_id == last_octet:
            continue
        cand = prefix + str(host_id)
        s = socket.socket()
        s.settimeout(0.35)
        try:
            s.connect((cand, port))
            _safe_close(s)
            return cand
        except Exception:
            _safe_close(s)
    return None


def main():
    with open(CFG_PATH, "r") as f:
        cfg = json.loads(f.read())
    mode = cfg.get("mode", "wifi_sta")
    host = cfg["webui_host"].strip()
    port = int(cfg.get("webui_port", 8766))
    net_state = [None, "0.0.0.0"]
    net_state[0], net_state[1] = ensure_network(CFG_PATH)
    print("==========================================================")
    print("  K230 网络模式:", mode, "| 本机 IP:", net_state[1])
    print("  目标 Mac WebUI: http://{}:{}".format(host, port))
    print("==========================================================")

    current_req_id = [None]
    online_ok = [False]
    target_host = [host]

    def refresh_link():
        net_state[0], net_state[1] = check_or_reconnect(net_state[0], cfg)
        if mode == "wifi_ap":
            found_ip = _discover_ap_client_webui(net_state[1], port)
            if found_ip:
                target_host[0] = found_ip

    def post_json_retry(path, payload, attempts=3):
        last_err = None
        for idx in range(attempts):
            try:
                return post_json(target_host[0], port, path, payload)
            except Exception as err:
                last_err = err
                print("WARN POST {} 第 {}/{} 次失败: {}".format(path, idx + 1, attempts, repr(err)))
                if idx + 1 < attempts:
                    time.sleep(1.5)
                    try:
                        refresh_link()
                    except Exception as net_err:
                        print("WARN 无线重连尝试失败:", repr(net_err))
        raise last_err

    def send_log(msg):
        print("BOARD_LOG", msg)
        if not online_ok[0]:
            return
        try:
            post_json(target_host[0], port, "/api/board/log", {
                "line": msg,
                "request_id": current_req_id[0],
            })
        except Exception as exc:
            print("WARN 日志推送失败:", exc)

    mgr = ModelManager(DEMO_DIR, log_fn=send_log)
    uname = os.uname()

    def register():
        gc.collect()
        post_json(target_host[0], port, "/api/board/register", {
            "board_name": uname[4],
            "firmware": uname[2],
            "nncase": nn.version(),
            "transport": mode,
            "ip": net_state[1],
            "gc_free_bytes": gc.mem_free(),
            "models": mgr.export_for_webui(),
        })
        online_ok[0] = True

    while not online_ok[0]:
        try:
            refresh_link()
            register()
            print("=== K230 已成功上线并向 Mac WebUI ({}) 同步 {} 个模型! ===".format(target_host[0], len(mgr.specs)))
        except Exception as reg_err:
            print("[等待连接 WebUI] 尚未连上 {}:{} -> {}".format(target_host[0], port, reg_err))
            if mode == "wifi_ap":
                print("  请连接热点 '{}'，确认 WebUI 已启动。".format(cfg.get("ap_ssid", "K230_Embryo")))
            else:
                print("  排查提示: 确认 wifi_config.json 的 webui_host 与 Mac 当前 IP 一致，且 WebUI 已启动")
            time.sleep(3)

    last_hb = time.time()
    while True:
        try:
            resp = get_json(target_host[0], port, "/api/board/poll?wait=2")
            task = resp.get("task")
            if not task:
                if time.time() - last_hb >= 20:
                    mgr.scan()
                    register()
                    last_hb = time.time()
                time.sleep(1)
                continue

            req_id = task["request_id"]
            current_req_id[0] = req_id
            try:
                local_pngs = []
                early = task.get("early_urls") or []
                for idx, u in enumerate(task["frame_urls"] + early):
                    tmp_p = "{}/_tmp_frame_{}.png".format(DEMO_DIR, idx)
                    download_file(target_host[0], port, u, tmp_p)
                    local_pngs.append(tmp_p)
                send_log("已从 WebUI 拉取 {} 帧原图，准备执行模型 {}".format(len(local_pngs), task["model_id"]))
                res = mgr.infer(
                    task["model_id"],
                    {
                        "frame_paths": local_pngs[:len(task["frame_urls"])],
                        "early_paths": local_pngs[len(task["frame_urls"]):],
                        "frame_times_s": task.get("frame_times_s"),
                        "frame_keys": task.get("frame_urls"),
                        "current_time_days": task["current_time_days"],
                        "temp_c": task.get("temp_c", 28.0),
                        "metadata": task.get("metadata"),
                        "track_id": task.get("track_id"),
                    },
                )
                post_json_retry("/api/board/result", {
                    "request_id": req_id,
                    "model_id": task["model_id"],
                    "logits": res["logits"],
                    "load_ms": res["load_ms"],
                    "preprocess_ms": res["preprocess_ms"],
                    "infer_ms": res["infer_ms"],
                    "gc_free_bytes": res["gc_free_bytes"],
                    "quant_type": res["quant_type"],
                    "kmodel_bytes": res["kmodel_bytes"],
                    "multimodal": res.get("multimodal"),
                }, attempts=3)
            except Exception as task_err:
                try:
                    post_json_retry("/api/board/result", {
                        "request_id": req_id,
                        "model_id": task.get("model_id"),
                        "error": repr(task_err),
                    }, attempts=2)
                except Exception as rep_err:
                    print("WARN 异常结果上报失败:", repr(rep_err))
            finally:
                current_req_id[0] = None
                last_hb = time.time()
        except Exception as loop_err:
            online_ok[0] = False
            print("WARN 轮询中断，正在检查无线连接并自动重连:", repr(loop_err))
            time.sleep(2.5)
            try:
                refresh_link()
                register()
                print("BOARD_LOG Wi-Fi 与 WebUI 已自动恢复连接:", target_host[0])
            except Exception as rec_err:
                print("WARN 自动重连尚未就绪:", repr(rec_err))


if __name__ == "__main__":
    main()
