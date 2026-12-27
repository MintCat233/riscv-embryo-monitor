"""Wi-Fi (STA / AP) & LAN connection helper for CanMV-K230-LP4 V3.0."""
import json
import network
import time

CONFIG_PATH = "/sdcard/embryo_demo/wifi_config.json"


def connect_wifi_sta(ssid, password, timeout_s=15):
    """Connect K230 to a 2.4GHz WPA2 hotspot/router (Station mode)."""
    wlan = network.WLAN(network.STA_IF)
    wlan.active(True)
    if wlan.isconnected():
        cfg = wlan.ifconfig()
        print("BOARD_LOG Wi-Fi 已连接:", cfg)
        return wlan, cfg[0]

    print("BOARD_LOG 正在连接 2.4GHz Wi-Fi:", ssid)
    wlan.connect(ssid, password)
    for _ in range(timeout_s):
        if wlan.isconnected():
            cfg = wlan.ifconfig()
            print("BOARD_LOG Wi-Fi 连接成功! 板端IP:", cfg[0], "网关:", cfg[2])
            return wlan, cfg[0]
        time.sleep(1)
    raise RuntimeError("Wi-Fi 连接超时，请检查热点是否为 2.4GHz 及密码是否正确")


def start_wifi_ap(ap_ssid="K230_Embryo", ap_password=None):
    """Let K230 broadcast its own 2.4GHz hotspot so Mac connects directly with zero isolation."""
    if not ap_password or len(ap_password) < 8:
        raise ValueError("Set ap_password in wifi_config.json (at least 8 characters)")
    try:
        sta = network.WLAN(network.STA_IF)
        if sta.active():
            sta.active(False)
    except Exception:
        pass
    ap = network.WLAN(network.AP_IF)
    if not ap.active():
        ap.active(True)
    time.sleep(0.5)
    try:
        ap.config(ssid=ap_ssid, key=ap_password)
    except TypeError:
        ap.config(ssid=ap_ssid, password=ap_password)
    time.sleep(1)
    cfg = ap.ifconfig()
    print("BOARD_LOG K230 自建热点已开启! SSID:", ap_ssid, "板端IP:", cfg[0])
    return ap, cfg[0]


def connect_wired_lan(timeout_s=10):
    """Use the onboard RJ45 Ethernet port (DHCP)."""
    lan = network.LAN()
    lan.active(True)
    for _ in range(timeout_s):
        cfg = lan.ifconfig()
        if cfg[0] and cfg[0] != "0.0.0.0":
            print("BOARD_LOG RJ45 有线网已连接! 板端IP:", cfg[0], "网关:", cfg[2])
            return lan, cfg[0]
        time.sleep(1)
    raise RuntimeError("RJ45 网口获取 IP 超时")


def ensure_network(config_path=CONFIG_PATH):
    with open(config_path, "r") as f:
        cfg = json.loads(f.read())
    mode = cfg.get("mode", "wifi_sta")
    if mode == "lan":
        return connect_wired_lan(cfg.get("timeout_s", 10))
    if mode == "wifi_ap":
        return start_wifi_ap(cfg.get("ap_ssid", "K230_Embryo"), cfg.get("ap_password"))
    return connect_wifi_sta(cfg["ssid"], cfg["password"], cfg.get("timeout_s", 15))


def check_or_reconnect(net_obj, cfg):
    """Verify wireless/LAN link health and transparently recover if dropped during heavy inference."""
    mode = cfg.get("mode", "wifi_sta")
    if mode == "lan":
        try:
            ip = net_obj.ifconfig()[0]
            if ip and ip != "0.0.0.0":
                return net_obj, ip
        except Exception:
            pass
        print("BOARD_LOG 检测到有线网断开，正在重新获取 DHCP...")
        return connect_wired_lan(cfg.get("timeout_s", 10))

    if mode == "wifi_ap":
        try:
            if net_obj is not None and net_obj.active():
                ip = net_obj.ifconfig()[0]
                if ip and ip != "0.0.0.0":
                    return net_obj, ip
        except Exception:
            pass
        print("BOARD_LOG 检测到自建热点异常，正在重启热点...")
        return start_wifi_ap(cfg.get("ap_ssid", "K230_Embryo"), cfg.get("ap_password"))

    # wifi_sta mode
    try:
        if net_obj is not None and net_obj.isconnected():
            ip = net_obj.ifconfig()[0]
            if ip and ip != "0.0.0.0":
                return net_obj, ip
    except Exception:
        pass
    print("BOARD_LOG 检测到 Wi-Fi (STA) 断开，正在自动重连:", cfg.get("ssid", ""))
    try:
        if net_obj is not None:
            net_obj.disconnect()
    except Exception:
        pass
    time.sleep(0.5)
    return connect_wifi_sta(cfg["ssid"], cfg["password"], cfg.get("timeout_s", 15))


if __name__ == "__main__":
    ensure_network()
