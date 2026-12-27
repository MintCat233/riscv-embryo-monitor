# 放入 /sdcard/main.py 可实现 CanMV-K230-LP4 V3.0 脱离电脑独立上电自启
import sys, time
time.sleep(3)
if "/sdcard/embryo_demo" not in sys.path:
    sys.path.insert(0, "/sdcard/embryo_demo")
import board_agent_wifi
board_agent_wifi.run_agent()
