"""
Real system statistics for the JARVIS HUD (CPU, RAM, disk, network).

Uses psutil to read the actual numbers from your computer - nothing here is
estimated or simulated. The frontend polls /api/system-stats about once a
second and draws whatever this returns.
"""

import threading
import time

import psutil

_lock = threading.Lock()

# Prime psutil's CPU counter: the first cpu_percent(interval=None) call always
# returns 0.0, so do it once at import time and every later call is a real
# measurement since the previous call.
psutil.cpu_percent(interval=None)

_io = psutil.net_io_counters()
_prev = {"t": time.time(), "sent": _io.bytes_sent, "recv": _io.bytes_recv}
_last_rates = {"down": 0.0, "up": 0.0}


def _network_rates():
    """Bytes/second down and up since the previous call (all adapters)."""
    with _lock:
        now = time.time()
        io = psutil.net_io_counters()
        dt = now - _prev["t"]
        # Ignore calls that land too close together (e.g. two open tabs) so
        # we never divide by a tiny interval and show a wild spike.
        if dt >= 0.4:
            _last_rates["down"] = max(0.0, (io.bytes_recv - _prev["recv"]) / dt)
            _last_rates["up"] = max(0.0, (io.bytes_sent - _prev["sent"]) / dt)
            _prev.update(t=now, sent=io.bytes_sent, recv=io.bytes_recv)
        return _last_rates["down"], _last_rates["up"]


def _online() -> bool:
    try:
        return any(
            s.isup for name, s in psutil.net_if_stats().items()
            if not name.lower().startswith(("lo", "loopback"))
        )
    except Exception:
        return True


def get_stats(disk_path: str) -> dict:
    vm = psutil.virtual_memory()
    try:
        du = psutil.disk_usage(disk_path)
        disk = {
            "disk_used": du.used,
            "disk_total": du.total,
            "disk_free": du.free,
            "disk_percent": du.percent,
        }
    except Exception:
        disk = {"disk_used": None, "disk_total": None, "disk_free": None, "disk_percent": None}

    down, up = _network_rates()
    boot = psutil.boot_time()

    return {
        "cpu_percent": psutil.cpu_percent(interval=None),
        "cpu_cores": psutil.cpu_count(logical=True),
        "ram_used": vm.total - vm.available,
        "ram_total": vm.total,
        "ram_percent": vm.percent,
        **disk,
        "net_down_bps": down,
        "net_up_bps": up,
        "net_online": _online(),
        "boot_time": boot,
        "uptime_s": time.time() - boot,
    }
