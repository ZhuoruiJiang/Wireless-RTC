"""Windows-side helpers for the payload sweep: first-hop ping, environment snapshots,
WLAN event log. Nothing here needs administrator rights, and nothing triggers a
Wi-Fi scan during measurement (the BSSID list is read before and after only)."""
import csv
import ctypes
import json
import platform
import re
import socket
import struct
import subprocess
import threading
import time

from wireless_rtc.network.wifi import decode_console

PING_FIELDS = ["seq", "target", "send_monotonic_ns", "send_perf_ns", "status", "rtt_ms", "icmp_rtt_ms", "error"]


def _run(command, timeout=20):
    try:
        result = subprocess.run(command, capture_output=True, timeout=timeout,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return decode_console(result.stdout) + decode_console(result.stderr)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"<{type(exc).__name__}: {exc}>"


def powershell(script, timeout=20):
    return _run(["powershell", "-NoProfile", "-Command", script], timeout)


def default_gateway():
    """IPv4 next hop of the preferred default route, or None."""
    if platform.system() != "Windows":
        return None
    out = powershell("(Get-NetRoute -DestinationPrefix 0.0.0.0/0 -ErrorAction SilentlyContinue | "
                     "Sort-Object -Property RouteMetric,InterfaceMetric | Select-Object -First 1).NextHop").strip()
    try:
        socket.inet_aton(out)
        return out
    except OSError:
        return None


def environment_snapshot():
    """Text snapshot of power, adapter and routing state (outside measurement)."""
    if platform.system() != "Windows":
        return dict(platform=platform.platform())
    sections = {
        "power_scheme": _run(["powercfg", "/getactivescheme"]),
        "on_ac_power": powershell("(Get-CimInstance Win32_Battery | Select-Object -First 1).BatteryStatus "
                                  "# 2 = on AC; empty = no battery"),
        "wlan_interfaces": _run(["netsh", "wlan", "show", "interfaces"]),
        "visible_bssids_cached": _run(["netsh", "wlan", "show", "networks", "mode=bssid"]),
        "wifi_adapter_advanced": powershell(
            "Get-NetAdapter -Physical | Where-Object {$_.MediaType -match '802.11' -or $_.Name -match 'Wi-?Fi|WLAN'} | "
            "ForEach-Object { $_.Name + ' | ' + $_.InterfaceDescription + ' | driver ' + $_.DriverVersion; "
            "Get-NetAdapterAdvancedProperty -Name $_.Name | ForEach-Object { '  ' + $_.DisplayName + ' = ' + $_.DisplayValue } }"),
        "ip_configuration": powershell("Get-NetIPConfiguration | Format-List | Out-String -Width 200"),
        "default_gateway": default_gateway() or "",
    }
    return sections


def wlan_events(since_ms):
    """WLAN AutoConfig log (connects, disconnects, roams) for the last `since_ms` milliseconds."""
    if platform.system() != "Windows":
        return ""
    query = f"*[System[TimeCreated[timediff(@SystemTime) <= {int(since_ms)}]]]"
    text = _run(["wevtutil", "qe", "Microsoft-Windows-WLAN-AutoConfig/Operational", f"/q:{query}", "/f:text"], 60)
    return redact(text)


class _IpOptions(ctypes.Structure):
    _fields_ = [("Ttl", ctypes.c_ubyte), ("Tos", ctypes.c_ubyte), ("Flags", ctypes.c_ubyte),
                ("OptionsSize", ctypes.c_ubyte), ("OptionsData", ctypes.c_void_p)]


class _EchoReply(ctypes.Structure):
    _fields_ = [("Address", ctypes.c_ulong), ("Status", ctypes.c_ulong), ("RoundTripTime", ctypes.c_ulong),
                ("DataSize", ctypes.c_ushort), ("Reserved", ctypes.c_ushort), ("Data", ctypes.c_void_p),
                ("Options", _IpOptions)]


class IcmpPinger:
    """ICMP echo via iphlpapi.IcmpSendEcho (no administrator rights needed).

    Pings `target` every `interval_ms` on a background thread and writes one row per
    echo. Pinging the default gateway isolates the Wi-Fi hop from the campus/SSH
    path. Routers may answer ICMP slowly or rate-limit it; compare distributions,
    not single values."""

    def __init__(self, path, target, interval_ms=100, timeout_ms=1000):
        self.path, self.target, self.interval_ms, self.timeout_ms = path, target, interval_ms, timeout_ms
        self.enabled = platform.system() == "Windows" and target is not None
        self.stop = threading.Event()
        self.paused = threading.Event()  # set: send nothing (e.g. while measuring idle cadence)

    @staticmethod
    def responds(target, attempts=3, timeout_ms=1000):
        """True if `target` (IPv4 address) answers at least one ICMP echo."""
        if platform.system() != "Windows" or target is None:
            return False
        api = ctypes.windll.iphlpapi
        api.IcmpCreateFile.restype = ctypes.c_void_p
        api.IcmpSendEcho.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_char_p, ctypes.c_ushort,
                                     ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong]
        api.IcmpCloseHandle.argtypes = [ctypes.c_void_p]
        handle = api.IcmpCreateFile()
        try:
            probe = IcmpPinger(None, target, timeout_ms=timeout_ms)
            address = struct.unpack("<I", socket.inet_aton(target))[0]
            buffer = ctypes.create_string_buffer(ctypes.sizeof(_EchoReply) + 96)
            return any(probe._echo(handle, address, b"x" * 32, buffer)[0] == 0 for _ in range(attempts))
        finally:
            api.IcmpCloseHandle(handle)

    def _echo(self, handle, address, data, buffer):
        api = ctypes.windll.iphlpapi
        count = api.IcmpSendEcho(handle, address, data, len(data), None, buffer, len(buffer), self.timeout_ms)
        if not count:
            return None, None
        reply = _EchoReply.from_buffer(buffer)
        return (reply.Status, reply.RoundTripTime)

    def _run(self):
        api = ctypes.windll.iphlpapi
        api.IcmpCreateFile.restype = ctypes.c_void_p
        api.IcmpSendEcho.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_char_p, ctypes.c_ushort,
                                     ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong]
        api.IcmpCloseHandle.argtypes = [ctypes.c_void_p]
        handle = api.IcmpCreateFile()
        address = struct.unpack("<I", socket.inet_aton(self.target))[0]
        data = b"wireless-rtc-ping-32bytes-payload"[:32]
        buffer = ctypes.create_string_buffer(ctypes.sizeof(_EchoReply) + len(data) + 64)
        started = time.perf_counter_ns()
        seq = 0
        try:
            while not self.stop.is_set():
                deadline = started + seq * self.interval_ms * 1e6
                remaining = (deadline - time.perf_counter_ns()) / 1e9
                if remaining > 0 and self.stop.wait(remaining):
                    break
                if self.paused.is_set():
                    seq += 1
                    continue
                row = dict(seq=seq, target=self.target, send_monotonic_ns=time.monotonic_ns(),
                           send_perf_ns=time.perf_counter_ns(), error="")
                status, icmp_rtt = self._echo(handle, address, data, buffer)
                elapsed = (time.perf_counter_ns() - row["send_perf_ns"]) / 1e6
                if status == 0:
                    row.update(status="ok", rtt_ms=elapsed, icmp_rtt_ms=icmp_rtt)
                else:
                    row.update(status="timeout" if status is None else "error",
                               error="" if status is None else f"IP status {status}")
                self.writer.writerow(row)
                seq += 1
                if seq % 50 == 0:
                    self.file.flush()
                # If an echo took longer than the interval, skip the missed slots.
                seq = max(seq, int((time.perf_counter_ns() - started) / (self.interval_ms * 1e6)))
        finally:
            api.IcmpCloseHandle(handle)

    def __enter__(self):
        if self.enabled:
            self.file = self.path.open("w", newline="", encoding="utf-8")
            self.writer = csv.DictWriter(self.file, fieldnames=PING_FIELDS)
            self.writer.writeheader()
            self.thread = threading.Thread(target=self._run, name="icmp-ping", daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *exc):
        if self.enabled:
            self.stop.set()
            self.thread.join(timeout=self.timeout_ms / 1000 + 2)
            self.file.flush()
            self.file.close()


_PRIVATE_LINE = re.compile(r"(physical address|物理地址|computername|computer:|user name|user:|用户|identity|身份|"
                           r"guid|mac address|mac 地址|mac地址|hostname|计算机)", re.IGNORECASE)


_IDENTIFIERS = None


def _local_identifiers():
    """This computer's adapter MAC addresses, host name and user name (scrubbed everywhere)."""
    global _IDENTIFIERS
    if _IDENTIFIERS is None:
        import getpass
        found = set()
        if platform.system() == "Windows":
            for mac in powershell("(Get-NetAdapter -IncludeHidden -ErrorAction SilentlyContinue).MacAddress").split():
                mac = mac.strip().lower().replace("-", ":")
                if re.fullmatch(r"([0-9a-f]{2}:){5}[0-9a-f]{2}", mac):
                    found |= {mac, mac.replace(":", "-")}
        for name in (socket.gethostname(), getpass.getuser()):
            if name and len(name) >= 3:
                found.add(name.lower())
        _IDENTIFIERS = sorted(found, key=len, reverse=True)
    return _IDENTIFIERS


def redact(text):
    """Remove what identifies the laptop or the user: lines labelled as adapter MAC/GUID,
    computer, user or 802.1X identity, and this computer's MAC addresses, host name and
    user name wherever they appear. Access-point BSSIDs and SSIDs are kept."""
    text = "\n".join("<redacted>" if _PRIVATE_LINE.search(line) else line for line in text.splitlines())
    for identifier in _local_identifiers():
        text = re.sub(re.escape(identifier), "<redacted>", text, flags=re.IGNORECASE)
    return text


def write_snapshot(path, sections):
    clean = {k: redact(v) if isinstance(v, str) else v for k, v in sections.items()}
    path.write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")


def resolve_ipv4(host):
    try:
        return socket.gethostbyname(host)
    except OSError:
        return None


def route_snapshot(server_ip):
    """Interface and next hop Windows uses for the server, the first six hops, and the
    laptop's SSH connections (shows IPv4 vs IPv6 and the local interface address)."""
    if platform.system() != "Windows" or server_ip is None:
        return ""
    route = powershell(f"Find-NetRoute -RemoteIPAddress {server_ip} | Format-List | Out-String -Width 200")
    hops = _run(["tracert", "-d", "-h", "6", "-w", "500", server_ip], 90)
    ssh = powershell("Get-NetTCPConnection -RemotePort 22 -State Established -ErrorAction SilentlyContinue | "
                     "Format-Table -AutoSize LocalAddress,LocalPort,RemoteAddress,RemotePort,OwningProcess | Out-String -Width 200")
    return route + "\n" + hops + "\nSSH connections:\n" + ssh


def pick_ping_targets(server_ip, max_hops=6):
    """Responsive ICMP targets: the first answering router on the path to the server
    (just behind the Wi-Fi hop; campus gateways often ignore echo) and the server."""
    import re
    targets = {}
    if platform.system() != "Windows" or server_ip is None:
        return targets
    hops = _run(["tracert", "-d", "-h", str(max_hops), "-w", "500", server_ip], 90)
    for line in hops.splitlines():
        match = re.match(r"^\s*(\d+)\s+.*?(\d+\.\d+\.\d+\.\d+)\s*$", line)
        if match and match.group(2) != server_ip and IcmpPinger.responds(match.group(2)):
            targets[f"hop{match.group(1)}"] = match.group(2)
            break
    if IcmpPinger.responds(server_ip):
        targets["server"] = server_ip
    return targets
