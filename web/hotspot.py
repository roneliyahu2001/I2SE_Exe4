"""The laptop's own Wi-Fi network for the phone (Windows Mobile Hotspot).

The car's Wi-Fi accepts one device only, and that is the laptop. With the hotspot the laptop stays on the car's
Wi-Fi and opens a second network at the same time; the phone joins that one and never talks to the car itself.
The name and the password are the ones saved in Windows (Settings > Network > Mobile hotspot).
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
from typing import Any

HOTSPOT_IP = "192.168.137.1"  # Windows always gives itself this address on its hotspot

_COMMON = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[void][Windows.Networking.Connectivity.NetworkInformation, Windows.Networking.Connectivity, ContentType=WindowsRuntime]
[void][Windows.Networking.NetworkOperators.NetworkOperatorTetheringManager, Windows.Networking.NetworkOperators, ContentType=WindowsRuntime]
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
  $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' } | Select-Object -First 1
function Wait-Tethering($op) {
  $t = $asTask.MakeGenericMethod([Windows.Networking.NetworkOperators.NetworkOperatorTetheringOperationResult]).Invoke($null, @($op))
  if (-not $t.Wait(15000)) { throw 'timeout' }
  $t.Result
}
# connected networks first: the car's Wi-Fi has no internet, which is fine
$all = @([Windows.Networking.Connectivity.NetworkInformation]::GetConnectionProfiles() | Where-Object { $_.GetNetworkConnectivityLevel() -ne 'None' } |
  Sort-Object { -not $_.IsWlanConnectionProfile })
"""

_START = _COMMON + r"""
$err = 'the laptop is not connected to any network'
foreach ($p in $all) {
  try {
    $m = [Windows.Networking.NetworkOperators.NetworkOperatorTetheringManager]::CreateFromConnectionProfile($p)
    $mine = $m.TetheringOperationalState -ne 'On'
    if ($mine) {
      $r = Wait-Tethering $m.StartTetheringAsync()
      if ($r.Status -ne 'Success') { $err = "$($r.Status) $($r.AdditionalErrorMessage)"; continue }
    }
    $c = $m.GetCurrentAccessPointConfiguration()
    @{ ok = $true; started = $mine; ssid = $c.Ssid; password = $c.Passphrase } | ConvertTo-Json -Compress
    exit 0
  } catch { $err = $_.Exception.Message }
}
@{ ok = $false; error = $err } | ConvertTo-Json -Compress
"""

_STOP = _COMMON + r"""
foreach ($p in $all) {
  $m = [Windows.Networking.NetworkOperators.NetworkOperatorTetheringManager]::CreateFromConnectionProfile($p)
  if ($m.TetheringOperationalState -eq 'On') { [void](Wait-Tethering $m.StopTetheringAsync()) }
  break
}
@{ ok = $true } | ConvertTo-Json -Compress
"""


def _run(script: str) -> dict[str, Any]:
    if sys.platform != "win32":
        return {"ok": False, "error": "only available on Windows; open a hotspot in the system settings instead"}
    try:
        done = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", "-"], input=script + "\n\n",
                              capture_output=True, encoding="utf-8", errors="replace", timeout=60)
        lines = [line for line in done.stdout.splitlines() if line.startswith("{")]
        return json.loads(lines[-1]) if lines else {"ok": False, "error": done.stderr.strip()[:300] or "no answer from Windows"}
    except (OSError, ValueError, subprocess.TimeoutExpired) as e:
        return {"ok": False, "error": str(e)[:300]}


def start_hotspot() -> dict[str, Any]:
    """``ok, started, ssid, password`` or ``ok=False, error``. ``started`` is False if it was already on."""
    return _run(_START)


def wait_for_address(seconds: float = 20.0) -> bool:
    """Windows needs a few seconds to give the hotspot its address."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.bind((HOTSPOT_IP, 0))
            return True
        except OSError:
            time.sleep(0.5)
    return False


def stop_hotspot() -> dict[str, Any]:
    return _run(_STOP)


def wifi_qr_text(ssid: str, password: str) -> str:
    """Text of a QR code that makes a phone join the network."""
    def esc(s: str) -> str:
        return "".join("\\" + c if c in '\\;,:"' else c for c in s)

    return f"WIFI:T:WPA;S:{esc(ssid)};P:{esc(password)};;"
