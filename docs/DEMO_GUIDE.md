# Live Class Demo & Race-Day Runbook

A step-by-step **under-5-minute** checklist for setting up, calibrating, racing, and exporting the mandatory 3-file recording bundle on race day—usable by any team member from a laptop + smartphone.

---

## 1. Pre-Flight Network Connection (60 seconds)

1. **Power on the Mini Wi-Fi FPV RC Car** and place it **wheels-off-ground** (on a small box/stand or held gently) during initial power-up.
2. **Connect the Laptop to the Car Wi-Fi AP** (default car IP: `172.16.11.1`, RTSP: `rtsp://172.16.11.1/live/ch00_1`, UDP port: `23458`).
   - *Tip (Smartphone Access):* Connect your smartphone to the **same Wi-Fi network** as the laptop (either the car's Wi-Fi AP if it allows 2 clients, or your laptop's Internet Sharing / local hotspot if bridging). You can also open `http://127.0.0.1:8000` directly on the laptop browser at any time.
3. **Verify Real Hardware Mode:** In `config/default.yaml`, `mock_mode` defaults to `true` for safe offline testing. For the physical car:
   - Either uncheck **"Mock hardware"** in the smartphone Web UI under **Live RC Car**, **or**
   - Run via CLI with `--real`: `python3 -m src.cli live --real --duration 60`.

---

## 2. Launch the Smartphone Race-Control App (15 seconds)

From the repository root on the laptop:

```bash
source .venv/bin/activate
python3 -m src.cli web
```

- The terminal prints the detected **LAN URL** (e.g., `http://192.168.x.x:8000`) and a scannable **ASCII QR code**.
- Scan the QR code with your phone camera to open **Ex4 Race Control** (zero app install, mobile-first dark UI with a giant red **E-STOP** button at thumb height).

---

## 3. 30-Second Race-Day Calibration & Pulse Test Checklist

Before placing the car on the live track, open the **Mode** card → select **Live RC Car** (uncheck *Mock hardware*), then expand **Race-Day Calibration**:

1. **Track Polarity (`Polarity`):**
   - Leave on **`auto`** (auto-detects dark printed asphalt mat vs. white marker board), or lock explicitly to `dark_road` / `light_road` for guaranteed zero-frame startup lock on a known track.
2. **Steering Direction Check (`Test Left` / `Test Right`):**
   - Tap **`⟲ Test Left`** — front wheels should flick **left** for 0.35 s (zero throttle).
   - Tap **`Test Right ⟳`** — front wheels should flick **right** for 0.35 s.
   - *If inverted:* Toggle **`Invert steering`** ON, tap **`Apply`**, and re-test.
3. **Minimum Move Throttle & Straight Trim (`Gentle Forward`):**
   - Place the car on a safe straight patch of the track surface and tap **`Gentle Forward`**.
   - *If motor hums without rolling:* Increase **`Throttle min move (byte)`** by `+2` (e.g., `148 → 150 → 152`) until the car cleanly overcomes static friction.
   - *If the car drifts slightly left/right when rolling straight:* Adjust **`Steering trim`** (`-15%` to `+15%`) until a `Gentle Forward` pulse tracks dead straight. The car of the 21 Dec 2026 runs needs **`-8`** (saved as the default). Trim moves only straight-ahead; both full locks stay.
   - *Speed ceiling:* Start at **`148`–`152`** (`0x94`–`0x98`). After clean laps raise **`Throttle max (byte)`** by 2 at a time.
4. **Persist Settings:** Tap **`💾 Save Config`** so your calibrated parameters are saved directly into `config/default.yaml`.

---

## 4. Running the 1-Minute Recorded Autonomous Race

1. Place the car centered inside the lane behind the start line, pointing forward along the dashed centerline.
2. Confirm:
   - **`Record bundle (original.mp4 · overlay.mp4 · telemetry.csv)`** is **checked**.
   - **`Duration`** is set to **`60` s**.
3. Keep one thumb near the giant red **`E-STOP`** button and tap **`▶ Start Race`**.
4. **During the Race:**
   - Watch the live MJPEG stream (**Overlay** / **Original** toggle), `Wheel (%)`, `Speed (%)`, `FPS`, `Conf (%)` badge, and `Timer`.
   - The race stops automatically at `60.0 s` (emitting a 10× stop+center UDP burst) and finalizes the recording bundle.
   - **Emergency Stop:** Tap **`E-STOP`** at any moment to latch an immediate 10× `0x80, 0x80` stop+center UDP burst over 0.5 s. Tap **`Clear`** on the red banner once the car is safely retrieved.

---

## 5. Verifying & Exporting the Mandatory 3-File Bundle

1. **One-Tap Phone Download:** Expand **Recordings** in the Web UI → tap **`↻ Refresh`** → tap **`⬇ ZIP`** next to the latest `web_live_car` (or `live_car`) run to download `<run_name>.zip` containing:
   - `original.mp4` — raw unmodified FPV camera video (`avc1` H.264)
   - `overlay.mp4` — yellow detected centerline, cyan barrier boundaries, orange lookahead target, and live Wheel/Speed/FPS HUD
   - `telemetry.csv` — exact `time,frame,wheel,speed` rows (1 row per frame, `wheel` ∈ `[0, 100]` with `50` = straight, `speed` ∈ `[0, 100]` forward-only)
2. **Quick CLI Sanity Check (Optional, 2 seconds on Laptop):**
   ```bash
   ls -lh runs/ | tail -n 5
   head -n 5 runs/<latest_run_folder>/telemetry.csv
   ```

---

## 6. Fast Troubleshooting

| Symptom | Cause | Immediate Fix |
| :--- | :--- | :--- |
| `[live] Car not reachable... Falling back to MOCK` | Laptop Wi-Fi disconnected from car AP (`172.16.11.1`) | Reconnect laptop Wi-Fi to the car's network; verify `ping 172.16.11.1`. |
| Car turns right when lane curves left | Physical servo polarity reversed on that car unit | Check **`Invert steering`** in Calibration → **`💾 Save Config`**. |
| Car stops suddenly mid-run (`watchdog=TRIPPED`) | Wi-Fi RTSP video stalled for `> 0.5 s` (safety watchdog worked as designed) | Move laptop closer to track center for stronger Wi-Fi RSSI, then restart race. |
| `Start Race` button disabled | **`E-STOP`** latch is active from previous stop | Tap **`Clear`** on the red `E-STOP LATCHED` banner. |
| Slight S-weaving on high-speed straightaway | Straight ceiling slightly fast for floor grip / Wi-Fi lag | Lower **`Throttle max (byte)`** by 2 (e.g., `154 → 152`) in Calibration. |
