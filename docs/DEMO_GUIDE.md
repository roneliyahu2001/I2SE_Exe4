# Live Class Demo & Race-Day Runbook

A step-by-step **under-5-minute** checklist for setting up, calibrating, racing, and exporting the mandatory 3-file recording bundle on race day—usable by any team member from a laptop + smartphone.

---

## 1. Pre-Flight Network Connection (60 seconds)

1. **Power on the Mini Wi-Fi FPV RC Car** and place it **wheels-off-ground** (on a small box/stand or held gently) during initial power-up.
2. **Connect the Laptop to the Car Wi-Fi AP** (default car IP: `172.16.11.1`, RTSP: `rtsp://172.16.11.1/live/ch00_1`, UDP port: `23458`).
   - *Smartphone:* do **not** connect it to the car's Wi-Fi, which accepts one device only. It gets its own network in step 2.
3. **Verify Real Hardware Mode:** In `config/default.yaml`, `mock_mode` defaults to `true` for safe offline testing. For the physical car:
   - Either uncheck **"Mock hardware"** in the smartphone Web UI under **Live RC Car**, **or**
   - Run via CLI with `--real`: `python3 -m src.cli live --real --duration 60`.

---

## 2. Launch the Smartphone Race-Control App (15 seconds)

**The web app is the recommended way to run the demo.** From the repository root on the laptop, which is already on the car's Wi-Fi:

```bash
# Windows (PowerShell)
.venv\Scripts\python.exe -m src.cli web --hotspot
# macOS / Linux: no --hotspot; use the browser on the laptop
source .venv/bin/activate && python3 -m src.cli web
```

1. Scan the **first QR code** with the phone: it joins the laptop's own Wi-Fi. If it says "no internet", stay connected. Do this within about 5 minutes, since Windows may switch off an unused hotspot.
2. Scan the **second QR code** (`http://192.168.137.1:8000`): it opens **Ex4 Race Control** (zero app install, mobile-first dark UI with a giant red **E-STOP** button at thumb height).
3. `Ctrl+C` on the laptop stops the car, ends the app and switches the hotspot off.

- **Without the car** (simulator, videos): leave out `--hotspot`, put laptop and phone on the same Wi-Fi and scan the one QR code.
- **Without a phone:** open `http://127.0.0.1:8000` on the laptop.

---

## 3. 30-Second Race-Day Calibration & Pulse Test Checklist

Before placing the car on the live track, open the **Mode** card → select **Live RC Car** (uncheck *Mock hardware*), then expand **Race-Day Calibration**:

1. **Track mat:** leave on **auto**. The detector votes from the first frames and keeps its choice once it has traced a lane. If the overlay's status line names the wrong mat (`WHITE-BOARD`, `PINK-MAT`, `DARK-MAT`), choose it here; it applies to the next race.
2. **Steering direction** (`Test Left` / `Test Right`): the front wheels go fully to that side for 1 s, without throttle, then back. *If they go the other way:* turn on **Invert steering**, tap **Apply**, test again.
3. **Straight run** (`Gentle Forward`): put the car on a straight. It rolls for 1 s at the slowest autonomous speed (never above `0xA0`) and must stay straight.
   - *It hums but does not move:* raise the slowest speed (**Autonomous Speed**, min) by 1-2 bytes.
   - *It drifts:* change **Steering trim** by 1-2 (more negative = more left). The saved default is **-5**, the best value of 23 Dec 2026. Trim moves only straight-ahead; both full locks stay.
4. **Speed window** (**Autonomous Speed**): tightest corners get the min byte, straights the max byte. **Settings of the filmed races:** white board (easy course) **14-20 %** (bytes 146-153), pink mat (difficult course) **13-15 %** (bytes 145-147), steering trim **-5** on both. Raise the max by 1-2 only after clean laps. It can be moved during a race.
5. **Reverse recovery** stays **off** for a graded run: the car then never drives backwards.

**Measuring the turning circle:** in manual drive hold **Shift** with `A` / `D`. Without Shift the keys stop at 88 % wheel, about three quarters of the lock.

**Steering range by course:**

| Course | `steering_min_byte` / `steering_max_byte` | Why |
| :--- | :--- | :--- |
| Few sharp turns | **64/192** | gentler corrections; circle about 27 cm across. Used in the filmed white board race |
| Tight U-turns | **40/216** (saved default) | circle about 22 cm (estimate). Used in the filmed pink mat race |

If the car runs wide in a corner at 64/192, go to 48/208 and then 40/216. Try the range on the course before the race.

**Sharp mat: a tighter circle first.** The turning circle is set by `steering_min_byte` / `steering_max_byte` in `config/default.yaml` (restart the web app after a change). The saved default is **40/216**: about 22 cm across to the right (estimate). The three laps on the pink mat were driven with it. At 48/208 it was about 24 cm; the sharp mat's tightest hairpin needs 23 cm or less.
   - Still too wide: change both limits by the same amount, next step 32/224. Do not go to 0/255: the car then weaves on straights.
   - Tap `Test Left` / `Test Right`, then measure the circle with **Shift** + `D`. Aim for **22 cm**.
   - *The servo buzzes at full lock, or the circle does not get smaller:* go back one step. The servo is at its stop.
   - Drive the sharp mat at **13-15 %**. In the emulator 148-151 lost the last corner in 3 of 12 runs.

6. **Persist Settings:** Tap **`💾 Save Config`**: mat, trim and speed window are kept in `config/default.yaml` for the next runs.

---

## 4. Running the 1-Minute Recorded Autonomous Race

1. Place the car centered inside the lane behind the start line, pointing forward along the dashed centerline.
2. Confirm:
   - **`Record bundle (original.mp4 · overlay.mp4 · telemetry.csv)`** is **checked**.
   - **`Duration`** is set to **`60` s**.
3. Keep one thumb near the giant red **`E-STOP`** button and tap **`▶ Start Race`**.
4. **During the Race:**
   - Watch the live stream (**Vision Overlay** / **Raw Camera**), and **CV Vision View** to see the lines the detector uses, `Wheel (%)`, `Speed (%)`, `FPS`, `Conf (%)` badge, and `Timer`.
   - The race stops automatically at `60.0 s` (emitting a 10× stop+center UDP burst) and finalizes the recording bundle.
   - **Emergency Stop:** Tap **`E-STOP`** at any moment to latch an immediate 10× `0x80, 0x80` stop+center UDP burst over 0.5 s. Tap **`Clear`** on the red banner once the car is safely retrieved.

---

## 5. Showing a Video Without the Car

1. Choose **Video Replay**.
2. Pick a race from the list, or tap **⬆ Upload your own video** and choose a video filmed by the car's camera (MP4, MOV, AVI, MKV or WebM, up to 500 MB).
3. Tap **▶ Start Autonomous Race**. The lane centre, wheel and speed are drawn over the video; with *Record bundle* on, the three files are saved.

This needs neither the car nor its Wi-Fi. A video from above does not work: the program expects the view from the car. A script for the class demo is in [`FRAMEWORK_RESULTS.md`](FRAMEWORK_RESULTS.md#7-class-demo).

---

## 6. Verifying & Exporting the Mandatory 3-File Bundle

1. **One-Tap Phone Download:** Expand **Recordings** in the Web UI → tap **`↻ Refresh`** → tap **`⬇ ZIP`** next to the latest `web_live_car` (or `live_car`) run to download `<run_name>.zip` containing:
   - `original.mp4` — raw unmodified FPV camera video (`avc1` H.264)
   - `overlay.mp4` — yellow detected centerline, cyan lane borders, orange look-ahead point, and live Wheel/Speed/FPS HUD
   - `telemetry.csv` — exact `time,frame,wheel,speed` rows (1 row per frame, `wheel` ∈ `[0, 100]` with `50` = straight, `speed` ∈ `[0, 100]` forward-only)
2. **Quick CLI Sanity Check (Optional, 2 seconds on Laptop):**
   ```bash
   ls -lh runs/ | tail -n 5
   head -n 5 runs/<latest_run_folder>/telemetry.csv
   ```

---

## 7. Fast Troubleshooting

| Symptom | Cause | Immediate Fix |
| :--- | :--- | :--- |
| `[live] Car not reachable... Falling back to MOCK` | Laptop Wi-Fi disconnected from car AP (`172.16.11.1`) | Reconnect laptop Wi-Fi to the car's network; verify `ping 172.16.11.1`. |
| The phone cannot open the page | It is not on the laptop's Wi-Fi, or an old QR code was scanned | Real car: start with `--hotspot` and scan both codes, the first one first. Otherwise: same Wi-Fi for both, mobile data and VPN off, scan the last code printed. |
| `Could not open it` after `--hotspot` | Windows refused the hotspot | Connect the laptop to the car's Wi-Fi and start again, or switch on *Mobile hotspot* in the Windows settings. Fallback: `http://127.0.0.1:8000` on the laptop. |
| Car turns right when lane curves left | Servo mounted the other way round on that car unit | Check **`Invert steering`** in Calibration → **`💾 Save Config`**. |
| Car stops suddenly mid-run (`watchdog=TRIPPED`) | Wi-Fi RTSP video stalled for `> 0.5 s` (safety watchdog worked as designed) | Move laptop closer to track center for stronger Wi-Fi RSSI, then restart race. |
| `Start Race` button disabled | **`E-STOP`** latch is active from previous stop | Tap **`Clear`** on the red `E-STOP LATCHED` banner. |
| Slight S-weaving on high-speed straightaway | Straight ceiling slightly fast for floor grip / Wi-Fi lag | Lower the max of **Autonomous Speed** by 1-2 bytes. |
| Lag or skipped frames in the diagnostics block | Laptop on battery (Windows slows it down) or busy | Plug it in, close other programs. |
| Car stops and does not start again | The lane is out of view for more than 0.4 s | Put the car back on the lane; it drives on after three good frames. |
