# Smart Traffic Signal System

AI-Based Adaptive Smart Traffic Signal System with Emergency Vehicle Priority.

## Architecture overview

```
 Module 5 vision (YOLOv8)                 Module 1 Central Hub (FastAPI)            Module 2 ESP32 (Wokwi)
 webcam / .mp4 / synthetic  --Contract A--> POST /api/traffic-state  --Contract B--> rfc2217://localhost:4000
 vision\run_vision.py        1 s HTTP POST   controller + forecaster    serial 115200   LEDs + OLED
        |                                      |        |   |
        | vision\latest_frame.jpg             |        |   +--> MySQL 9.5 (smart_traffic)
        +--------------------------------------+--------+------> Module 3 dashboard  http://localhost:8000/
                                               +--> Module 4 SUMO + MADDPG digital twin (phase policy)
```

| Module | Folder | What it does |
|--------|--------|--------------|
| 0 | `contracts/` | Frozen Contract A (vision to hub JSON) and Contract B (hub to ESP32 serial line), plus a mock vision sender |
| 1 | `central_hub/` | FastAPI decision hub, signal state machine, 5-minute forecaster, MySQL logging, serial bridge |
| 2 | `esp32_sim/` | ESP32 DevKit v1 firmware and Wokwi diagram (12 LEDs + OLED) |
| 3 | `dashboard/` | Light-mode web dashboard served by the hub, including the 4-Lane CCTV Grid |
| 4 | `digital_twin/` | SUMO-style two-intersection corridor with a PyTorch MADDPG policy |
| 5 | `vision/` | YOLOv8 detection, lane ROIs, queue/density, emergency and accident detection, Contract A poster |

There is no weather detection or weather timing logic anywhere in the system.

## Run the full system (Windows 11, PowerShell, from the repository root)

Open one PowerShell terminal per step. Activate the venv in each (`.\venv\Scripts\Activate.ps1`).

```powershell
# 1. Central hub + dashboard (port 8000). Needs .env with MYSQL_PASSWORD; falls back to memory if MySQL is down.
python -m uvicorn central_hub.main:app --host 0.0.0.0 --port 8000

# 2. ESP32 simulation: build the firmware (see esp32_sim\README.md), open the folder in VS Code,
#    run "Wokwi: Start Simulator". It exposes rfc2217://localhost:4000 for the hub.

# 3. Vision. No camera needed: the synthetic source renders moving 4-lane traffic.
python -m vision.run_vision --synthetic
#    Real sources:  python -m vision.run_vision --source 0            (webcam)
#                   python -m vision.run_vision --source traffic.mp4   (video file)

# 4. Open the dashboard
Start-Process http://localhost:8000/
```

Optional: `python -m digital_twin.train --episodes 50` trains the MADDPG policy the hub then loads automatically.
Run the whole test suite with `python -m pytest -q`.

## Setup (Windows PowerShell)

```powershell
cd C:\Users\adwai\OneDrive\Desktop\smart_traffic_system
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

`requirements.txt` includes `opencv-python` and `ultralytics` for Module 5. For the RTX 3050, install the CUDA build of
PyTorch first (pick your CUDA version at pytorch.org), then `pip install -r requirements.txt`; the vision module uses
`cuda` automatically when `torch.cuda.is_available()` and otherwise runs on CPU.

## Module 0: contracts

`contracts/schemas.py` holds the frozen contracts every module imports:

- **Contract A** (Vision -> Central Hub): `TrafficStatePayload`, posted every 1 s to `http://localhost:8000/api/traffic-state`.
- **Contract B** (Central Hub -> ESP32): `format_signal_command`, `encode_signal_command`, `parse_signal_command` for lines like `<PHASE:NORTH_GREEN,REM:18,EMG:0,ACC:0>\n` at 115200 baud over `rfc2217://localhost:4000`.

```python
from contracts.schemas import TrafficStatePayload, format_signal_command

payload = TrafficStatePayload.model_validate(request_json)
line = format_signal_command("NORTH_GREEN", 18, emg=False, acc=False)
```

### Mock vision sender

```powershell
python contracts\mock_vision.py           # interactive, posts every second
python contracts\mock_vision.py --once    # send one payload and exit
python contracts\mock_vision.py --verbose # also print the full JSON each tick
```

Keys: `1` normal traffic, `2` North rush hour, `3` ambulance on East, `4` accident on West, `0` clear flags, `h` menu, `q` quit.
If the hub is not running yet, the sender keeps going and reports `hub offline`.

## Module 1: Central Decision Hub

Files: `central_hub/main.py` (FastAPI app), `controller.py` (signal state machine), `forecaster.py` (RandomForest 5-min volume), `storage.py` (MySQL + in-memory fallback), `serial_bridge.py` (Contract B writer).

Create `.env` from the template (never commit it) and set your MySQL password:

```powershell
Copy-Item .env.example .env
notepad .env
python -m pip install -r requirements.txt
```

Run the hub, then the mock vision sender in a second terminal:

```powershell
python -m uvicorn central_hub.main:app --host 0.0.0.0 --port 8000
python contracts\mock_vision.py
```

Open `http://localhost:8000/api/dashboard-state` and `http://localhost:8000/api/logs`. Set `SERIAL_TARGET` at the top of `central_hub/main.py` (`rfc2217://localhost:4000` for Wokwi, `COM3` for hardware). If MySQL or Wokwi is down the hub keeps running and reconnects automatically. Tables `traffic_logs` and `emergency_events` are created on first connect.

Tests: `python -m pytest -q`

## Module 4: SUMO + MADDPG digital twin

`digital_twin/` is a two-intersection arterial corridor (`J1` four-way + `J2` downstream) with a
PyTorch MADDPG policy (decentralised actors, centralised critics, Polyak targets, replay buffer,
Gumbel-Softmax phase selection). There is no weather logic anywhere.

PowerShell commands, run from the repository root:

```powershell
pip install -r requirements.txt
python -m digital_twin.build_network            # writes digital_twin\net\*.xml, runs netconvert if SUMO is found
python -m digital_twin.build_network --check    # report what is missing
python -m digital_twin.train --episodes 50      # writes digital_twin\checkpoints\maddpg_actor.pt + training_metrics.json
python -m digital_twin.train --episodes 50 --backend analytical   # force the SUMO-free model
```

* SUMO is optional. Install Eclipse SUMO and set `$env:SUMO_HOME = 'C:\Program Files (x86)\Eclipse\Sumo'`
  (or `pip install eclipse-sumo traci libsumo`). `--backend auto` (default) uses SUMO when the network and
  bindings exist, otherwise the analytical queueing model; tests always use the analytical model.
* The central hub loads `digital_twin.inference.get_optimal_phase` automatically. It returns
  `(phase, green_seconds)`; emergency/accident overrides in `controller.py` always win. Without a trained
  checkpoint it uses a deterministic max-pressure prior policy. `*.pt` files are git-ignored.
* `GET /api/digital-twin/status` feeds the dashboard's SUMO Digital Twin tab (live episode reward, policy
  confidence, J1/J2 actions); `POST /api/digital-twin/reset` restarts the telemetry episode.

## Module 5: YOLOv8 vision pipeline

Files: `vision/lanes.py` (lane ROIs, pixel-to-metre scale, queue length, density), `vision/detector.py`
(Ultralytics YOLO wrapper, tracker, emergency and accident logic), `vision/run_vision.py` (live runner and CLI),
`vision/synthetic.py` (synthetic traffic), `vision/overlay.py` (annotated frames), `vision/lane_config.json`.

```powershell
python -m vision.run_vision --synthetic                      # no webcam, no model download
python -m vision.run_vision --source 0                       # webcam, yolov8n.pt (downloaded on first use)
python -m vision.run_vision --source traffic.mp4 --device cuda
python -m vision.run_vision --profile multi --source 0 --source 1 --source 2 --source 3   # 4 lane webcams/videos, N S E W
python -m vision.run_vision --synthetic --dry-run --max-seconds 10   # log payloads without posting
```

* **Contract A.** Every `--interval` seconds (default 1.0) it posts the frozen Contract A JSON
  (`timestamp`, `lanes.{N,S,E,W}.{count,queue_m,density}`, `emergency`, `accident`). The hub endpoint is
  `POST http://localhost:8000/api/traffic-state` (the `--url` default; the hub has no `/api/telemetry`).
* **Lane calibration.** `vision\lane_config.json` holds normalised polygons, stop line, far point and real length in
  metres per lane. Profile `quad` is one intersection feed; `multi` tiles four streams 2x2 (N, S / E, W). The
  defaults match the synthetic scene, so recalibrate the polygons for your own camera. `queue_m` is the stopped
  chain measured from the stop line; `density` is count divided by lane capacity (0.0 to 1.0).
* **Emergency.** A custom model (`--emergency-model`, labels such as ambulance, fire truck, police), a red/blue light-bar
  heuristic on car/bus/truck boxes, or the override `--force-emergency N|S|E|W`. A candidate must persist for a few
  frames and is held for a few seconds, so the flag does not flicker.
* **Accident.** Two or more vehicles in one lane that stay stationary *and* overlapping beyond a threshold
  (`accident_stationary_s`, `accident_persist_s`, `accident_overlap_iou` in `lane_config.json`). Ordinary red-light
  queues do not overlap, so they never trigger it. Override: `--force-accident`.
* **Hotkeys** (console or `--show` window): `1`-`4` select lane N/S/E/W, `e` ambulance, `a` accident, `c` clear, `q` quit.
  With `--synthetic` they inject real vehicles; with a camera they set override flags.
* **Dashboard feed.** The annotated frame (boxes, lane polygons, counts, `AMBULANCE` / `ACCIDENT` banners) is saved to
  `vision\latest_frame.jpg` (git-ignored) and served by the hub at `GET /api/vision/frame`; the 4-Lane CCTV Grid tab
  shows it while `run_vision` is running. `--serve-port 8001` also exposes `/snapshot.jpg` and `/stream.mjpg`.

Tests (`tests\test_vision.py`) need no webcam, GPU or model download.
