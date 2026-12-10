# Smart Traffic Signal System

AI-Based Adaptive Smart Traffic Signal System with Emergency Vehicle Priority.

## Setup (Windows PowerShell)

```powershell
cd C:\Users\adwai\OneDrive\Desktop\smart_traffic_system
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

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
