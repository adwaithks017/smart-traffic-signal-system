# Module 2: ESP32 Wokwi hardware simulation

Simulates the intersection controller: 12 LEDs (4 approaches x R/Y/G) plus a 128x64 SSD1306 OLED, driven by Contract B frames from `central_hub`.

| Approach | Red | Yellow | Green |
|----------|-----|--------|-------|
| North | GPIO 13 | GPIO 12 | GPIO 14 |
| South | GPIO 27 | GPIO 26 | GPIO 25 |
| East  | GPIO 33 | GPIO 32 | GPIO 15 |
| West  | GPIO 4  | GPIO 16 | GPIO 17 |

OLED: SDA = GPIO 21, SCL = GPIO 22 (address 0x3C).

Note: in Wokwi the DevKit v1 labels GPIO 16/17 as `RX2`/`TX2`, and the OLED part type is `board-ssd1306`.

Firmware behaviour: boots with all lanes RED; any valid frame sets the phase. If no valid frame arrives for 5 s (or only malformed ones), it falls back to all RED and the banner shows `FAILSAFE NO LINK`. Malformed lines are ignored. Parsing is as strict as `parse_signal_command` in `contracts/schemas.py` (REM 0..999, EMG/ACC 0 or 1, no spaces).

## Build (PowerShell, from the repo root)

Option A, Arduino CLI:

```powershell
cd esp32_sim
arduino-cli core install esp32:esp32
arduino-cli lib install "Adafruit GFX Library" "Adafruit SSD1306" "Adafruit BusIO"
arduino-cli compile --fqbn esp32:esp32:esp32doit-devkit-v1 --output-dir build .
```

Wokwi's `firmware`/`elf` in `wokwi.toml` default to `build/esp32.esp32.esp32doit-devkit-v1/...`. With `--output-dir build` the files land in `build/` as `sketch.ino.bin` and `sketch.ino.elf`; if so, edit the two paths in `wokwi.toml` to `build/sketch.ino.bin` and `build/sketch.ino.elf`. Omit `--output-dir` to use the default paths (Arduino CLI then writes to its own `build/<fqbn>` folder under the sketch).

Option B, PlatformIO:

```powershell
cd esp32_sim
pio run
```

Then in `wokwi.toml` use `.pio/build/esp32doit-devkit-v1/firmware.bin` and `.elf` (commented there).

## Run

1. Open the `esp32_sim` folder in VS Code and build the firmware.
2. Press F1, run **Wokwi: Start Simulator**. The RFC2217 server opens on port 4000.
3. In another terminal, start the hub (its `SERIAL_TARGET` defaults to `rfc2217://localhost:4000`, see `central_hub/main.py`), then send data:

```powershell
python -m uvicorn central_hub.main:app --port 8000
python contracts\mock_vision.py
```

Quick manual test without the hub:

```powershell
python -c "import serial; s=serial.serial_for_url('rfc2217://localhost:4000', baudrate=115200); s.write(b'<PHASE:EAST_GREEN,REM:18,EMG:0,ACC:0>\n'); s.close()"
```

`gen_diagram.py` regenerates `diagram.json` (cross layout) if you want to tweak positions.
