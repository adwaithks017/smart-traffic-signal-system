"""Generates diagram.json (cross layout). Run: python esp32_sim/gen_diagram.py"""
import json
from pathlib import Path

parts = [
    {"type": "wokwi-esp32-devkit-v1", "id": "esp", "top": 0, "left": 0, "attrs": {}},
    {"type": "board-ssd1306", "id": "oled", "top": 130, "left": 150,
     "attrs": {"i2cAddress": "0x3c"}},
]
conns = [
    ["esp:TX0", "$serialMonitor:RX", "", []],
    ["esp:RX0", "$serialMonitor:TX", "", []],
    ["oled:SDA", "esp:D21", "green", ["v0"]],
    ["oled:SCL", "esp:D22", "purple", ["v0"]],
    ["oled:VCC", "esp:3V3", "red", ["v0"]],
    ["oled:GND", "esp:GND.2", "black", ["v0"]],
]
# approach -> (origin left, origin top, {colour: pin})
approaches = {
    "N": (-40, -190, {"red": "D13", "yellow": "D12", "green": "D14"}),
    "S": (-40, 330, {"red": "D27", "yellow": "D26", "green": "D25"}),
    "E": (330, 60, {"red": "D33", "yellow": "D32", "green": "D15"}),
    "W": (-330, 60, {"red": "D4", "yellow": "RX2", "green": "TX2"}),
}
wire_colour = {"red": "red", "yellow": "gold", "green": "green"}
for lane, (ox, oy, pins) in approaches.items():
    for i, colour in enumerate(("red", "yellow", "green")):
        x = ox + i * 45
        led, res = f"led{lane}{colour[0].upper()}", f"r{lane}{colour[0].upper()}"
        parts.append({"type": "wokwi-led", "id": led, "top": oy, "left": x,
                      "attrs": {"color": colour, "label": f"{lane} {colour}"}})
        parts.append({"type": "wokwi-resistor", "id": res, "top": oy + 70,
                      "left": x - 25, "rotate": 90, "attrs": {"value": "220"}})
        conns.append([f"esp:{pins[colour]}", f"{res}:1", wire_colour[colour], ["v0"]])
        conns.append([f"{res}:2", f"{led}:A", wire_colour[colour], ["v0"]])
        conns.append([f"{led}:C", "esp:GND.1", "black", ["v0"]])
diagram = {"version": 1, "author": "smart-traffic-system", "editor": "wokwi",
           "parts": parts, "connections": conns, "dependencies": {}}
Path(__file__).with_name("diagram.json").write_text(json.dumps(diagram, indent=2) + "\n")
print("wrote diagram.json with", len(parts), "parts")
