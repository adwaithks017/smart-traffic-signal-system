"""
Deterministic SUMO network builder for the J1 -> J2 arterial corridor.

Run from the repository root in PowerShell:
    python -m digital_twin.build_network
    python -m digital_twin.build_network --check      # validate only, never fails hard

Layout (metres, east is +x, north is +y)::

                 J1N (0,300)            J2N (300,300)
                      |                      |
    J1W (-300,0) --- J1 (0,0) ---300m--- J2 (300,0) --- J2E (600,0)
                      |                      |
                 J1S (0,-300)           J2S (300,-300)

The XML inputs are always (re)written. ``corridor.net.xml`` is produced by
``netconvert`` when it can be found (PATH, ``SUMO_HOME`` or the ``eclipse-sumo``
pip package); otherwise a clear message is printed and the analytical backend
of ``digital_twin.env`` is used instead. Demand is a fixed synthetic flow
table; there is no weather logic anywhere.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

NET_DIR = Path(__file__).resolve().parent / "net"

SIDES = ("N", "E", "S", "W")          # geometric order used for signal link indices
LANES = ("N", "S", "E", "W")          # Contract A lane order (also the phase order)
JUNCTIONS = ("J1", "J2")
EDGE_LENGTH_M = 300.0
SPEED_MPS = 13.89
YELLOW_S = 3
GREEN_S = 30

NODES = {
    "J1": (0.0, 0.0), "J2": (300.0, 0.0),
    "J1N": (0.0, 300.0), "J1S": (0.0, -300.0), "J1W": (-300.0, 0.0),
    "J2N": (300.0, 300.0), "J2S": (300.0, -300.0), "J2E": (600.0, 0.0),
}
# neighbour node of each junction on each side
NEIGHBOURS = {
    "J1": {"N": "J1N", "S": "J1S", "W": "J1W", "E": "J2"},
    "J2": {"N": "J2N", "S": "J2S", "E": "J2E", "W": "J1"},
}
# Fixed synthetic demand (veh/h) for each boundary origin, no weather multipliers.
ORIGIN_VPH = {"J1W": 420, "J2E": 390, "J1N": 210, "J1S": 180, "J2N": 190, "J2S": 170}
THROUGH_WEIGHT = 3.0  # arterial through movement J1W <-> J2E is weighted heavier
SIM_END_S = 3600
EMERGENCY_DEPARTURES = (("emg_a", "J1W", "J2E", 120), ("emg_b", "J2N", "J1S", 300))


def approach_edge(junction: str, lane: str) -> str:
    """Name of the edge entering ``junction`` from side ``lane``."""
    return f"{NEIGHBOURS[junction][lane]}_{junction}"


def exit_edge(junction: str, lane: str) -> str:
    """Name of the edge leaving ``junction`` toward side ``lane``."""
    return f"{junction}_{NEIGHBOURS[junction][lane]}"


def link_index(side: str, k: int) -> int:
    return SIDES.index(side) * 3 + k


def green_state(lane: Optional[str], char: str = "G") -> str:
    """12-character signal state: ``char`` on the three links of ``lane``, red elsewhere."""
    out = []
    for side in SIDES:
        out.extend([char if side == lane else "r"] * 3)
    return "".join(out)


def _routes() -> list[tuple[str, list[str], float, str]]:
    """(route id, edge list, weight, origin) for every origin/destination pair."""
    owner = {n: j for j, nb in NEIGHBOURS.items() for n in nb.values() if n not in JUNCTIONS}
    routes = []
    for origin in ORIGIN_VPH:
        for dest in ORIGIN_VPH:
            if origin == dest:
                continue
            jo, jd = owner[origin], owner[dest]
            if jo == jd:
                edges = [f"{origin}_{jo}", f"{jo}_{dest}"]
            else:
                edges = [f"{origin}_{jo}", f"{jo}_{jd}", f"{jd}_{dest}"]
            through = {origin, dest} == {"J1W", "J2E"}
            routes.append((f"r_{origin}_{dest}", edges, THROUGH_WEIGHT if through else 1.0, origin))
    return routes


def build_node_xml() -> str:
    rows = ['<?xml version="1.0" encoding="UTF-8"?>', "<nodes>"]
    for node, (x, y) in NODES.items():
        kind = "traffic_light" if node in JUNCTIONS else "priority"
        rows.append(f'    <node id="{node}" x="{x:.1f}" y="{y:.1f}" type="{kind}"/>')
    rows.append("</nodes>")
    return "\n".join(rows) + "\n"


def build_edge_xml() -> str:
    rows = ['<?xml version="1.0" encoding="UTF-8"?>', "<edges>"]
    for junction in JUNCTIONS:
        for side in SIDES:
            nb = NEIGHBOURS[junction][side]
            rows.append(f'    <edge id="{nb}_{junction}" from="{nb}" to="{junction}" numLanes="1" '
                        f'speed="{SPEED_MPS}" priority="2"/>')
            if nb not in JUNCTIONS:  # the J1<->J2 pair is written once, as each junction's inbound edge
                rows.append(f'    <edge id="{junction}_{nb}" from="{junction}" to="{nb}" numLanes="1" '
                            f'speed="{SPEED_MPS}" priority="2"/>')
    rows.append("</edges>")
    return "\n".join(rows) + "\n"


def build_connection_xml() -> str:
    rows = ['<?xml version="1.0" encoding="UTF-8"?>', "<connections>"]
    for junction in JUNCTIONS:
        for side in SIDES:
            exits = [s for s in SIDES if s != side]  # no U-turns
            for k, out_side in enumerate(exits):
                rows.append(
                    f'    <connection from="{approach_edge(junction, side)}" '
                    f'to="{exit_edge(junction, out_side)}" fromLane="0" toLane="0" '
                    f'tl="{junction}" linkIndex="{link_index(side, k)}"/>')
    rows.append("</connections>")
    return "\n".join(rows) + "\n"


def build_tll_xml() -> str:
    rows = ['<?xml version="1.0" encoding="UTF-8"?>', "<tlLogics>"]
    for junction in JUNCTIONS:
        rows.append(f'    <tlLogic id="{junction}" type="static" programID="0" offset="0">')
        for lane in LANES:
            rows.append(f'        <phase duration="{GREEN_S}" state="{green_state(lane, "G")}"/>')
            rows.append(f'        <phase duration="{YELLOW_S}" state="{green_state(lane, "y")}"/>')
        rows.append("    </tlLogic>")
    rows.append("</tlLogics>")
    return "\n".join(rows) + "\n"


def build_route_xml() -> str:
    routes = _routes()
    totals: dict[str, float] = {}
    for _, _, weight, origin in routes:
        totals[origin] = totals.get(origin, 0.0) + weight
    rows = ['<?xml version="1.0" encoding="UTF-8"?>', "<routes>",
            '    <vType id="car" vClass="passenger" length="5.0" minGap="2.5" accel="2.6" decel="4.5" '
            'maxSpeed="13.89" sigma="0.0"/>',
            '    <vType id="emergency" vClass="emergency" length="6.0" minGap="2.0" accel="3.5" decel="5.0" '
            'maxSpeed="19.44" sigma="0.0" guiShape="emergency" color="1,0,0"/>']
    for rid, edges, _, _ in routes:
        rows.append(f'    <route id="{rid}" edges="{" ".join(edges)}"/>')
    for rid, _, weight, origin in routes:
        vph = ORIGIN_VPH[origin] * weight / totals[origin]
        rows.append(f'    <flow id="f_{rid[2:]}" type="car" route="{rid}" begin="0" end="{SIM_END_S}" '
                    f'vehsPerHour="{vph:.2f}" departLane="best" departSpeed="max"/>')
    for vid, origin, dest, depart in EMERGENCY_DEPARTURES:
        rid = f"r_{origin}_{dest}"
        rows.append(f'    <vehicle id="{vid}" type="emergency" route="{rid}" depart="{depart}" '
                    f'departLane="best" departSpeed="max"/>')
    rows.append("</routes>")
    return "\n".join(rows) + "\n"


def build_sumocfg() -> str:
    return "\n".join([
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<configuration>",
        "    <input>",
        '        <net-file value="corridor.net.xml"/>',
        '        <route-files value="corridor.rou.xml"/>',
        "    </input>",
        "    <time>",
        '        <begin value="0"/>',
        f'        <end value="{SIM_END_S}"/>',
        '        <step-length value="1"/>',
        "    </time>",
        "    <processing>",
        '        <time-to-teleport value="-1"/>',
        '        <ignore-route-errors value="true"/>',
        "    </processing>",
        "    <report>",
        '        <no-warnings value="true"/>',
        '        <no-step-log value="true"/>',
        "    </report>",
        "    <random>",
        '        <seed value="42"/>',
        "    </random>",
        "</configuration>",
    ]) + "\n"


def write_xml_files(out_dir: Path = NET_DIR) -> list[Path]:
    """Write every deterministic XML input and return the paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "corridor.nod.xml": build_node_xml(),
        "corridor.edg.xml": build_edge_xml(),
        "corridor.con.xml": build_connection_xml(),
        "corridor.tll.xml": build_tll_xml(),
        "corridor.rou.xml": build_route_xml(),
        "corridor.sumocfg": build_sumocfg(),
    }
    paths = []
    for name, text in files.items():
        path = out_dir / name
        path.write_text(text, encoding="utf-8", newline="\n")
        paths.append(path)
    return paths


def find_sumo_tool(name: str) -> Optional[str]:
    """Locate a SUMO binary on PATH, under SUMO_HOME/bin, or in the eclipse-sumo pip package."""
    found = shutil.which(name)
    if found:
        return found
    candidates = []
    home = os.environ.get("SUMO_HOME")
    if home:
        candidates.append(Path(home) / "bin")
    try:
        import sumo  # type: ignore
        candidates.append(Path(sumo.__file__).resolve().parent / "bin")
    except Exception:
        pass
    for folder in candidates:
        for suffix in ("", ".exe"):
            exe = folder / (name + suffix)
            if exe.is_file():
                return str(exe)
    return None


def run_netconvert(out_dir: Path = NET_DIR) -> tuple[bool, str]:
    """Run netconvert; returns (ok, message). Never raises."""
    exe = find_sumo_tool("netconvert")
    if exe is None:
        return False, ("netconvert not found. Install Eclipse SUMO and set SUMO_HOME "
                       "(PowerShell: $env:SUMO_HOME = 'C:\\Program Files (x86)\\Eclipse\\Sumo'), "
                       "or run 'pip install eclipse-sumo'. The analytical backend works without it.")
    cmd = [exe, "--node-files", "corridor.nod.xml", "--edge-files", "corridor.edg.xml",
           "--connection-files", "corridor.con.xml", "--tllogic-files", "corridor.tll.xml",
           "--no-turnarounds", "true", "--output-file", "corridor.net.xml", "--no-warnings", "true"]
    try:
        result = subprocess.run(cmd, cwd=str(out_dir), capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"netconvert failed to run: {exc}"
    if result.returncode != 0 or not (out_dir / "corridor.net.xml").is_file():
        return False, f"netconvert exited with {result.returncode}: {result.stderr.strip()[:500]}"
    return True, f"netconvert OK: {out_dir / 'corridor.net.xml'}"


def validate(out_dir: Path = NET_DIR) -> list[str]:
    """Return a list of problems (empty when the network inputs are complete)."""
    problems = []
    for name in ("corridor.nod.xml", "corridor.edg.xml", "corridor.con.xml", "corridor.tll.xml",
                 "corridor.rou.xml", "corridor.sumocfg"):
        if not (out_dir / name).is_file():
            problems.append(f"missing {name}")
    if not (out_dir / "corridor.net.xml").is_file():
        problems.append("missing corridor.net.xml (netconvert has not run)")
    return problems


def sumo_available() -> bool:
    """True when the compiled network exists and a Python SUMO binding can be imported."""
    if validate():
        return False
    for module in ("libsumo", "traci"):
        try:
            __import__(module)
            return True
        except Exception:
            continue
    return False


def build(out_dir: Path = NET_DIR) -> tuple[bool, str]:
    write_xml_files(out_dir)
    return run_netconvert(out_dir)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build the SUMO corridor network files.")
    parser.add_argument("--check", action="store_true", help="only report what is missing")
    args = parser.parse_args(argv)
    if args.check:
        problems = validate()
        print("OK" if not problems else "; ".join(problems))
        print(f"SUMO bindings usable: {sumo_available()}")
        return 0
    ok, message = build()
    print(message)
    return 0


if __name__ == "__main__":
    sys.exit(main())
