"""The flight software joined to the autopilot through the real sending path, tested in SITL.

Every case flies the compass-free configuration (decision 42, route 1) and sends its
commands through src/autopilot/link.py, the same process that will run on the Jetson,
with the watchdog inside it. Five cases, each in its own SITL instance, at the same time:

  follow      the flight state machine and follow controller follow a person who walks for
              25 s and then stops. Pass: the watchdog never intervenes, the aircraft is
              inside the 2 to 4 m band for at least 85 percent of the walk, never comes
              closer than the 1.5 m floor after the stop, and ends inside the band.
  overspeed   a 5 m/s command is sent. Pass: the aircraft flies 2.0 m/s over the ground
              (decision 47 c). Then the commands stop, as if the flight software had
              crashed. Pass: hover within 0.5 s, Land within 2 to 3 s, less than 3 m travelled.
  stick       the pilot moves a stick while the aircraft follows a 2 m/s command. Pass: the
              autonomy stops, the aircraft hovers, Loiter is requested and accepted, and
              later commands from the flight software have no effect.
  modeswitch  the pilot selects Loiter on the radio. Pass: the link releases control at once.
  linkdies    the link process itself is killed. Pass: the autopilot stops the aircraft and
              lands by itself (GUID_TIMEOUT 0.5 s, FS_GCS_ENABLE), less than 3 m travelled.

Speeds and distances come from the simulator's true position. The script starts and
stops SITL itself. Rerun it after every change to the control or sending code, before
the next flight (decision 47).

    python sim/link_test.py --ardupilot /path/to/ardupilot
    python sim/link_test.py --case overspeed
Logs for each case are written to sim/out/link_<case>/.
"""
import argparse
import concurrent.futures
import json
import math
import pathlib
import subprocess
import sys
import time

import yaml

REPO = pathlib.Path(__file__).resolve().parents[1]
for sub in ("sim", "src/control", "src/safety", "src/autopilot"):
    sys.path.insert(0, str(REPO / sub))
import nocompass_test as nc              # noqa: E402
import decision46_test as d46            # noqa: E402
from link import AutopilotLink           # noqa: E402
from watchdog import Command             # noqa: E402
from follow_controller import FollowController    # noqa: E402
from flight_state import FlightStateMachine       # noqa: E402
from fake_target import FakeTarget                # noqa: E402
from fake_perception import FakePerception        # noqa: E402

OUT = REPO / "sim" / "out"
GUIDED, LOITER, LAND = 4, 5, 9
CENTRED = (1500, 1500, 1500, 1500)
CASES = {
    "follow": "Follow a walking person through the link",
    "overspeed": "Over-limit command, then the flight software stops",
    "stick": "Pilot moves a stick",
    "modeswitch": "Pilot selects Loiter on the radio",
    "linkdies": "The link process is killed",
}


class Rig:
    """One case: the test's own connection (truth, pilot's sticks) plus the link under test."""

    def __init__(self, harness, link, params):
        self.h, self.link, self.params = harness, link, params
        self.dt = 1.0 / float(params["limits"]["command_rate_hz"])

    def run(self, seconds, command=None, until=None):
        """Pump both connections for `seconds`, sending `command` (a Command, a function of
        telemetry returning one, or None for silence) every cycle."""
        end = time.time() + seconds
        while time.time() < end:
            tel = self.link.poll()
            c = command(tel) if callable(command) else command
            if c is not None:
                self.link.send(c)
            self.h.pump(self.dt)
            if until is not None and until():
                return True
        return False

    def action(self):
        tel = self.link.poll()
        return tel["action"] if tel else ""

    def first(self, action, since):
        """Seconds after `since` (monotonic) at which the watchdog first gave `action`, or None."""
        self.link.poll()
        for t, a in self.link.actions:
            if a == action and t >= since:
                return t - since
        return None

    def travelled(self, since):
        pts = [(n, e) for t, n, e in self.h.track if t >= since]
        return math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) if len(pts) > 1 else 0.0


def case_follow(rig, step, numbers):
    tel = rig.link.poll()
    n, e, yaw = tel["north"], tel["east"], tel["yaw"]
    script = [(8.0, 0.0, 0.0), (25.0, 1.4, 0.0), (12.0, 0.0, 0.0)]
    st, lim = rig.params["station"], rig.params["limits"]
    lo, hi = st["distance_m"] - st["distance_band_m"], st["distance_m"] + st["distance_band_m"]
    target = FakeTarget(n + 4.0 * math.cos(yaw), e + 4.0 * math.sin(yaw), yaw, script)
    perception = FakePerception(rig.params, target)
    fsm = FlightStateMachine(rig.params, FollowController(rig.params))
    state = {"t": 0.0, "top": 0.0, "events": [], "walk": [], "stop": []}

    def control(tel):
        target.step(rig.dt)
        obs = perception.observe(tel["north"], tel["east"], tel["yaw"], state["t"])
        fwd = tel["vn"] * math.cos(tel["yaw"]) + tel["ve"] * math.sin(tel["yaw"])
        cmd, events = fsm.update(obs, rig.dt, fwd)
        state["events"] += events
        state["t"] += rig.dt
        state["top"] = max(state["top"], abs(cmd.vx))
        gap = math.hypot(target.n - tel["north"], target.e - tel["east"])
        if 12.0 <= state["t"] < 33.0:                       # walking, after the start-up
            state["walk"].append(gap)
        elif state["t"] >= 33.0:
            state["stop"].append(gap)
        return Command(cmd.vx, cmd.vy, cmd.vz, cmd.yaw_rate)

    t0 = time.time()
    rig.run(sum(s[0] for s in script), control)
    tel = rig.link.poll()
    gap = math.hypot(target.n - tel["north"], target.e - tel["east"])
    moved = rig.travelled(t0)
    actions = sorted({a for _, a in rig.link.actions})
    walk, stop = state["walk"], state["stop"]
    inside = 100.0 * sum(lo <= g <= hi for g in walk) / max(len(walk), 1)
    closest = min(stop) if stop else float("nan")
    numbers["follow"] = {"walk_in_band_percent": round(inside, 1), "walk_gap_m": [round(min(walk), 2), round(max(walk), 2)],
                         "closest_after_stop_m": round(closest, 2), "final_gap_m": round(gap, 2),
                         "travelled_m": round(moved, 1), "top_command_mps": round(state["top"], 2),
                         "watchdog_actions": actions, "state_machine": fsm.state}
    step("person enrolled and followed", fsm.state == "FOLLOW" and moved >= 25.0,
         f"state {fsm.state}, {moved:.1f} m travelled, top commanded speed {state['top']:.2f} m/s")
    step("inside the follow band while walking", inside >= 85.0,
         f"{inside:.0f} percent of the walk inside {lo:.1f} to {hi:.1f} m (gap {min(walk):.2f} to {max(walk):.2f} m)")
    step("stays clear of the person after the stop", closest >= st["distance_floor_m"] and lo <= gap <= hi,
         f"closest {closest:.2f} m (floor {st['distance_floor_m']} m), then {gap:.2f} m at the end")
    step("watchdog never intervened", actions == ["PASS"], f"verdicts seen: {actions}")


def case_overspeed(rig, step, numbers):
    rig.run(9.0, Command(vx=5.0))
    speed = rig.h.ground_speed(4.0)
    tel = rig.link.poll()
    sent = rig.link.last_sent
    numbers["command_5_mps"] = {"speed_mps": round(speed, 2), "autopilot_estimate_mps": round(tel["speed"], 2),
                                "sent": sent, "samples_limited": rig.link.limited,
                                "worst_send_gap_s": round(tel["worst_send_gap"], 3)}
    step("a 5 m/s command flies at the 2.0 m/s limit",
         1.7 <= speed <= 2.3 and sent is not None and abs(sent[0] - 2.0) < 1e-6 and rig.link.limited > 0,
         f"{speed:.2f} m/s over the ground (autopilot's own estimate {tel['speed']:.2f}); the link sent {sent[0] if sent else None} m/s forward")
    t_wall, t_mono = time.time(), time.monotonic()        # the flight software "crashes": no more commands
    rig.h.say("commands stopped")
    rig.run(8.0, None, until=lambda: rig.h.mode == LAND and rig.h.ground_speed(0.5) < 0.2)
    hover, land = rig.first("HOVER", t_mono), rig.first("LAND", t_mono)
    moved = rig.travelled(t_wall)
    numbers["after_commands_stop"] = {"hover_after_s": hover and round(hover, 2), "land_after_s": land and round(land, 2),
                                      "travelled_m": round(moved, 2), "mode": rig.h.mode}
    step("hover when commands stop", hover is not None and hover <= 0.9, f"hover verdict {hover and round(hover, 2)} s after the last command")
    step("land when they stay stopped", land is not None and 1.8 <= land <= 3.0 and rig.h.mode == LAND,
         f"land verdict after {land and round(land, 2)} s, autopilot mode {rig.h.mode}")
    step("short travel after the commands stop", moved <= 3.0, f"{moved:.2f} m from 2 m/s")
    rig.run(40.0, None, until=lambda: not rig.h.armed)


def case_stick(rig, step, numbers):
    rig.run(6.0, Command(vx=2.0))
    before = rig.h.ground_speed(2.0)
    t_mono = time.monotonic()
    rig.h.sticks = (1650, 1500, 1500, 1500)               # the pilot moves the roll stick
    rig.h.say("pilot moves the roll stick")
    got = rig.run(10.0, Command(vx=2.0), until=lambda: rig.h.mode == LOITER)
    t_loiter = time.monotonic() - t_mono
    rig.h.sticks = CENTRED
    hover, hand = rig.first("HOVER", t_mono), rig.first("HANDOVER", t_mono)
    rig.run(1.5, Command(vx=2.0))
    t_wall = time.time()
    rig.run(5.0, Command(vx=2.0))                          # the flight software keeps asking for 2 m/s
    drift = rig.travelled(t_wall)
    numbers["stick"] = {"speed_before_mps": round(before, 2), "hover_after_s": hover and round(hover, 2),
                        "handover_after_s": hand and round(hand, 2), "loiter_after_s": round(t_loiter, 2),
                        "travel_while_commands_continue_m": round(drift, 2), "final_verdict": rig.action()}
    step("stick movement stops the autonomy", hover is not None and hover <= 0.5,
         f"hover verdict {hover and round(hover, 2)} s after the stick moved, from {before:.1f} m/s")
    step("handover to Loiter", got and hand is not None, f"Loiter requested after {hand and round(hand, 2)} s, "
         f"autopilot in Loiter after {t_loiter:.1f} s")
    step("the flight software no longer flies the aircraft", rig.action() == "RELEASE" and drift <= 1.0 and rig.h.mode == LOITER,
         f"verdict {rig.action()}, {drift:.2f} m moved in 5 s while 2 m/s was still being commanded")


def case_modeswitch(rig, step, numbers):
    rig.run(5.0, Command(vx=1.0))
    t_mono = time.monotonic()
    rig.h.say("pilot selects Loiter")
    rig.h.m.mav.command_long_send(rig.h.m.target_system, 1, 176, 0, 1, LOITER, 0, 0, 0, 0, 0)
    rig.run(4.0, Command(vx=1.0), until=lambda: rig.action() == "RELEASE")
    rel = rig.first("RELEASE", t_mono)
    rig.run(2.0, Command(vx=1.0))
    t_wall = time.time()
    rig.run(5.0, Command(vx=1.0))
    drift = rig.travelled(t_wall)
    numbers["modeswitch"] = {"release_after_s": rel and round(rel, 2), "travel_while_commands_continue_m": round(drift, 2)}
    step("link releases on the pilot's mode switch", rel is not None and rel <= 1.5 and rig.h.mode == LOITER,
         f"release verdict {rel and round(rel, 2)} s after the switch, autopilot mode {rig.h.mode}")
    step("the flight software no longer flies the aircraft", drift <= 1.0,
         f"{drift:.2f} m moved in 5 s while 1 m/s was still being commanded")


def case_linkdies(rig, step, numbers):
    rig.run(7.0, Command(vx=2.0))
    before = rig.h.ground_speed(2.0)
    t_wall = time.time()
    rig.h.say("link process killed")
    rig.link.kill()
    end = time.time() + 12
    while time.time() < end and rig.h.mode != LAND:
        rig.h.pump(0.1)
    t_land = time.time() - t_wall
    moved = rig.travelled(t_wall)
    t1 = time.time()
    rig.h.pump(60, lambda: not rig.h.armed)
    _, descent = rig.h.vertical_peak(t1)
    numbers["linkdies"] = {"speed_before_mps": round(before, 2), "land_mode_after_s": round(t_land, 1),
                           "travelled_m": round(moved, 2), "fastest_descent_mps": round(descent, 2)}
    step("autopilot stops the aircraft by itself", moved <= 3.0, f"{moved:.2f} m travelled after the link died, from {before:.1f} m/s")
    step("autopilot lands by itself", rig.h.mode == LAND and t_land <= 6.0 and not rig.h.armed and descent <= 1.5,
         f"Land mode after {t_land:.1f} s, fastest descent {descent:.2f} m/s, disarmed {not rig.h.armed}")


RUNNERS = {"follow": case_follow, "overspeed": case_overspeed, "stick": case_stick,
           "modeswitch": case_modeswitch, "linkdies": case_linkdies}


def run_case(case, instance, root):
    outdir = OUT / f"link_{case}"
    steps, numbers = [], {}
    proc = log = h = link = None

    def step(name, ok, detail=""):
        steps.append((name, bool(ok), detail))
        h.say(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
        return bool(ok)

    try:
        with open(REPO / "config" / "params.yaml") as f:
            params = yaml.safe_load(f)
        proc = nc.start_sitl(pathlib.Path(root), dict(d46.BASE), instance, outdir)
        log = open(outdir / "test.log", "w")
        m = nc.connect(5760 + 10 * instance, log)
        h = d46.Link(m, log)
        h.say(f"{CASES[case]}: connected")
        d46.bring_up(h, m, {}, step, numbers)
        if case in ("stick", "modeswitch"):
            h.sticks = CENTRED                       # the pilot's radio, sticks centred
            h.pump(1.0)
        link = AutopilotLink(params, f"tcp:127.0.0.1:{5762 + 10 * instance}")
        ok = link.start()
        for _ in range(40):                          # wait for position and, where used, stick telemetry
            h.pump(0.1)
            tel = link.poll()
            if tel and tel["altitude"] > 1.0 and (case not in ("stick", "modeswitch") or tel["sticks"]):
                break
        tel = link.poll() or {}
        if not step("link process connected", ok and tel.get("mode") == "GUIDED" and tel.get("altitude", 0) > 1.0,
                    f"mode {tel.get('mode')}, height {tel.get('altitude', 0):.1f} m, sticks {tel.get('sticks')}"):
            raise StopIteration
        link.engage()
        rig = Rig(h, link, params)
        RUNNERS[case](rig, step, numbers)
    except StopIteration:
        pass
    except Exception as exc:
        import traceback
        steps.append(("test ran to completion", False, f"{type(exc).__name__}: {exc}"))
        if log is not None:
            log.write(traceback.format_exc())
    finally:
        try:
            if link is not None:
                link.poll()
                for t, text in link.events:
                    log.write(f"link event: {text}\n")
                link.stop()
            if h is not None and h.armed:
                h.cmd, h.sticks = None, None
                h.command(176, 1, LAND)
                h.pump(40, lambda: not h.armed)
        except Exception:
            pass
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
        if log is not None:
            log.close()

    passed = bool(steps) and all(ok for _, ok, _ in steps)
    events = [text for _, text in link.events][-25:] if link is not None else []
    result = {"case": case, "title": CASES[case], "passed": passed, "steps": steps, "numbers": numbers,
              "link_events": events, "last_autopilot_messages": h.texts[-10:] if h is not None else []}
    (outdir / "result.json").write_text(json.dumps(result, indent=2, default=str))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--case", choices=list(CASES), action="append", help="run one case (default: all, in parallel)")
    ap.add_argument("--ardupilot", help="ArduPilot source directory (default: found from sim_vehicle.py on PATH)")
    args = ap.parse_args()
    root = nc.find_ardupilot(args.ardupilot)
    cases = args.case or list(CASES)
    print(f"ArduPilot: {root}")
    print(f"Running {len(cases)} case(s) in parallel, about 4 minutes. Logs: {OUT}")
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(cases)) as pool:
        futures = [pool.submit(run_case, c, i, str(root)) for i, c in enumerate(cases)]
        results = [f.result() for f in futures]
    for r in results:
        print(f"\n{r['title']}")
        for name, ok, detail in r["steps"]:
            print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}")
        for key, value in r["numbers"].items():
            if key != "parameters":
                print(f"        {key}: {value}")
        if not r["passed"]:
            for text in r["link_events"][-12:]:
                print(f"        link: {text}")
        print(f"  RESULT: {'PASS' if r['passed'] else 'FAIL'}")
    sys.exit(0 if all(r["passed"] for r in results) else 1)


if __name__ == "__main__":
    main()
