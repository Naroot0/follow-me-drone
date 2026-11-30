"""Autopilot link: the one process that talks to the flight controller.

The flight software (perception, flight state machine, follow controller) runs in
the main process and hands each command to this module. A separate process owns
the MAVLink connection. In that process every command passes the watchdog
(src/safety/watchdog.py) immediately before it is sent, and the watchdog's
verdict is carried out:

    PASS      send the command (limited to the speed limits)
    HOVER     send a zero-velocity command
    HANDOVER  hover and ask the autopilot for the pilot's mode (Loiter)
    LAND      ask the autopilot to land
    RELEASE   send nothing: the pilot or an autopilot failsafe has control

Why a separate process: if the main process stalls or crashes, this one keeps
running, sees that no fresh command has arrived, and hovers and then lands the
aircraft (decision 46). If this process dies instead, its heartbeat to the
autopilot stops and the autopilot lands by itself (FS_GCS_ENABLE, decision 46).

It also sends the heartbeat the autopilot expects from the Jetson, applies the
autopilot settings listed in config/params.yaml, and returns telemetry (mode,
position, speed, heading, the watchdog's verdict and events) to the main process.

    link = AutopilotLink(params, "tcp:127.0.0.1:5762")     # or the Jetson's serial port
    link.start()                 # connect; heartbeats begin, no commands yet
    link.engage()                # the autonomy takes control: commands and the watchdog begin
    link.send(command)           # every cycle; command has vx, vy, vz, yaw_rate (body frame)
    tel = link.poll()            # newest telemetry as a dict; link.events collects event lines
    link.stop()
"""
import math
import multiprocessing
import pathlib
import queue
import sys
import time

HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "safety"))

MASK_VEL_YAWRATE = 0x05C7          # velocity and yaw rate; position, acceleration and yaw ignored (decision 31)
FRAME_BODY_OFFSET_NED = 9
LOOP_HZ = 20
SEND_HZ = 20                       # the newest approved command is re-sent at this rate, twice the control rate,
                                   # so the autopilot's 0.5 s command timeout (GUID_TIMEOUT) spans ten sends
STREAMS_HZ = {30: 20, 32: 20, 65: 10}      # ATTITUDE, LOCAL_POSITION_NED, RC_CHANNELS


def _serve(connection, params, cmd_q, tel_q):
    """The link process."""
    from pymavlink import mavutil
    from watchdog import Watchdog, Command, Status, PASS, HOVER, HANDOVER, LAND, RELEASE

    mv = params.get("mavlink", {})
    chan = dict({"roll": 1, "pitch": 2, "throttle": 3, "yaw": 4}, **(mv.get("rc_channels") or {}))
    m = mavutil.mavlink_connection(connection, source_system=int(mv.get("system_id", 255)),
                                   source_component=int(mv.get("component_id", 191)))
    m.wait_heartbeat(timeout=30)
    for name, value in (mv.get("autopilot_params") or {}).items():
        m.mav.param_set_send(m.target_system, 1, name.encode(), float(value),
                             mavutil.mavlink.MAV_PARAM_TYPE_REAL32)
        time.sleep(0.05)
    for msg_id, hz in STREAMS_HZ.items():
        m.mav.command_long_send(m.target_system, 1, 511, 0, msg_id, 1e6 / hz, 0, 0, 0, 0, 0)

    wd = Watchdog(params)
    st = Status(mode="", armed=False, heartbeat_time=time.monotonic(), position_time=0.0)
    vel = [0.0, 0.0, 0.0]
    yaw = 0.0
    engaged = False
    command, command_time = None, 0.0
    last_send = last_beat = last_mode_request = 0.0
    worst_gap = 0.0                    # longest interval between two commands sent to the autopilot
    parent = multiprocessing.parent_process()
    events = []

    def set_mode(name):
        modes = m.mode_mapping() or {}
        if name in modes:
            m.mav.command_long_send(m.target_system, 1, 176, 0, 1, modes[name], 0, 0, 0, 0, 0)

    while True:
        msg = m.recv_match(blocking=True, timeout=1.0 / LOOP_HZ)
        while msg is not None:
            kind = msg.get_type()
            if kind == "HEARTBEAT" and msg.get_srcComponent() == 1:
                st.mode = mavutil.mode_string_v10(msg)
                st.armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
                st.heartbeat_time = time.monotonic()
            elif kind == "LOCAL_POSITION_NED":
                st.north_m, st.east_m, st.altitude_m = msg.x, msg.y, -msg.z
                vel = [msg.vx, msg.vy, msg.vz]
                st.speed_mps = math.hypot(msg.vx, msg.vy)
                st.position_time = time.monotonic()
            elif kind == "RC_CHANNELS":
                raw = [msg.chan1_raw, msg.chan2_raw, msg.chan3_raw, msg.chan4_raw, msg.chan5_raw,
                       msg.chan6_raw, msg.chan7_raw, msg.chan8_raw]
                sticks = tuple(raw[chan[k] - 1] for k in ("roll", "pitch", "throttle", "yaw"))
                st.sticks_us = sticks if all(800 < v < 2200 for v in sticks) else None
            elif kind == "ATTITUDE":
                yaw = msg.yaw
            elif kind == "STATUSTEXT":
                events.append(f"autopilot: {msg.text}")
            msg = m.recv_match(blocking=False)

        stop = False
        while True:                                   # newest command wins
            try:
                item = cmd_q.get_nowait()
            except queue.Empty:
                break
            if item[0] == "cmd":
                command, command_time = Command(*item[2:6]), item[1]
            elif item[0] == "engage" and not engaged:
                engaged = True
                wd.engage(st)
                events.append("link: autonomy engaged")
            elif item[0] == "stop":
                stop = True
        if stop:
            break

        now = time.monotonic()
        if now - last_beat >= 1.0:
            m.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
                                 mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)
            last_beat = now

        action, limited, sent = "", False, None
        if engaged:
            verdict = wd.check(now, command, command_time, st)
            action, limited = verdict.action, verdict.limited
            events.extend(verdict.events)
            if action in (PASS, HOVER, HANDOVER) and now - last_send >= 1.0 / SEND_HZ - 0.005:
                c = verdict.command
                m.mav.set_position_target_local_ned_send(
                    0, m.target_system, 1, FRAME_BODY_OFFSET_NED, MASK_VEL_YAWRATE,
                    0, 0, 0, c.vx, c.vy, c.vz, 0, 0, 0, 0, c.yaw_rate)
                if last_send:
                    worst_gap = max(worst_gap, now - last_send)
                last_send, sent = now, (c.vx, c.vy, c.vz, c.yaw_rate)
            if action == HANDOVER and now - last_mode_request >= 1.0:
                set_mode(verdict.mode)
                last_mode_request = now
            if action == LAND and st.mode != "LAND" and now - last_mode_request >= 1.0:
                set_mode("LAND")
                last_mode_request = now

        try:
            tel_q.put_nowait({
                "t": now, "mode": st.mode, "armed": st.armed, "north": st.north_m, "east": st.east_m,
                "altitude": st.altitude_m, "speed": st.speed_mps, "vn": vel[0], "ve": vel[1], "vd": vel[2],
                "yaw": yaw, "sticks": st.sticks_us, "engaged": engaged, "action": action, "limited": limited,
                "sent": sent, "worst_send_gap": worst_gap, "command_age": (now - command_time) if command is not None else None,
                "events": events})
            events = []
        except queue.Full:                            # the main process is not reading; keep the events
            pass

        # the main process has gone: stay until the aircraft is down, then leave
        if parent is not None and not parent.is_alive() and (not engaged or not st.armed):
            break


class AutopilotLink:
    def __init__(self, params, connection=None):
        self.params = params
        self.connection = connection or params["mavlink"]["connection"]
        ctx = multiprocessing.get_context("spawn")
        self._cmd = ctx.Queue(maxsize=200)
        self._tel = ctx.Queue(maxsize=400)
        self._proc = ctx.Process(target=_serve, args=(self.connection, params, self._cmd, self._tel),
                                 name="autopilot-link")
        self.latest = None
        self.events = []             # (time, text) for every event line since the start
        self.actions = []            # (time, action) each time the watchdog's verdict changes
        self.last_sent = None        # the last command actually sent to the autopilot: (vx, vy, vz, yaw_rate)
        self.limited = 0             # how many telemetry samples reported a command cut to a limit

    def start(self, wait_s=40.0):
        """Start the link process and wait for its first telemetry. Returns True when connected."""
        self._proc.start()
        end = time.monotonic() + wait_s
        while time.monotonic() < end:
            if self.poll() is not None and self.latest["mode"]:
                return True
            if not self._proc.is_alive():
                return False
            time.sleep(0.05)
        return False

    def engage(self):
        self._cmd.put(("engage",))

    def send(self, command):
        try:
            self._cmd.put_nowait(("cmd", time.monotonic(), float(command.vx), float(command.vy),
                                  float(command.vz), float(command.yaw_rate)))
        except queue.Full:
            pass

    def poll(self):
        while True:
            try:
                tel = self._tel.get_nowait()
            except queue.Empty:
                break
            for text in tel.pop("events"):
                self.events.append((tel["t"], text))
            if tel["action"] and (not self.actions or self.actions[-1][1] != tel["action"]):
                self.actions.append((tel["t"], tel["action"]))
            if tel["sent"] is not None:
                self.last_sent = tel["sent"]
            self.limited += bool(tel["limited"])
            self.latest = tel
        return self.latest

    def alive(self):
        return self._proc.is_alive()

    def stop(self):
        """Orderly end on the ground, or to hand the aircraft to the autopilot's own failsafe."""
        if self._proc.is_alive():
            try:
                self._cmd.put(("stop",), timeout=1)
            except queue.Full:
                pass
            self._proc.join(3)
        if self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(2)

    def kill(self):
        """Test only: end the link process abruptly, as a crash would."""
        self._proc.kill()
        self._proc.join(2)
