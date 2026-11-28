#!/usr/bin/env python3
"""Rebuild the Jetson's software after a re-flash, and check that it matches what was tested.

The Jetson boots from an SD card. If the card fails or is re-flashed, this script
puts back everything the project added on top of JetPack. It needs only the
Python that ships with JetPack.

    python3 scripts/jetson_setup.py capture   # on the working Jetson: record what is installed
    python3 scripts/jetson_setup.py install   # on a fresh JetPack: install what was recorded
    python3 scripts/jetson_setup.py engines   # build the detector and re-ID TensorRT engines
    python3 scripts/jetson_setup.py check     # compare this Jetson with the record; run before a session
    python3 scripts/jetson_setup.py all       # install, engines, check

capture writes config/jetson_packages.lock: the JetPack release, every Python
package the project installed with its exact version or download address, and
the system packages added with apt. That file is committed, so the record
survives the card. A package that was installed from a file on the card has no
download address; capture marks it NEEDS SOURCE and prints the shell history
lines that show where it came from, so the address can be filled in by hand.

A TensorRT engine only works on the machine and TensorRT version that built it,
so engines are never copied or committed: they are rebuilt here (a few minutes).
"""
import argparse
import datetime
import glob
import gzip
import importlib.metadata as md
import os
import pathlib
import re
import shutil
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
LOCK = REPO / "config" / "jetson_packages.lock"
HOME = str(pathlib.Path.home())
DETECTOR = "yolo11n"
EXPORT_SIZE = (480, 640)                       # height, width: the camera size used in flight
BASE_APT = ["python3-pip", "v4l-utils"]
POWER_MODE = "MAXN_SUPER"


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def sh(cmd, check=True):
    print("+ " + (cmd if isinstance(cmd, str) else " ".join(cmd)), flush=True)
    done = subprocess.run(cmd, shell=isinstance(cmd, str))
    if check and done.returncode != 0:
        sys.exit(f"stopped: the command above failed (exit {done.returncode})")
    return done.returncode


def tidy(text):
    return text.replace(HOME, "~")


# ---------------------------------------------------------------- facts about this machine
def l4t_release():
    try:
        return pathlib.Path("/etc/nv_tegra_release").read_text().splitlines()[0].strip()
    except OSError:
        return "not a Jetson (no /etc/nv_tegra_release)"


def dpkg_version(name):
    out = run(["dpkg-query", "-W", "-f=${Version}", name])
    return out.stdout.strip() if out.returncode == 0 else ""


def power_mode():
    if not shutil.which("nvpmodel"):
        return ""
    out = run(["nvpmodel", "-q"]).stdout
    m = re.search(r"NV Power Mode:\s*(\S+)", out)
    return m.group(1) if m else ""


def pip_freeze():
    """Packages installed with pip (not the ones JetPack ships): list of requirement lines."""
    lines = []
    paths = [["--user"]] + [["--path", p] for p in glob.glob("/usr/local/lib/python3*/dist-packages")]
    for extra in paths:
        out = run([sys.executable, "-m", "pip", "freeze", "--all"] + extra)
        lines += [ln.strip() for ln in out.stdout.splitlines() if ln.strip() and not ln.startswith("#")]
    seen, unique = set(), []
    for ln in lines:
        key = re.split(r"[=@ ]", ln, 1)[0].lower()
        if key not in seen and key not in ("pip", "setuptools", "wheel"):
            seen.add(key)
            unique.append(ln)
    return sorted(unique, key=str.lower)


def apt_history():
    """Command lines of every apt install since the card was flashed, oldest first."""
    cmds = []
    for path in sorted(glob.glob("/var/log/apt/history.log*"), reverse=True):
        try:
            opener = gzip.open if path.endswith(".gz") else open
            with opener(path, "rt", errors="replace") as fh:
                cmds += [ln.split(":", 1)[1].strip() for ln in fh if ln.startswith("Commandline:")]
        except OSError:
            pass
    return cmds


# ---------------------------------------------------------------- capture
def capture(args):
    pip_lines, needs = [], []
    for ln in pip_freeze():
        if " @ file://" in ln:
            name = ln.split(" @ ")[0]
            wheel = ln.rsplit("/", 1)[-1]
            try:
                version = md.version(name)
            except md.PackageNotFoundError:
                version = "?"
            pip_lines.append(f"# NEEDS SOURCE: {name}=={version}   installed from the local file {wheel}")
            needs.append((name, wheel))
        else:
            pip_lines.append(ln)
    apt_names, apt_notes = [], []
    for cmd in apt_history():
        words = cmd.split()
        if "install" not in words:
            continue
        apt_notes.append(tidy(cmd))
        for w in words[words.index("install") + 1:]:
            if w.startswith("-") or "=" in w or "::" in w:      # options and their values
                continue
            if "/" in w or w.endswith(".deb"):
                needs.append((os.path.basename(w), "installed with apt from a local file"))
            elif w not in apt_names:
                apt_names.append(w)
    # A package such as cuDSS comes from a vendor repository that was added by installing a
    # "local repository" package with dpkg. apt cannot find it on a fresh card until that is repeated.
    # JetPack ships repository packages of its own (CUDA, cuDNN, TensorRT); only one that carries a
    # package the project installed with apt is ours. Its address is taken from the shell history if it is there.
    repo_lines = []
    try:
        history = pathlib.Path(HOME, ".bash_history").read_text(errors="replace")
    except OSError:
        history = ""
    listed = run(["dpkg-query", "-W", "-f=${Package} ${Version}\n"]).stdout.splitlines()
    for ln in listed:
        name, _, version = ln.partition(" ")
        if "local" in name and "repo" in name and any(n in name for n in apt_names):
            found = re.findall(r"https?://\S*" + re.escape(name) + r"\S*\.deb", history)
            if found:
                repo_lines.append(found[-1])
            else:
                repo_lines.append(f"# NEEDS SOURCE: {name} {version}   a repository package installed with dpkg; "
                                  "replace this line with its download address")
                needs.append((name, "a repository package installed with dpkg"))
    watch = ["nvidia-jetpack", "tensorrt", "libnvinfer10", "cuda-toolkit-12-6", "libcudss0-cuda-12", "cudss"]
    out = ["# Jetson software record. Written by: python3 scripts/jetson_setup.py capture",
           f"# captured: {datetime.date.today().isoformat()}",
           f"# jetpack: {l4t_release()}",
           f"# python: {sys.version.split()[0]}",
           f"# power-mode: {power_mode() or 'unknown'}"]
    out += [f"# system: {n} {dpkg_version(n)}" for n in watch if dpkg_version(n)]
    out += ["", "# vendor repository packages, downloaded and installed with dpkg before apt runs:",
            "[repo-deb]"] + repo_lines
    out += ["", "[apt]"] + sorted(set(BASE_APT + apt_names))
    out += ["", "# apt commands run since the card was flashed, for reference:"] + [f"#   {c}" for c in apt_notes]
    out += ["", "[pip]"] + pip_lines + [""]
    LOCK.write_text("\n".join(out))
    print(f"wrote {LOCK.relative_to(REPO)}: {sum(1 for l in pip_lines if not l.startswith('#'))} Python packages, "
          f"{len(set(BASE_APT + apt_names))} apt packages")
    if needs:
        print(f"\n{len(needs)} item(s) have no download address (marked NEEDS SOURCE in the file):")
        for name, where in needs:
            print(f"  {name}: {where}")
        print("\nShell history lines that may show where they came from:")
        try:
            hist = pathlib.Path(HOME, ".bash_history").read_text(errors="replace").splitlines()
        except OSError:
            hist = []
        pat = re.compile(r"\b(wget|curl|pip3?|dpkg|apt(-get)?)\b.*(install|http|\.whl|\.deb|-i)|\.whl|\.deb|keyring")
        shown = []
        for ln in hist:
            if pat.search(ln) and ln not in shown:
                shown.append(ln)
        for ln in shown[-60:]:
            print("  " + tidy(ln))
        print("\nPaste this output back so the addresses can be filled in.")
    else:
        print("every item has a version or a download address; commit the file")


# ---------------------------------------------------------------- install
def read_lock():
    if not LOCK.exists():
        sys.exit(f"{LOCK.relative_to(REPO)} not found. Run capture on a working Jetson first.")
    header, sections, name = {}, {"apt": [], "pip": []}, None
    for ln in LOCK.read_text().splitlines():
        s = ln.strip()
        if s.startswith("# NEEDS SOURCE"):
            sections.setdefault("needs", []).append(s[2:])
        elif s.startswith("#"):
            m = re.match(r"# ([\w-]+): (.*)", s)
            if m and m.group(1) != "system":
                header[m.group(1)] = m.group(2)
        elif s.startswith("[") and s.endswith("]"):
            name = s[1:-1]
            sections.setdefault(name, [])
        elif s and name:
            sections[name].append(s)
    return header, sections


def install(args):
    header, sec = read_lock()
    if sec.get("needs"):
        sys.exit("the record has items with no download address:\n  " + "\n  ".join(sec["needs"])
                 + f"\nFill them in in {LOCK.relative_to(REPO)} (name @ https://...) and run install again.")
    here = l4t_release()
    if header.get("jetpack") and header["jetpack"] != here:
        print(f"WARNING: this card is '{here}', the record was made on '{header['jetpack']}'. "
              "Packages built for one JetPack release may not work on another.")
    for url in sec.get("repo-deb", []):
        deb = "/tmp/" + url.rsplit("/", 1)[-1]
        sh(["wget", "-q", "-O", deb, url])
        sh(["sudo", "dpkg", "-i", deb])
    if sec.get("repo-deb"):                                     # the repository's signing key
        sh("sudo sh -c 'cp /var/*local*repo*/*-keyring.gpg /usr/share/keyrings/ 2>/dev/null || true'")
    sh(["sudo", "apt-get", "update"])
    sh(["sudo", "apt-get", "install", "-y"] + sec["apt"])
    urls = [l for l in sec["pip"] if " @ " in l]
    plain = [l for l in sec["pip"] if " @ " not in l]
    first = [l for l in urls if re.match(r"(torch|torchvision)\b", l, re.I)]
    pip = [sys.executable, "-m", "pip", "install", "--user", "--no-deps"]
    for group in (sorted(first, key=lambda l: len(l.split(" @ ")[0])), [l for l in urls if l not in first], plain):
        if group:
            req = REPO / "config" / ".jetson_install.txt"
            req.write_text("\n".join(group) + "\n")
            sh(pip + ["-r", str(req)])
            req.unlink()
    want = header.get("power-mode", POWER_MODE)
    if shutil.which("nvpmodel") and want not in ("", "unknown") and power_mode() != want:
        conf = pathlib.Path("/etc/nvpmodel.conf").read_text(errors="replace")
        m = re.search(rf"POWER_MODEL\s+ID=(\d+)\s+NAME={re.escape(want)}", conf)
        if m:
            sh(["sudo", "nvpmodel", "-m", m.group(1)], check=False)
    print("install finished")


# ---------------------------------------------------------------- engines
def engines(args):
    engine = REPO / f"{DETECTOR}.engine"
    if args.force and engine.exists():
        engine.unlink()
    if engine.exists():
        print(f"detector engine present: {engine.name}")
    else:
        print("building the detector engine (a few minutes)", flush=True)
        code = (f"from ultralytics import YOLO; YOLO('{DETECTOR}.pt').export(format='engine', half=True, "
                f"imgsz={EXPORT_SIZE}, device=0)")
        subprocess.run([sys.executable, "-c", code], cwd=REPO, check=False)
        if not engine.exists():
            sys.exit("the detector engine was not produced; see the messages above")
    weights = REPO / "weights" / "osnet_x0_25_msmt17.pt"
    if not weights.exists():
        print("re-ID weights missing; trying the download (needs: pip install gdown)")
    if args.force:
        for old in (REPO / "weights").glob("*.engine"):
            old.unlink()
    done = subprocess.run([sys.executable, str(REPO / "src" / "perception" / "reid.py"), "--selftest"], cwd=REPO)
    if done.returncode != 0 or not list((REPO / "weights").glob("osnet_x0_25_msmt17_*.engine")):
        sys.exit("the re-ID engine was not produced. If the weights download failed, copy "
                 "weights/osnet_x0_25_msmt17.pt from the Mac and run this step again.")
    print("engines ready")


# ---------------------------------------------------------------- check
def check(args):
    rows = []

    def row(name, state, detail):
        rows.append(state)
        print(f"{state:4s}  {name}: {detail}")

    header, sec = read_lock() if LOCK.exists() else ({}, {"pip": [], "apt": []})
    here = l4t_release()
    if not LOCK.exists():
        row("record", "WARN", f"{LOCK.relative_to(REPO)} not found; run capture")
    else:
        row("JetPack", "PASS" if header.get("jetpack") == here else "FAIL", here
            + ("" if header.get("jetpack") == here else f"   (record: {header.get('jetpack')})"))
        wrong = []
        for ln in sec["pip"]:
            m = re.match(r"([A-Za-z0-9_.\-]+)\s*(?:==\s*(\S+)|@)", ln)
            if not m:
                continue
            try:
                have = md.version(m.group(1))
            except md.PackageNotFoundError:
                wrong.append(f"{m.group(1)} missing")
                continue
            if m.group(2) and have != m.group(2):
                wrong.append(f"{m.group(1)} {have} (record {m.group(2)})")
        row("Python packages", "FAIL" if wrong else "PASS",
            f"{len(sec['pip']) - len(wrong)} of {len(sec['pip'])} match the record"
            + ("; " + ", ".join(wrong[:8]) if wrong else ""))
    try:
        import torch
        ok = torch.cuda.is_available()
        row("GPU", "PASS" if ok else "FAIL", f"torch {torch.__version__}, "
            + (torch.cuda.get_device_name(0) if ok else "no GPU visible to PyTorch"))
    except Exception as exc:
        row("GPU", "FAIL", f"PyTorch does not import ({type(exc).__name__}: {exc})")
    try:
        import tensorrt
        row("TensorRT", "PASS", tensorrt.__version__)
    except Exception as exc:
        row("TensorRT", "FAIL", f"does not import ({type(exc).__name__})")
    det = REPO / f"{DETECTOR}.engine"
    alt = pathlib.Path(HOME) / f"{DETECTOR}.engine"
    rid = list((REPO / "weights").glob("osnet_x0_25_msmt17_*.engine"))
    row("detector engine", "PASS" if det.exists() or alt.exists() else "FAIL",
        str((det if det.exists() else alt).name) if det.exists() or alt.exists() else "missing; run engines")
    row("re-ID engine", "PASS" if rid else "FAIL", rid[0].name if rid else "missing; run engines")
    try:
        import cv2
        cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, EXPORT_SIZE[1])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, EXPORT_SIZE[0])
        ok, frame = cap.read()
        cap.release()
        row("camera", "PASS" if ok and frame.shape[:2] == EXPORT_SIZE else "WARN",
            f"{frame.shape[1]}x{frame.shape[0]} frame" if ok else "no frame from camera 0 (unplugged?)")
    except Exception as exc:
        row("camera", "WARN", f"not tested ({type(exc).__name__})")
    mode, want = power_mode(), header.get("power-mode", POWER_MODE)
    row("power mode", "PASS" if mode == want else "WARN", f"{mode or 'unknown'}" + ("" if mode == want else f" (record: {want})"))
    free = shutil.disk_usage(REPO).free / 1e9
    row("free space", "PASS" if free > 30 else "WARN", f"{free:.0f} GB (a three-pack session records about 8 GB)")
    local = run(["git", "-C", str(REPO), "rev-parse", "HEAD"]).stdout.strip()
    dirty = bool(run(["git", "--no-optional-locks", "-C", str(REPO), "status", "--porcelain",
                      "--untracked-files=no"]).stdout.strip())
    remote = run(["git", "-C", str(REPO), "ls-remote", "origin", "-h", "refs/heads/main"], timeout=15).stdout.split()
    if not local:
        row("software version", "WARN", "not a git checkout")
    elif not remote:
        row("software version", "WARN", f"{local[:7]}{' with local changes' if dirty else ''}; GitHub not reachable to compare")
    else:
        same = remote[0] == local and not dirty
        row("software version", "PASS" if same else "FAIL", f"{local[:7]}"
            + (" matches GitHub main" if same else f"{' with local changes' if dirty else ''}; GitHub main is {remote[0][:7]}: run git pull"))
    bad = rows.count("FAIL")
    print(f"\nRESULT: {'PASS' if not bad else 'FAIL'} ({rows.count('PASS')} pass, {rows.count('WARN')} warn, {bad} fail)")
    return bad == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["capture", "install", "engines", "check", "all"])
    ap.add_argument("--force", action="store_true", help="engines: rebuild even if the engine files exist")
    args = ap.parse_args()
    if args.step == "all":
        install(args)
        engines(args)
        sys.exit(0 if check(args) else 1)
    result = {"capture": capture, "install": install, "engines": engines, "check": check}[args.step](args)
    sys.exit(1 if result is False else 0)


if __name__ == "__main__":
    main()
