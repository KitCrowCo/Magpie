"""core/root.py - every step that needs the machine's administrator (root) goes through here, one way: run(argv) yields the step's output lines.
How it gets root, the first that works: this node already runs as root (a container, Termux, a root install); the root helper, when the owner has installed it (core/root_helper.py: a service of its own that runs only what its rule list allows); else sudo, with the password given for this one step (read on its standard input, never kept), or none (sudo -n: only where sudo is set up to need none).
install()/remove() put the helper in place or take it away, with the machine's password, from the portal (Settings > Machines > the machine > Administrator steps). The rule list it runs by is the copy made then: status() says when this Magpie's own list differs, so new rules take effect only when the owner installs again."""
import os, json, shlex, shutil, asyncio, getpass
from pathlib import Path
if os.name != "nt": import pwd   # POSIX only; on Windows there is no root here (administrator steps are the owner's own)
from core import settings, drivers, hardware

HERE = Path(__file__).parent
ADMIN = os.name != "nt" and os.geteuid() == 0   # this node already runs as root
USER = pwd.getpwuid(os.geteuid()).pw_name if os.name != "nt" else getpass.getuser()
UNIT = f"magpie-root-{USER}"
SOCK = Path(f"/run/magpie-root-{USER}/helper.sock")
LIB, RULES = Path(f"/usr/local/lib/magpie-root/{USER}/root_helper.py"), Path(f"/etc/magpie/root_rules-{USER}.json")
UNIT_FILE = Path(f"/etc/systemd/system/{UNIT}.service")
PW_SAID = ("password is required", "incorrect password", "sorry, try again", "a terminal is required")

class NeedsRoot(ValueError): pass   # a step that cannot get root here: what would let it is in the message

def how() -> str: return "none" if os.name == "nt" else "root" if ADMIN else "helper" if SOCK.exists() else "sudo"

async def run(argv: list, password: str = "", env: dict = None):
    """argv as root, its output as progress lines ({"line"}). RuntimeError when the step itself fails (its exit and last lines); NeedsRoot when root could not be had."""
    argv, env = [str(a) for a in argv], env or {}
    if os.name == "nt": raise NeedsRoot("administrator steps run through Magpie on Linux only: on Windows, run this step yourself as an administrator")
    if ADMIN:
        async for p in drivers._run(argv, env=env): yield p
        return
    if SOCK.exists():
        async for p in _helper(argv, env): yield p
        return
    pre = ["sudo", "-S", "-p", ""] if password else ["sudo", "-n"]
    try:
        async for p in drivers._run([*pre, *(["env", *(f"{k}={v}" for k, v in env.items())] if env else []), *argv], stdin=password or None): yield p   # sudo resets the environment: what the step needs is given through env
    except RuntimeError as e:
        if any(s in str(e).lower() for s in PW_SAID): raise NeedsRoot(f"""{shlex.join(argv[:3])}: needs the machine's administrator (sudo) password{" - the one given was not accepted" if password else ""}, or the root helper installed once (Settings > Machines > the machine > Administrator steps)""")
        raise

async def _helper(argv: list, env: dict):
    r, w = await asyncio.open_unix_connection(str(SOCK))
    w.write((json.dumps({"argv": argv, "env": env}) + "\n").encode())
    await w.drain()
    tail = []
    try:
        async for raw in r:
            m = json.loads(raw)
            if "line" in m:
                tail = (tail + [m["line"]])[-6:]
                if m["line"].strip(): yield {"line": m["line"]}
            elif "refused" in m: raise NeedsRoot(f"""the root helper refused: {m["refused"]} (when the step is new in this Magpie, install the helper again: Settings > Machines > the machine > Administrator steps)""")
            elif "rc" in m:
                if m["rc"]: raise RuntimeError(f"""exit {m["rc"]}: {shlex.join(argv)} | {" | ".join(x for x in tail if x.strip())}""")
                return
        raise RuntimeError(f"the root helper closed without an answer for {shlex.join(argv)}")
    finally: w.close()

async def said(argv: list, password: str = "", env: dict = None) -> list: return [p.get("line", "") async for p in run(argv, password, env)]   # a step's whole output, for an answer

# --- The helper itself ---

def _unit() -> str: return f"""[Unit]
Description=Magpie administrator steps for {USER} (only those in {RULES})
After=network.target

[Service]
ExecStart=/usr/bin/python3 {LIB} {USER} {RULES}
Restart=on-failure
RuntimeDirectory=magpie-root-{USER}
RuntimeDirectoryMode=0755

[Install]
WantedBy=multi-user.target
"""

def status() -> dict:
    """{"how": root | helper | sudo, "can": whether a helper can be installed here (systemd, not in a container, not already root) and why not, "installed", "running", "rules_current": the installed rule list is this Magpie's, "rules": this Magpie's rules (id, about)}."""
    why = "Windows: administrator steps are run by the owner, not through Magpie" if os.name == "nt" else "this node already runs as root" if ADMIN else "inside a container: the machine's own administrator steps are outside it" if hardware.facts()["container"] else "" if shutil.which("systemctl") and Path("/run/systemd/system").exists() else "no systemd on this machine"
    mine = json.loads((HERE / "root_rules.json").read_text())
    try: current = json.loads(RULES.read_text()) == mine if RULES.exists() else False
    except (OSError, ValueError): current = False
    return {"how": how(), "can": not why, "why_not": why, "installed": UNIT_FILE.exists(), "running": SOCK.exists(), "rules_current": current, "unit": UNIT, "rules": [{"id": r["id"], "about": r.get("about", "")} for r in mine["rules"]]}

async def install(password: str) -> list:
    """The helper put in place (or put in place again, with this Magpie's rules) and started; every step with the given password through sudo, the helper's own way not used for itself."""
    if not (st := status())["can"]: raise NeedsRoot(f"""the root helper is not for this machine: {st["why_not"]}""")
    unit = settings.STATE / f"{UNIT}.service"
    unit.write_text(_unit())
    out = []
    for argv in (["install", "-D", "-m", "0644", "-o", "root", "-g", "root", str(HERE / "root_helper.py"), str(LIB)], ["install", "-D", "-m", "0644", "-o", "root", "-g", "root", str(HERE / "root_rules.json"), str(RULES)], ["install", "-D", "-m", "0644", "-o", "root", "-g", "root", str(unit), str(UNIT_FILE)], ["systemctl", "daemon-reload"], ["systemctl", "enable", UNIT], ["systemctl", "restart", UNIT]): out += await _sudo(argv, password)
    for _ in range(20):
        if SOCK.exists(): return out + [f"{UNIT} is running: administrator steps go through it from now on"]
        await asyncio.sleep(0.5)
    raise RuntimeError(f"{UNIT} was installed but has not opened {SOCK}: see journalctl -u {UNIT} on the machine | " + " | ".join(out[-4:]))

async def remove(password: str) -> list:
    """The helper stopped and taken away; administrator steps ask for the password again."""
    out = []
    for argv in (["systemctl", "disable", "--now", UNIT], ["rm", "-f", str(UNIT_FILE), str(RULES), str(LIB)], ["systemctl", "daemon-reload"]): out += await _sudo(argv, password)
    return out + [f"{UNIT} removed"]

async def _sudo(argv: list, password: str) -> list:
    """sudo itself, never the helper: installing or removing the helper is the owner's own step."""
    try: return [p.get("line", "") async for p in drivers._run(["sudo", "-S", "-p", "", *argv] if password else ["sudo", "-n", *argv], stdin=password or None)]
    except RuntimeError as e:
        if any(s in str(e).lower() for s in PW_SAID): raise NeedsRoot(f"""installing the root helper needs the machine's administrator (sudo) password{" - the one given was not accepted" if password else ""}""")
        raise
