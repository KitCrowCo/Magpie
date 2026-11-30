"""core/lanes.py - giving a direct link between two machines (a USB4 / Thunderbolt cable, a second Ethernet port wired machine to machine) an address, so work can travel over it.
Such a link has no router and so no address of its own (no DHCP): each end needs one on a small network of the two (10.40.<n>.1/30 and 10.40.<n>.2/30). With NetworkManager the address is a connection named magpie-<interface>, kept across restarts and removable as a whole; without it, `ip addr add` holds it until the machine restarts (and the answer says so).
Both need the machine's administrator: through core/root.py (already root, the root helper, or sudo with the password given for that one step, never kept). Nothing here runs on its own: a person asks for it from the portal (Settings > Machines > the machine > Links between machines)."""
import shutil, ipaddress
from core import hardware, drivers, root

async def _do(argv: list, password: str) -> list:
    if not shutil.which(argv[0]): raise ValueError(f"the program {argv[0]} is not on this machine")
    try: return await root.said(argv, password)
    except RuntimeError as e: raise ValueError(str(e))   # root.NeedsRoot is a ValueError already, with what would let it

def _iface(name: str) -> dict:
    lane = next((l for l in hardware.net() if l["name"] == name), None)
    if not lane: raise ValueError(f"""no interface {name!r} here (interfaces: {", ".join(l["name"] for l in hardware.net())})""")
    if lane.get("default_route"): raise ValueError(f"{name} carries this machine's way to everything else (the default route): an address set here could cut it off - change it where the network is managed")
    return lane

async def give(name: str, address: str, password: str = "") -> str:
    """The interface gets this address (with its prefix: 10.40.1.1/30). Kept across restarts with NetworkManager (connection magpie-<name>), else until the machine restarts."""
    _iface(name)
    ip = ipaddress.ip_interface(address)   # ValueError for something that is not an address with a prefix
    if shutil.which("nmcli"):
        if f"magpie-{name}" in await _cons(): await _do(["nmcli", "connection", "delete", f"magpie-{name}"], password)   # given before: replaced whole
        await _do(["nmcli", "connection", "add", "type", "ethernet", "ifname", name, "con-name", f"magpie-{name}", "ipv4.method", "manual", "ipv4.addresses", str(ip), "ipv6.method", "link-local", "connection.autoconnect", "yes"], password)
        await _do(["nmcli", "connection", "up", f"magpie-{name}"], password)
        return f"{name} has {ip} (NetworkManager connection magpie-{name}: kept across restarts; Remove takes it away)"
    await _do(["ip", "addr", "add", str(ip), "dev", name], password)
    await _do(["ip", "link", "set", name, "up"], password)
    return f"{name} has {ip} until this machine restarts (no NetworkManager here: give it again after a restart, or set it in the machine's own network settings)"

async def _cons() -> list: return [l["line"] async for l in drivers._run(["nmcli", "-t", "-f", "NAME", "connection", "show"])] if shutil.which("nmcli") else []   # listing needs no administrator

async def take(name: str, address: str = "", password: str = "") -> str:
    """Takes away what give() set: the magpie-<name> connection, or (without NetworkManager) the address named."""
    _iface(name)
    if shutil.which("nmcli"):
        if f"magpie-{name}" not in await _cons(): raise ValueError(f"there is no connection magpie-{name}: this node did not give {name} its address")
        await _do(["nmcli", "connection", "delete", f"magpie-{name}"], password)
        return f"magpie-{name} removed: {name} has no address from this node any more"
    if not address: raise ValueError("without NetworkManager, name the address to take away")
    await _do(["ip", "addr", "del", str(ipaddress.ip_interface(address)), "dev", name], password)
    return f"{address} taken off {name}"

# --- A wired link held below what both ends offer (hardware._ethtool, _nm_link say which side): the fixes this machine can make ---

FIXES = {"autoneg": ("Auto-negotiation on", "until the machine restarts"), "eee_off": ("Energy-Efficient Ethernet off", "until the machine restarts"), "profile_auto": ("Its NetworkManager profile negotiates the speed itself", "kept: the profile is changed, then applied")}   # what each fix does, and how long it holds

async def fix(name: str, how: str, password: str = "") -> str:
    """One fix to the wired link name: "autoneg" (ethtool -s autoneg on), "eee_off" (ethtool --set-eee eee off), "profile_auto" (the interface's NetworkManager profile set to auto-negotiate with no fixed speed or duplex, then reapplied). The link on the default route may drop for a moment while it negotiates again."""
    if how not in FIXES: raise ValueError(f"""no fix {how!r} (fixes: {", ".join(FIXES)})""")
    lane = next((l for l in hardware.net() if l["name"] == name), None)
    if not lane: raise ValueError(f"""no interface {name!r} here (interfaces: {", ".join(l["name"] for l in hardware.net())})""")
    if how == "autoneg": said = await _do(["ethtool", "-s", name, "autoneg", "on"], password)
    elif how == "eee_off": said = await _do(["ethtool", "--set-eee", name, "eee", "off"], password)
    else:
        prof = hardware._nm_link(name).get("nm_profile")
        if not prof: raise ValueError(f"{name} has no NetworkManager profile here: use Auto-negotiation on, or the machine's own network settings")
        said = await _do(["nmcli", "connection", "modify", prof, "802-3-ethernet.auto-negotiate", "yes", "802-3-ethernet.speed", "0", "802-3-ethernet.duplex", ""], password) + await _do(["nmcli", "device", "reapply", name], password)
    label, holds = FIXES[how]
    return f"""{name}: {label} ({holds}). {" | ".join(l for l in said[-3:] if l.strip())}""".strip()

