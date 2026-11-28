"""core/lanes.py - giving a direct link between two machines (a USB4 / Thunderbolt cable, a second Ethernet port wired machine to machine) an address, so work can travel over it.
Such a link has no router and so no address of its own (no DHCP): each end needs one on a small network of the two (10.40.<n>.1/30 and 10.40.<n>.2/30). With NetworkManager the address is a connection named magpie-<interface>, kept across restarts and removable as a whole; without it, `ip addr add` holds it until the machine restarts (and the answer says so).
Both need the machine's administrator (sudo) password unless Magpie runs as root: given to sudo on its standard input for that one step, never kept (core/drivers.py). Nothing here runs on its own: a person asks for it from the portal (Settings > Machines > the machine > Links between machines)."""
import os, shutil, ipaddress
from core import hardware, drivers

def _sudo(password: str) -> list: return [] if os.geteuid() == 0 else ["sudo", "-S", "-p", ""] if password else ["sudo", "-n"]

async def _do(argv: list, password: str) -> list:
    if not shutil.which(argv[0]): raise ValueError(f"the program {argv[0]} is not on this machine")
    said = []
    try:
        async for line in drivers._run([*_sudo(password), *argv], stdin=password if password and os.geteuid() != 0 else None): said.append(line.get("line", ""))
    except RuntimeError as e:
        if "password is required" in str(e) or "incorrect password" in str(e).lower() or "sorry, try again" in str(e).lower(): raise ValueError(f"""{" ".join(argv[:3])}: needs the machine's administrator (sudo) password{" - the one given was not accepted" if password else ""}""")
        raise ValueError(str(e))
    return said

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
