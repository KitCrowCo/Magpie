"""core/root_helper.py - the root helper: a small service of its own, running as root, that runs for one Magpie user only the administrator steps its rule list allows, and nothing else.
It is installed by the owner from the portal (Settings > Machines > the machine > Administrator steps, with the machine's password, once); a copy of this file and of the rule list are placed where only root can change them (/usr/local/lib/magpie-root/<user>/, /etc/magpie/root_rules-<user>.json), so Magpie - or anything running as its user - cannot widen what it may do.
One request per connection on a Unix socket only that user (and root) may open, the asker checked by the kernel's own word (SO_PEERCRED): {"argv": [...], "env": {...}} in, its output lines out ({"line"}), then {"rc"}; a command no rule allows answers {"refused"}. Every request, allowed or not, is written to the system journal (this service's output).
Only the Python standard library: it runs on the machine's own python3, outside any environment Magpie made.
Usage (by its systemd unit): python3 root_helper.py <user> <rules file>"""
import os, re, sys, json, pwd, shlex, shutil, socket, struct, asyncio

PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"   # programs are found here only, whatever the asker's PATH
ENV_OK = {"DEBIAN_FRONTEND"}   # the only environment an asker may set for a step

def rules(path: str) -> list:
    """The rule list, read for every request (a reinstall takes effect at once), each match with its {PART}s filled."""
    d = json.loads(open(path).read())
    fill = lambda m: re.sub(r"\{([A-Z]+)\}", lambda x: d["parts"][x.group(1)], m)
    return [{**r, "re": re.compile(fill(r["match"]))} for r in d["rules"]]

def allowed(argv: list, path: str) -> str: return next((r["id"] for r in rules(path) if r["re"].fullmatch(shlex.join(argv))), "")

def say(*parts): print(*parts, flush=True)   # the service's output is the journal: journalctl -u magpie-root-<user>

async def serve(reader, writer, uid: int, path: str):
    send = lambda m: writer.write((json.dumps(m) + "\n").encode())
    try:
        pid, peer, _ = struct.unpack("3i", writer.get_extra_info("socket").getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))
        req = json.loads(await reader.readline())   # read before any answer, so a refusal reaches the asker whole
        if peer not in (uid, 0):
            say(f"REFUSE pid {pid}: uid {peer} is not this helper's user")
            return send({"refused": f"asked by uid {peer}: this helper answers uid {uid} only"})
        argv, env = [str(a) for a in req.get("argv") or []], {k: str(v) for k, v in (req.get("env") or {}).items() if k in ENV_OK}
        rid, exe = allowed(argv, path) if argv else "", shutil.which(argv[0], path=PATH) if argv else None
        say(f"""{"ALLOW " + rid if rid and exe else "REFUSE"} pid {pid}: {shlex.join(argv)}""")
        if not rid: return send({"refused": f"no rule allows: {shlex.join(argv)}"})
        if not exe: return send({"refused": f"{argv[0]} is not on this machine"})
        proc = await asyncio.create_subprocess_exec(exe, *argv[1:], env={"PATH": PATH, "LANG": "C.UTF-8", **env}, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        async for raw in proc.stdout:
            send({"line": raw.decode(errors="replace").rstrip()})
            await writer.drain()
        send({"rc": await proc.wait()})
        say(f"done {rid} pid {pid}: exit {proc.returncode}")
    except (ValueError, KeyError, OSError) as e: send({"refused": f"bad request: {e}"})
    finally:
        try: await writer.drain()
        finally: writer.close()

async def main(user: str, path: str):
    u = pwd.getpwnam(user)
    sock = f"/run/magpie-root-{user}/helper.sock"   # the unit's RuntimeDirectory: made at start, removed at stop
    if os.path.exists(sock): os.unlink(sock)
    rules(path)   # a rule list that does not read stops the service at once, with its error in the journal
    server = await asyncio.start_unix_server(lambda r, w: serve(r, w, u.pw_uid, path), sock)
    os.chown(sock, 0, u.pw_gid)
    os.chmod(sock, 0o660)
    say(f"root helper for {user} (uid {u.pw_uid}) on {sock}, rules {path}")
    async with server: await server.serve_forever()

if __name__ == "__main__": asyncio.run(main(sys.argv[1], sys.argv[2]))
