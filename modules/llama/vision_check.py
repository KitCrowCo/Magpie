"""Which vision projector each model on this node gets, and why - the same answer the portal's model window shows, without the portal.
Run from the node's folder: .venv/bin/python -m modules.llama.vision_check [part of a model name]"""
import sys
from core import settings
from modules.llama import module as L

def main(part: str = ""):
    settings.load()   # node.json and the manager's settings, as the running node has them
    for m in L.scan_models():
        if part.lower() not in m["name"].lower(): continue
        v, me = L.vision_facts(m), L.ident(m["path"])
        print(f"""{m["name"]}\n  header: architecture {me["arch"]}, width {me["width"]}, deepstack {me["deep"]}, multi-axis positions {me["mrope"]}\n  can be asked to: {", ".join(L._caps(m))}\n  projector: {v["file"] or "none"} ({v["how"]}){chr(10) + "  hint: " + v["hint"] if v["hint"] else ""}""")
    print(f"""\nProjectors under {L.local_dir()}:""")
    for p in L.projectors(): print(f"""  {p}: type {L.ident(p)["ptype"] or "not said"}, width {L.ident(p)["width"]}, deepstack {L.ident(p)["deep"]}, vision {L.ident(p)["vision"]}, audio {L.ident(p)["audio"]}, header name {L.ident(p)["named"] or "none"}""")

if __name__ == "__main__": main(" ".join(sys.argv[1:]))
