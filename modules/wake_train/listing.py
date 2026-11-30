"""modules/wake_train/listing.py - what this program offers, for the node's list (module.json "call"): one entry, the trainer itself, so a portal finds the machines that can train a wake word the way it finds any other capability."""
from core import settings

def trainers() -> list: return [{"name": "wake-word-trainer", "capabilities": ["wake_train"], "size": 0, "format": "program", "notes": f"""trains openWakeWord models into {settings.location("audio_models") / "wakeword"}"""}]
