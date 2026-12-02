"""modules/voice_train/listing.py - what this program offers, for the node's list (module.json "call"): one entry, the trainer itself, so a portal finds the machines that can train a voice the way it finds any other capability."""
from core import settings

def trainers() -> list: return [{"name": "piper-voice-trainer", "capabilities": ["voice_train", "voice_train_prepare", "voice_train_export", "voice_train_add", "voice_train_rows", "voice_train_edit", "voice_train_clip"], "size": 0, "format": "program", "notes": f"""fine-tunes Piper voices into {settings.location("audio_models") / "piper"}"""}]
