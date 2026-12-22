"""modules/lora_train/listing.py - what this program offers, for the node's list (module.json "call"): the trainer itself, so a portal finds the machines that can train an adapter the way it finds a model."""

def trainers() -> list: return [{"name": "lora-trainer", "capabilities": ["lora_train"], "size": 0}]
