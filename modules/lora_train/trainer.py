"""modules/lora_train/trainer.py - one training of an adapter, as a process of its own: started by worker.py with a job file, it takes the memory it needs and gives all of it back by ending.
The base model is the GGUF file the machine already runs. Its weights stay as they are, packed; only the small adapter beside them learns, so no other copy of the model is fetched and the adapter fits exactly that file.
Nothing here asks the network anything (OFFLINE below, set before the libraries load).
Each line written to stdout is one JSON object: {"status"}, {"step", "of", "loss", "left_s"}, {"held_out"}, and at the end {"result"}, {"paused"} or {"error"}.
Told to stop (SIGTERM), it ends as paused: at once while it loads, measures or writes the adapter (nothing is lost by doing that again), else after the example it is on, keeping a checkpoint of the last whole step; started again with the same job it goes on from there."""
import os
OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1", "UNSLOTH_DISABLE_STATISTICS": "1", "WANDB_DISABLED": "true", "TOKENIZERS_PARALLELISM": "false"}
os.environ.update(OFFLINE)
import sys, json, time, math, random, shutil, signal
from pathlib import Path

JOB = json.loads(Path(sys.argv[1]).read_text())
OUT, STOP = Path(JOB["work"]), {"now": False, "learning": False}
if hasattr(os, "nice"): os.nice(10)   # the machine still has to answer the portal while this takes everything else
REAL, sys.stdout = sys.stdout, sys.stderr   # what the libraries print goes to the log, so that stdout holds only this program's lines

def told(*_):
    STOP["now"] = True
    if not STOP["learning"]:
        os.write(REAL.fileno(), b'{"paused": true}\n')
        os._exit(0)

signal.signal(signal.SIGTERM, told)

class Aside(Exception): """Raised between two examples once the program was told to stop."""

def say(**o): print(json.dumps(o, ensure_ascii=False), file=REAL, flush=True)

# --- Examples ---

def rows(tok, most: int) -> list:
    """Each conversation as tokens, with only its last answer learnt from (the rest is marked -100). A conversation longer than `most` loses its oldest messages, never its first (who the AI is) or its answer."""
    out, ids = [], lambda msgs, open_: tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=open_, return_dict=False)
    for line in Path(JOB["examples"]).read_text(encoding="utf-8").splitlines():
        msgs = [{"role": m["role"], "content": str(m["content"])} for m in json.loads(line)["messages"]] if line.strip() else []
        if not msgs or msgs[-1]["role"] != "assistant" or not msgs[-1]["content"].strip(): continue
        head = msgs[:1] if msgs[0]["role"] == "system" else []
        talk = msgs[len(head):]
        while True:
            asked, whole = ids(head + talk[:-1], True), ids(head + talk, False)
            if len(whole) <= most or len(talk) <= 2: break
            talk = talk[1:]
            while len(talk) > 2 and talk[0]["role"] != "user": talk = talk[1:]
        n = next((i for i, (a, b) in enumerate(zip(asked, whole)) if a != b), len(asked))
        if len(whole) > most or len(whole) - n < 2: continue
        out.append({"input_ids": whole, "labels": [-100] * n + whole[n:]})
    return out

# --- Training ---

def main():
    import torch
    from unsloth import FastModel, is_bfloat16_supported
    from transformers import Trainer, TrainingArguments, TrainerCallback
    gguf, gpu = Path(JOB["model"]), torch.cuda.is_available()
    say(status=f"""loading {gguf.name} on {torch.cuda.get_device_name(0) if gpu else "the processor"}""", gpu=gpu)
    most = int(JOB.get("max_tokens") or 2048)
    model, tok = FastModel.from_pretrained(str(gguf.parent), gguf_file=gguf.name, gguf_packed=True, max_seq_length=most, local_files_only=True, **({"offload_layers": "auto"} if gpu else {}))
    tok = getattr(tok, "tokenizer", tok)
    data = rows(tok, most)
    if len(data) < 2: raise ValueError(f"""{len(data)} usable example(s) of at most {most} tokens: gather and judge more answers first""")
    random.Random(7).shuffle(data)
    held = max(1, min(64, int(len(data) * float(JOB.get("held_out", 0.1)))))
    test, train = data[:held], data[held:]
    model = FastModel.get_peft_model(model, r=int(JOB.get("rank") or 16), lora_alpha=int(JOB.get("alpha") or JOB.get("rank") or 16), lora_dropout=0, bias="none", finetune_vision_layers=False, finetune_language_layers=True, finetune_attention_modules=True, finetune_mlp_modules=bool(JOB.get("experts")), use_gradient_checkpointing="unsloth", random_state=3407)
    many = int(JOB.get("batch") or 4)
    epochs, per = float(JOB.get("epochs") or 3), max(1, math.ceil(len(train) / many))
    of = max(1, math.ceil(per * epochs))
    say(status=f"{len(train)} examples to learn from, {len(test)} held out, {of} steps of {many}", examples=len(train), held_out_n=len(test), of=of, trained=sum(p.numel() for p in model.parameters() if p.requires_grad))

    def pad(batch):
        w = max(len(b["input_ids"]) for b in batch)
        full = lambda k, v: torch.tensor([list(b[k]) + [v] * (w - len(b[k])) for b in batch])
        return {"input_ids": full("input_ids", tok.pad_token_id or 0), "labels": full("labels", -100), "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (w - len(b["input_ids"])) for b in batch])}

    began, kept = {"t": 0.0, "step": 0}, {"t": time.time(), "part": 0}
    def aside():
        if STOP["now"]: raise Aside()
    class Tell(TrainerCallback):
        def on_train_begin(self, args, state, control, **_):
            began.update(t=time.time(), step=state.global_step)
            aside()
        def on_substep_end(self, args, state, control, **_):
            kept["part"] += 1
            say(part=kept["part"])
            aside()
        def on_prediction_step(self, args, state, control, **_):
            kept["part"] += 1
            say(part=kept["part"])
        def on_step_end(self, args, state, control, **_):
            aside()
            if state.global_step >= state.max_steps or time.time() - kept["t"] > float(JOB.get("keep_every_s") or 1800):
                control.should_save = True
                kept["t"] = time.time()
        def on_log(self, args, state, control, logs=None, **_):
            if "loss" in (logs or {}): say(step=state.global_step, of=state.max_steps, loss=round(float(logs["loss"]), 4), left_s=round((time.time() - began["t"]) / max(1, state.global_step - began["step"]) * (state.max_steps - state.global_step)))

    args = TrainingArguments(output_dir=str(OUT / "checkpoints"), per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=many, num_train_epochs=epochs, learning_rate=float(JOB.get("rate") or 1e-4), warmup_steps=min(10, of // 10), lr_scheduler_type="cosine", logging_steps=1, save_strategy="steps", save_steps=10 ** 9, save_total_limit=2, report_to="none", optim="adamw_torch", seed=3407, remove_unused_columns=False, prediction_loss_only=True, **({"bf16": True} if gpu and is_bfloat16_supported() else {"fp16": True} if gpu else {"use_cpu": True}))
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=test, data_collator=pad, callbacks=[Tell()])
    measured = OUT / "measured.json"
    m = json.loads(measured.read_text()) if measured.exists() else {}
    if "before" not in m:
        say(status="measuring the model as it is on the held out examples")
        m["before"] = round(float(trainer.evaluate()["eval_loss"]), 4)
        measured.write_text(json.dumps(m))
        say(held_out=m["before"], when="before")
    last = max((OUT / "checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]), default=None)
    say(status=f"going on from step {last.name.split('-')[1]}" if last else "training")
    try:
        STOP["learning"] = True
        trainer.train(resume_from_checkpoint=str(last) if last else None)
        STOP["learning"] = False
    except Aside:
        done = trainer.state.global_step
        if done and not (OUT / "checkpoints" / f"checkpoint-{done}").exists(): trainer._save_checkpoint(trainer.model, trial=None)   # the examples of an unfinished step have changed no weight yet, so this is the last whole step
        return say(paused=True, step=max(done, int(last.name.split("-")[1]) if last else 0), of=of)
    say(status="measuring what it learnt on the held out examples")
    m["after"] = round(float(trainer.evaluate()["eval_loss"]), 4)
    measured.write_text(json.dumps(m))
    say(held_out=m["after"], when="after")
    say(status="writing the adapter")
    tmp = OUT / "adapter"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(str(OUT / "peft"))
    model.save_pretrained_gguf(str(tmp), tok, save_method="lora", quantization_method="f16")
    made = max(tmp.parent.rglob("*.gguf"), key=lambda p: p.stat().st_mtime)
    to = Path(JOB["to"])
    if to.exists(): raise FileExistsError(f"{to.name} is there already: an adapter is never written over")
    shutil.copy2(made, to.with_suffix(".part"))
    to.with_suffix(".part").rename(to)
    say(result={"lora": to.name, "model": gguf.stem, "before": m["before"], "after": m["after"], "steps": of, "examples": len(train), "held_out": len(test), "mb": round(to.stat().st_size / 1e6, 1)})

if __name__ == "__main__":
    try: main()
    except Exception as e:
        import traceback
        traceback.print_exc()
        say(error=f"{type(e).__name__}: {e}")
        sys.exit(1)
