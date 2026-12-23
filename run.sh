#!/bin/sh
# Runs the node, restarting it if it exits. On a phone it also holds a wake lock, if Termux:API is there.
cd "$(dirname "$0")"
export MAGPIE_SUPERVISED=1   # this loop starts the node again when it exits, so a portal may ask it to restart
command -v termux-wake-lock >/dev/null && termux-wake-lock
[ -n "$TERMUX_VERSION" ] && { sh phone_limits.sh check || echo "[run] until then Android may end the node or its programs at any time"; }
while true; do
  .venv/bin/python magpie.py; code=$?
  [ $code = 137 ] && [ -n "$TERMUX_VERSION" ] && echo "[run] Android ended the node (signal 9): sh phone_limits.sh check"
  echo "[run] node exited ($code), restarting in 5 s"; sleep 5
done
