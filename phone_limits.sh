#!/data/data/com.termux/files/usr/bin/sh
# What Android does to programs that run for hours in Termux, and how to allow it. Works on any Android with Termux; nothing here contacts another machine.
#   sh phone_limits.sh check   what this phone does now, and the way to change it here
#   sh phone_limits.sh pair    without root or a computer: connects the phone to itself (Wireless debugging), so that fix can work
#   sh phone_limits.sh fix     allows long-running programs (needs root, or pair once before)
#   sh phone_limits.sh undo    puts Android's own rules back
#   sh phone_limits.sh why     why Android ended Termux or its programs lately (needs root, or pair)
# Since Android 12 the system ends the programs an app has started when there are more than 32 of them on the whole phone, or when they use much processor time while the app is not on the screen: a language model does exactly that. The program is gone at once (signal 9), without a word in its own log.
# This same file is in the portal's repository (phone/) and in Magpie's; each works alone.
APP=${TERMUX_APP__PACKAGE_NAME:-com.termux}
API=$(getprop ro.build.version.sdk 2>/dev/null)
FLAG=settings_enable_monitor_phantom_procs

say() { printf '%s\n' "$*"; }
ROOT=""; ADB=""
command -v su >/dev/null 2>&1 && [ "$(su -c 'id -u' 2>/dev/null)" = 0 ] && ROOT=1
[ -z "$ROOT" ] && command -v adb >/dev/null 2>&1 && [ "$(adb get-state 2>/dev/null)" = device ] && ADB=1
may() { [ -n "$ROOT$ADB" ]; }
sys() { if [ -n "$ROOT" ]; then su -c "$1" </dev/null; else adb shell "$1" </dev/null; fi; }   # one command as root, or as the phone's own debugging user

state() {   # "on" (Android ends programs), "off", or "unknown"
  [ "${API:-0}" -lt 31 ] && { echo off; return; }
  if may; then v=$(sys "settings get global $FLAG" 2>/dev/null | tr -d '\r'); else v=$(getprop persist.sys.fflag.override.$FLAG); fi
  [ "$v" = false ] || [ "$v" = 0 ] && { echo off; return; }
  if may; then
    most=$(sys "device_config get activity_manager max_phantom_processes" 2>/dev/null | tr -d '\r')
    [ "$API" = 31 ] && [ "${most:-null}" != null ] && [ "$most" -gt 1000 ] 2>/dev/null && { echo off; return; }
    echo on
  else echo unknown; fi
}

battery() { may && { sys "dumpsys deviceidle whitelist" 2>/dev/null | grep -q ",$APP," && echo free || echo limited; } || echo unknown; }

check() {
  [ -n "$API" ] || { say "This is not an Android phone: nothing to do here."; return 0; }
  S=$(state); B=$(battery)
  say "Android API $API, $([ -n "$ROOT" ] && echo "with root" || { [ -n "$ADB" ] && echo "connected to itself (adb)" || echo "no root, not connected to itself"; })"
  case $S in
    off) say "Programs: OK - Android leaves them alone.";;
    on) say "Programs: ENDED BY ANDROID - it stops them when they work hard in the background.";;
    unknown) say "Programs: cannot be seen from here. On Android 12 and later they are ended unless you allowed them.";;
  esac
  case $B in free) say "Battery: OK - Termux may run while the phone sleeps.";; limited) say "Battery: LIMITED - Android pauses Termux while the phone sleeps.";; *) say "Battery: cannot be seen from here. Settings > Apps > Termux > Battery > Unrestricted.";; esac
  [ "$S" = off ] && [ "$B" != limited ] && return 0
  say ""
  if may; then say "Next: sh $0 fix"; return 1; fi
  if [ "$API" -ge 34 ]; then
    say "Next, in the phone's settings (no computer needed):"
    say "  1. About phone > tap Build number seven times"
    say "  2. Developer options > Disable child process restrictions: on"
    say "  3. Apps > Termux > Battery > Unrestricted"
    say "  4. restart the phone"
  else say "Next: sh $0 pair   (then: sh $0 fix)"; fi
  return 1
}

pair() {
  command -v adb >/dev/null 2>&1 || pkg install -y android-tools || return 1
  say "In the phone's settings: About phone > tap Build number seven times. Then Developer options > Wireless debugging: on, and open it (the phone has to be in a Wi-Fi)."
  say "Tap Pair device with pairing code and keep that window open: use split screen, or it closes and the code changes."
  printf 'Port shown in that small window (after the colon): '; read -r P
  printf 'Pairing code (6 digits): '; read -r CODE
  adb pair "localhost:$P" "$CODE" || return 1
  printf 'Port on the Wireless debugging page itself (another number): '; read -r P
  adb connect "localhost:$P"
  sleep 1
  [ "$(adb get-state 2>/dev/null)" = device ] && say "Connected. Next: sh $0 fix   (afterwards Wireless debugging can be switched off again)" || { say "Not connected: check the port and try again."; return 1; }
}

fix() {
  [ "${API:-0}" -ge 23 ] || { say "Nothing to change on this Android."; return 0; }
  may || { say "This needs root or a connection to the phone itself: sh $0 pair"; return 1; }
  if [ "$API" -ge 32 ]; then sys "settings put global $FLAG false"; fi
  if [ "$API" = 31 ]; then sys "device_config set_sync_disabled_for_tests persistent"; sys "device_config put activity_manager max_phantom_processes 2147483647"; fi
  for a in "$APP" "$APP.boot" "$APP.api"; do sys "pm path $a" >/dev/null 2>&1 && { sys "dumpsys deviceidle whitelist +$a" >/dev/null; sys "cmd appops set $a RUN_ANY_IN_BACKGROUND allow" >/dev/null 2>&1; }; done
  check; R=$?
  say "Some makers (Samsung, Xiaomi, Huawei, OnePlus) have a battery manager of their own: allow Termux there too."
  return $R
}

undo() {
  may || { say "This needs root or a connection to the phone itself: sh $0 pair"; return 1; }
  if [ "$API" -ge 32 ]; then sys "settings delete global $FLAG" >/dev/null; fi
  if [ "$API" = 31 ]; then sys "device_config set_sync_disabled_for_tests none"; sys "device_config delete activity_manager max_phantom_processes" >/dev/null; fi
  for a in "$APP" "$APP.boot" "$APP.api"; do sys "dumpsys deviceidle whitelist -$a" >/dev/null 2>&1; done
  say "Android's own rules are back."
}

why() {
  may || { say "This needs root or a connection to the phone itself: sh $0 pair"; return 1; }
  say "--- How Termux ended lately (Android 11 and later)"; sys "dumpsys activity exit-info $APP" 2>/dev/null | grep -iE "timestamp|reason|description" | head -30
  say "--- What Android wrote about ending programs since it started"; sys "logcat -d -b system,main,events" 2>/dev/null | grep -iE "phantom|excessive cpu|am_kill|lowmemorykiller|Killing .*$APP" | tail -20
  say "PhantomProcess / excessive cpu: sh $0 fix. lowmemorykiller: too little memory, use a smaller model or fewer modules."
}

case ${1:-check} in check|pair|fix|undo|why) ${1:-check};; *) sed -n '2,8p' "$0";; esac
