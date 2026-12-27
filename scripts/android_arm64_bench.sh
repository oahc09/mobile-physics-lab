#!/usr/bin/env bash
# Android arm64-v8a build, size report and on-device benchmark for mobile-physics-lab.
#
#   scripts/android_arm64_bench.sh --build-only
#   scripts/android_arm64_bench.sh [--serial SERIAL] [--steps N] [--duration-sec S] [--out DIR]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NDK="${ANDROID_NDK:-/workspace/android-sdk/ndk/27.3.13750724}"
BUILD_DIR="${MPHYS_ANDROID_BUILD_DIR:-$ROOT/build-android-arm64}"
OUT_DIR="$ROOT/build-android-arm64-report"
BUILD_ONLY=0
SERIAL="${ANDROID_SERIAL:-}"
STEPS=300
WARMUP=30
DURATION=60
THREADS=0
WORKLOAD=all
API=24
DEVICE_DIR=/data/local/tmp/mphys_bench

usage() {
  cat <<EOF
usage: $0 [options]
  --build-only        cross-compile and report sizes without a device
  --build-dir DIR     CMake build directory (default: build-android-arm64)
  --out DIR           report directory (default: build-android-arm64-report)
  --serial SERIAL     adb device serial
  --workload NAME     rigid2d_stack|cloth3d_grid|mixed_lod_world|all (default: all)
  --steps N           measured steps per run (default: 300)
  --warmup N          warmup steps (default: 30)
  --duration-sec S    sustained thermal run length (default: 60)
  --threads K         optimized worker threads (default: 0 = auto)
  --api LEVEL         Android API level (default: 24)
Environment: ANDROID_NDK, ADB, ANDROID_SERIAL
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --build-only) BUILD_ONLY=1; shift ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    --serial) SERIAL="$2"; shift 2 ;;
    --workload) WORKLOAD="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --duration-sec) DURATION="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --api) API="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

TOOLCHAIN="$NDK/build/cmake/android.toolchain.cmake"
[ -f "$TOOLCHAIN" ] || { echo "Android NDK toolchain not found: $TOOLCHAIN (set ANDROID_NDK)" >&2; exit 1; }
LLVM_BIN="$(echo "$NDK"/toolchains/llvm/prebuilt/*/bin)"
SIZE="$LLVM_BIN/llvm-size"
STRIP="$LLVM_BIN/llvm-strip"
[ -x "$SIZE" ] && [ -x "$STRIP" ] || { echo "llvm-size/llvm-strip not found in $LLVM_BIN" >&2; exit 1; }

mkdir -p "$OUT_DIR" "$BUILD_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

GEN=()
command -v ninja >/dev/null 2>&1 && GEN=(-G Ninja)
cmake -S "$ROOT" -B "$BUILD_DIR" ${GEN[@]+"${GEN[@]}"} \
  -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM="android-$API" \
  -DANDROID_STL=c++_static \
  -DCMAKE_BUILD_TYPE=Release \
  -DMPHYS_BUILD_TESTS=OFF -DMPHYS_BUILD_GYM=OFF -DMPHYS_BUILD_EXT_GLTF=OFF \
  -DMPHYS_BUILD_EXT_VAT=OFF -DMPHYS_BUILD_EXT_ANDROID_BRIDGE=OFF \
  -DMPHYS_BUILD_EXT_THEME_SCHEMA=OFF -DMPHYS_BUILD_VIS=OFF > "$OUT_DIR/cmake.log" 2>&1 \
  || { cat "$OUT_DIR/cmake.log" >&2; exit 1; }
cmake --build "$BUILD_DIR" --target mphys physics_mobile_bench --parallel > "$OUT_DIR/build.log" 2>&1 \
  || { cat "$OUT_DIR/build.log" >&2; exit 1; }
WARNINGS=$(grep -c "warning:" "$OUT_DIR/build.log" || true)

LIB="$BUILD_DIR/libmphys.a"
BIN="$BUILD_DIR/physics_mobile_bench"
"$STRIP" --strip-unneeded -o "$OUT_DIR/libmphys.stripped.a" "$LIB"
"$STRIP" --strip-all -o "$OUT_DIR/physics_mobile_bench.stripped" "$BIN"

bytes() { wc -c < "$1" | tr -d ' '; }
# Sum section sizes; for archives llvm-size lists every member.
sections() {
  "$SIZE" -A "$1" | awk '
    $2 ~ /^[0-9]+$/ {
      if ($1 ~ /^\.text/) t += $2
      else if ($1 ~ /^\.rodata/) r += $2
      else if ($1 ~ /^\.data/) d += $2
      else if ($1 ~ /^\.bss/) b += $2
    }
    END { printf "%d %d %d %d\n", t, r, d, b }'
}
read -r LT LR LD LB < <(sections "$LIB")
read -r BT BR BD BB < <(sections "$BIN")
LIB_RAW=$(bytes "$LIB"); LIB_STRIP=$(bytes "$OUT_DIR/libmphys.stripped.a")
BIN_RAW=$(bytes "$BIN"); BIN_STRIP=$(bytes "$OUT_DIR/physics_mobile_bench.stripped")
rm -f "$OUT_DIR/libmphys.stripped.a" "$OUT_DIR/physics_mobile_bench.stripped"
NDK_REV=$(sed -n 's/^Pkg.Revision *= *//p' "$NDK/source.properties" 2>/dev/null || echo unknown)

cat > "$OUT_DIR/arm64_size.json" <<EOF
{"abi":"arm64-v8a","ndk":"$NDK_REV","api":$API,"build_type":"Release","warnings":$WARNINGS,
 "libmphys_a":{"unstripped_bytes":$LIB_RAW,"stripped_bytes":$LIB_STRIP,"text":$LT,"rodata":$LR,"data":$LD,"bss":$LB},
 "physics_mobile_bench":{"unstripped_bytes":$BIN_RAW,"stripped_bytes":$BIN_STRIP,"text":$BT,"rodata":$BR,"data":$BD,"bss":$BB}}
EOF

cat > "$OUT_DIR/arm64_size.md" <<EOF
## Android arm64-v8a build size (NDK $NDK_REV, API $API, Release, warnings: $WARNINGS)

| artifact | unstripped bytes | stripped bytes | .text | .rodata | .data | .bss |
|---|---|---|---|---|---|---|
| libmphys.a | $LIB_RAW | $LIB_STRIP | $LT | $LR | $LD | $LB |
| physics_mobile_bench | $BIN_RAW | $BIN_STRIP | $BT | $BR | $BD | $BB |
EOF
cat "$OUT_DIR/arm64_size.md"

if [ "$BUILD_ONLY" = 1 ]; then
  echo "reports written to $OUT_DIR"
  exit 0
fi

ADB_BIN="${ADB:-}"
if [ -z "$ADB_BIN" ]; then
  if command -v adb >/dev/null 2>&1; then ADB_BIN=adb
  elif [ -x "$(dirname "$(dirname "$NDK")")/platform-tools/adb" ]; then ADB_BIN="$(dirname "$(dirname "$NDK")")/platform-tools/adb"
  else echo "adb not found (set ADB)" >&2; exit 1; fi
fi
adb_() { if [ -n "$SERIAL" ]; then "$ADB_BIN" -s "$SERIAL" "$@"; else "$ADB_BIN" "$@"; fi; }
sh_() { adb_ shell "$@" | tr -d '\r'; }

adb_ get-state >/dev/null 2>&1 || { echo "no adb device available; use --build-only or connect a device" >&2; exit 1; }
ABI=$(sh_ getprop ro.product.cpu.abi)
[ "$ABI" = "arm64-v8a" ] || { echo "device ABI is $ABI, expected arm64-v8a" >&2; exit 1; }

MODEL=$(sh_ getprop ro.product.model)
MANUF=$(sh_ getprop ro.product.manufacturer)
SOC=$(sh_ getprop ro.soc.model)
[ -n "$SOC" ] || SOC=$(sh_ getprop ro.board.platform)
HW=$(sh_ getprop ro.hardware)
RELEASE=$(sh_ getprop ro.build.version.release)
sh_ 'for c in /sys/devices/system/cpu/cpu[0-9]*; do echo "$(basename $c) capacity=$(cat $c/cpu_capacity 2>/dev/null) max_khz=$(cat $c/cpufreq/cpuinfo_max_freq 2>/dev/null)"; done' > "$OUT_DIR/cpu_topology.txt"

sh_ mkdir -p "$DEVICE_DIR"
adb_ push "$BIN" "$DEVICE_DIR/physics_mobile_bench" >/dev/null
sh_ chmod 755 "$DEVICE_DIR/physics_mobile_bench"
RUN="$DEVICE_DIR/physics_mobile_bench --workload $WORKLOAD --steps $STEPS --warmup $WARMUP --threads $THREADS"

# One sample line: epoch current_uA voltage_uV battery_dC max_thermal_mC max_cpufreq_kHz
sample() {
  sh_ 'b=/sys/class/power_supply/battery
c=$(cat $b/current_now 2>/dev/null); v=$(cat $b/voltage_now 2>/dev/null); t=$(cat $b/temp 2>/dev/null)
if [ -z "$v" ] || [ -z "$t" ]; then
  d=$(dumpsys battery)
  [ -z "$v" ] && v=$(echo "$d" | awk "/voltage:/{print \$2*1000; exit}")
  [ -z "$t" ] && t=$(echo "$d" | awk "/temperature:/{print \$2; exit}")
fi
m=0; for z in /sys/class/thermal/thermal_zone*/temp; do x=$(cat $z 2>/dev/null) || continue; case $x in ""|*[!0-9-]*) continue;; esac; [ $x -gt $m ] && [ $x -lt 200000 ] && m=$x; done
f=0; for q in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq; do x=$(cat $q 2>/dev/null) || continue; [ $x -gt $f ] && f=$x; done
echo "$(date +%s) ${c:-NA} ${v:-NA} ${t:-NA} $m $f"'
}

SAMPLER_PID=""
start_sampler() {
  local file="$1"
  echo "epoch current_uA voltage_uV battery_dC thermal_max_mC cpufreq_max_kHz" > "$file"
  ( while true; do sample >> "$file" || true; sleep 1; done ) &
  SAMPLER_PID=$!
}
stop_sampler() {
  if [ -n "$SAMPLER_PID" ]; then kill "$SAMPLER_PID" 2>/dev/null || true; wait "$SAMPLER_PID" 2>/dev/null || true; SAMPLER_PID=""; fi
}
trap stop_sampler EXIT

start_sampler "$OUT_DIR/idle_samples.txt"; sleep 5; stop_sampler

start_sampler "$OUT_DIR/ab_samples.txt"
set +e
sh_ "$RUN --mode compare --json $DEVICE_DIR/ab.json --md $DEVICE_DIR/ab.md" > "$OUT_DIR/ab_stdout.txt"
AB_RC=$?
set -e
stop_sampler
adb_ pull "$DEVICE_DIR/ab.json" "$OUT_DIR/ab.json" >/dev/null
adb_ pull "$DEVICE_DIR/ab.md" "$OUT_DIR/ab.md" >/dev/null

THERMAL_WORKLOAD=$WORKLOAD
[ "$THERMAL_WORKLOAD" = all ] && THERMAL_WORKLOAD=cloth3d_grid
start_sampler "$OUT_DIR/thermal_samples.txt"
set +e
sh_ "$DEVICE_DIR/physics_mobile_bench --workload $THERMAL_WORKLOAD --mode optimized --steps 30 --warmup $WARMUP --threads $THREADS --duration-sec $DURATION --json $DEVICE_DIR/thermal.json --md $DEVICE_DIR/thermal.md" > "$OUT_DIR/thermal_stdout.txt"
TH_RC=$?
set -e
stop_sampler
adb_ pull "$DEVICE_DIR/thermal.json" "$OUT_DIR/thermal.json" >/dev/null
adb_ pull "$DEVICE_DIR/thermal.md" "$OUT_DIR/thermal.md" >/dev/null

# current_now is assumed to be microamps and voltage_now microvolts (Linux power_supply ABI).
summarize() {
  awk 'NR>1 {
    n++
    if ($2!="NA" && $3!="NA") { c=$2<0?-$2:$2; p=c*$3/1e9; ps+=p; pn++; if (p>pm) pm=p }
    if ($4!="NA") { bt=$4/10; if (!bs) bs=bt; be=bt }
    if ($5>0) { tt=$5/1000; if (!ts) ts=tt; te=tt; if (tt>tm) tm=tt }
    if ($6>0) { fs+=$6; fn++; if (!fmin || $6<fmin) fmin=$6 }
  } END {
    printf "{\"samples\":%d,\"power_avg_mw\":%s,\"power_max_mw\":%s,\"battery_start_c\":%s,\"battery_end_c\":%s,\"thermal_start_c\":%s,\"thermal_end_c\":%s,\"thermal_max_c\":%s,\"cpufreq_avg_khz\":%s,\"cpufreq_min_khz\":%s}",
      n, pn?sprintf("%.1f",ps/pn):"null", pn?sprintf("%.1f",pm):"null",
      bs?bs:"null", be?be:"null", ts?ts:"null", te?te:"null", tm?tm:"null",
      fn?sprintf("%.0f",fs/fn):"null", fn?fmin:"null"
  }' "$1"
}
IDLE=$(summarize "$OUT_DIR/idle_samples.txt")
ABS=$(summarize "$OUT_DIR/ab_samples.txt")
THS=$(summarize "$OUT_DIR/thermal_samples.txt")
esc() { printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'; }

{
  printf '{"device":{"manufacturer":"%s","model":"%s","soc":"%s","hardware":"%s","android":"%s","abi":"%s","cpu_topology":[' \
    "$(esc "$MANUF")" "$(esc "$MODEL")" "$(esc "$SOC")" "$(esc "$HW")" "$(esc "$RELEASE")" "$ABI"
  awk 'NF{printf "%s\"%s\"", (i++?",":""), $0}' "$OUT_DIR/cpu_topology.txt"
  printf ']},"size":%s,"idle":%s,"ab_power":%s,"thermal":%s,"ab":%s,"sustained":%s}\n' \
    "$(cat "$OUT_DIR/arm64_size.json")" "$IDLE" "$ABS" "$THS" "$(cat "$OUT_DIR/ab.json")" "$(cat "$OUT_DIR/thermal.json")"
} > "$OUT_DIR/device_report.json"

{
  echo "# Android arm64 on-device report"
  echo
  echo "- device: $MANUF $MODEL (SoC $SOC, hardware $HW, Android $RELEASE, $ABI)"
  echo "- A/B exit code: $AB_RC, sustained exit code: $TH_RC"
  echo
  echo '```'; cat "$OUT_DIR/cpu_topology.txt"; echo '```'
  echo
  cat "$OUT_DIR/arm64_size.md"
  echo
  echo "## Power and thermal"
  echo
  echo "- idle: $IDLE"
  echo "- A/B: $ABS"
  echo "- sustained ($THERMAL_WORKLOAD, $DURATION s): $THS"
  echo
  cat "$OUT_DIR/ab.md"
  echo
  cat "$OUT_DIR/thermal.md"
} > "$OUT_DIR/device_report.md"

echo "device report written to $OUT_DIR/device_report.{json,md}"
[ "$AB_RC" = 0 ] && [ "$TH_RC" = 0 ]
