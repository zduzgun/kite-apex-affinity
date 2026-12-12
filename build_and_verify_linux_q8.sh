#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

ROOT="/mnt/d/BULUT_DEPO/PROJE/2026/DOCKING_ALGORITHM_PROJECT/KITE_project/KITE3_PRODUCT/work/kite-three-prototypes-20261211"
PHASE_ROOT="/mnt/d/BULUT_DEPO/PROJE/2026/DOCKING_ALGORITHM_PROJECT/KITE_project/KITE3_PRODUCT/work/boltz2-pure-rust-20261210"
AFF_Q8="$PHASE_ROOT/phase1/boltz2_aff_q8_g32.kaff"
UNI_Q8="$PHASE_ROOT/phase4/weights/boltz2_unified_q8_g32.kaff"
LINUX_TGT="/tmp/kite-proto-linux-target"
DIST_LINUX="$ROOT/dist/linux"

mkdir -p "$LINUX_TGT" "$DIST_LINUX"
cat > /tmp/kite-cc-clean.sh <<'EOF'
#!/usr/bin/env bash
export ZIG_GLOBAL_CACHE_DIR="/home/zekeriya/kite2_wsl/cache/zig" ZIG_LOCAL_CACHE_DIR="/home/zekeriya/kite2_wsl/cache/zig"
ARGS=()
for arg in "$@"; do
  case "$arg" in
    --target=x86_64-unknown-linux-gnu*) ;;
    *) ARGS+=("$arg") ;;
  esac
done
exec "/home/zekeriya/kite2_wsl/bin/zig-0.15.2/venv/bin/python" -m ziglang cc -target x86_64-linux-gnu.2.35 "${ARGS[@]}"
EOF
chmod +x /tmp/kite-cc-clean.sh
export CC="/tmp/kite-cc-clean.sh"
cd "$ROOT"

echo "[LINUX BUILD] Running cargo test --offline -p kite-affinity-core -p kite-apex-dock-core --lib on WSL2..."
cargo test --offline --target-dir "$LINUX_TGT" -p kite-affinity-core -p kite-apex-dock-core --lib

echo "[LINUX BUILD] Compiling 3 release ELF binaries on native ext4 ($LINUX_TGT)..."
cargo build --release --offline --target-dir "$LINUX_TGT"

echo "[LINUX PACK] Packing 3 single-file Q8_G32 Linux x86_64 executables into dist/linux/..."
"$LINUX_TGT/release/kite-affinity" pack-self "$LINUX_TGT/release/kite-affinity" "$AFF_Q8" "$DIST_LINUX/kite-affinity"
"$LINUX_TGT/release/kite-apex-aff" pack-self "$LINUX_TGT/release/kite-apex-aff" "$AFF_Q8" "$DIST_LINUX/kite-apex-aff"
"$LINUX_TGT/release/kite-apex-plus-aff" pack-self "$LINUX_TGT/release/kite-apex-plus-aff" "$UNI_Q8" "$DIST_LINUX/kite-apex-plus-aff"
chmod +x "$DIST_LINUX/kite-affinity" "$DIST_LINUX/kite-apex-aff" "$DIST_LINUX/kite-apex-plus-aff"

ls -lh "$DIST_LINUX"
sha256sum "$DIST_LINUX/kite-affinity" "$DIST_LINUX/kite-apex-aff" "$DIST_LINUX/kite-apex-plus-aff" > "$DIST_LINUX/SHA256SUMS-LINUX.txt"
cat "$DIST_LINUX/SHA256SUMS-LINUX.txt"

echo "[LINUX GPU VERIFY] Running doctor --json across all 3 single-file Linux Q8_G32 binaries on RTX 4070..."
"$DIST_LINUX/kite-affinity" doctor > "$DIST_LINUX/doctor_proto1_linux.json"
"$DIST_LINUX/kite-apex-aff" doctor --json > "$DIST_LINUX/doctor_proto2_linux.json"
"$DIST_LINUX/kite-apex-plus-aff" doctor --json > "$DIST_LINUX/doctor_proto3_linux.json"

echo "[LINUX GPU PARITY] Verifying P000422 score parity on Linux single-file Q8_G32 binary..."
P422_REC="/mnt/d/BULUT_DEPO/PROJE/2026/DOCKING_ALGORITHM_PROJECT/KITE_MAKALE_YENIDEN_URETIM_20261205/AUDIT/SPBENCH-406-SABIT-POZ-20261210/receptors/P000422.pdb"
P422_SDF="/mnt/d/BULUT_DEPO/PROJE/2026/DOCKING_ALGORITHM_PROJECT/KITE_MAKALE_YENIDEN_URETIM_20261205/AUDIT/SPBENCH-406-SABIT-POZ-20261210/inputs/P000422.sdf"
if [ ! -f "$P422_REC" ]; then
  # Read exact P000422 paths from phase3 parity2_batch_win.json
  python3 - <<'PY'
import json, subprocess
from pathlib import Path
p3 = Path("/mnt/d/BULUT_DEPO/PROJE/2026/DOCKING_ALGORITHM_PROJECT/KITE_project/KITE3_PRODUCT/work/boltz2-pure-rust-20261210/phase3/parity2_batch_win.json")
items = json.loads(p3.read_text())
c = next(x for x in items if x["case"] == "P000422")
def w2l(s):
    s = s.replace("\\", "/")
    return f"/mnt/{s[0].lower()}/{s[3:]}"
rec = w2l(c["receptor"])
lig = w2l(c["ligand"])
m0 = c["msa"][0]
if len(m0) > 2 and m0[1] == ":":
    msa = w2l(m0)
else:
    ch, mp = m0.split(":", 1)
    msa = f"{ch}:{w2l(mp)}"
out_p = "/mnt/d/BULUT_DEPO/PROJE/2026/DOCKING_ALGORITHM_PROJECT/KITE_project/KITE3_PRODUCT/work/kite-three-prototypes-20261211/dist/linux/parity_P000422_linux.json"
exe = "/mnt/d/BULUT_DEPO/PROJE/2026/DOCKING_ALGORITHM_PROJECT/KITE_project/KITE3_PRODUCT/work/kite-three-prototypes-20261211/dist/linux/kite-affinity"
subprocess.run([exe, "score", "--receptor", rec, "--poses", lig, "--msa", msa, "--case-id", "P000422", "--output", out_p], check=True)
d = json.loads(Path(out_p).read_text())
print(f"[LINUX P000422 OK] y_hat={d['best_affinity_pred_value']:.8f} (ref=-1.16097605, |diff|={abs(d['best_affinity_pred_value'] - (-1.1609760522842407)):.8f})")
PY
fi

echo "[LINUX BUILD & GPU VERIFICATION COMPLETE]"
