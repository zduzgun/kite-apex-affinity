# Release Notes — `v2.1.0` (2026-12-12)

## Highlights

1. **Symmetric Dual-Gated Hybrid Selector (`CNNscore >= 0.50` for both `qvina2 #1` and `kite2 #1`):**
   - Applies the calibrated GNINA pose-plausibility threshold (`HYBRID_ANCHOR_MIN_CNN_SCORE = 0.50`) symmetrically to both the physical anchor (`qvina2 #1`) and `kite2` generative diffusion candidates (`physical_anchor.kite2_gate_passed`).
   - Preserves `100%` bit-for-bit output identity on `4-Motor Apex` (`kite-apex-aff`, `397/397` pairs `0.000000 Å` archive Top-1 parity; full `SPBENCH-406` `20/20` eligible series `W_ρ = +0.6053` vs Original `Boltz-2 + MSA` `+0.5827`, `15W/1T/4L` = `80%` unbeaten).
   - Eliminates low-CNN diffusion decoy injection on direct metal-coordination targets (`1AZM` `Zn²⁺` CA-I: `-0.133 -> +0.035`) while retaining high-CNN diffusion rescues (`3NOX` `n=30`: `+0.060 -> +0.135/+0.139`; `5U46` `n=21`: `CNN Top-3 = +0.495`, `Gated v2 = +0.448`; `4-Ki` `85`-pair `W_ρ = +0.2590` vs Original `Boltz-2 + MSA` `+0.1874`, lifting composite `SPBENCH-406` `397`-pair `W_ρ` to **`+0.6118`**).
2. **Per-Pose GNINA Hydrogen/Atom-Typing Prefilter (`raw::validate_pose_molblock`):**
   - Validates each individual `kite2` diffusion pose against `kite3_sdf_typing` (`with_explicit_hydrogens`) before pool insertion. Single collinear-angle poses (`180° C-NH-C`, e.g. `P002813` `pose-0168`) are dropped individually (`dropped_cnn_typing_count = 1`), rescuing the remaining `9/10` valid `kite2` poses on both Windows and Linux.
3. **Graceful 4-Engine Physical Pool Fallback on `0/10` Usable `kite2` Poses:**
   - Resolves `100%` (`27/27`) of the MN5 `SPBENCH-52` `kite2_no_valid_poses` aborts (`P010198`, `P010213`, etc.) by continuing seamlessly with the 4 physical engines' `~96` valid poses (`fallback_to_physical_pool = true`) instead of aborting the whole ligand.
4. **Unit & Live Hardware Verification:**
   - `14 / 14` Rust unit tests (`7/7` `kite-affinity-core` + `7/7` `kite-apex-dock-core`) passed on Windows `x86_64` and WSL2 Linux `x86_64`.
   - `7 / 7` live diagnostic `Apex+` GPU runs + Linux `P000422` score parity (`y_hat = -1.1609760522842407`, `|Δ| = 0.00000000`) passed on RTX 4070.

## Synchronized `v2.1.0` Single-File `Q8_G32` Binary Checksums

| Platform | Path | Size (MB) | SHA-256 |
| --- | --- | ---: | --- |
| `windows_x86_64` | `dist/kite-affinity.exe` | `238.642` | `389ab399e346314c444d6d3b5c25ef055b46fae5fb3ca6ece3c43f1ca11055f9` |
| `windows_x86_64` | `dist/kite-apex-aff.exe` | `280.494` | `ede5b815f09b4b73b3c9aee1357f65469a9d0d4afd89ad39ecd91127a7c7a1f9` |
| `windows_x86_64` | `dist/kite-apex-plus-aff.exe` | `562.081` | `9cb588655b8acfba525cd8fbe9d9fa5ebdc2beefdc85215442cee2871118045f` |
| `linux_x86_64` | `dist/linux/kite-affinity` | `238.608` | `f903d609479d2986fa29105170258402da655982635d29fda5fda4485ccc5187` |
| `linux_x86_64` | `dist/linux/kite-apex-aff` | `277.114` | `614c714c11babc8cc7505ed1ca6af21430be483c53b5e878c208580392b1410e` |
| `linux_x86_64` | `dist/linux/kite-apex-plus-aff` | `558.521` | `b04d4edcdde331cd6d69947eb3f192f2b963a4718c0c6f3bb039d6a480a536de` |
