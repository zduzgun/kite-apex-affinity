# KITE Apex Affinity

**Fixed-Pose and Multi-Engine Structure-Based Binding-Affinity Scoring with Explicit Cofactor Context**

[![Release: apex-affinity-2026.12.13](https://img.shields.io/badge/Release-apex--affinity--2026.12.13-175395.svg)](https://github.com/zduzgun/kite-apex-affinity/releases/tag/apex-affinity-2026.12.13)
[![Platform: Windows & Linux x86-64](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20x86--64%20CUDA-76b900.svg)](#download)
[![Architecture: Pure Rust + CUDA PTX 8.7](https://img.shields.io/badge/Engine-Pure%20Rust%20%2B%20CUDA%20PTX%208.7-af4c23.svg)](#architecture-cofactors-and-quantized-inference)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-0b63ce.svg)](LICENSE)

**KITE Apex Affinity** couples multi-engine molecular docking in a known binding pocket with decoupled **Boltz-2 Pairformer** binding-affinity inference in self-contained native executables for Windows and Linux (`x86-64`). It requires **no Python environment, no PyTorch, no RDKit, no ONNX Runtime installation, and no external `BOLTZ_CACHE` directory**.

Users can:
1. **Dock and score in one run (`dock --affinity`):** Pool candidate poses across four physical search engines in **Apex** (`KITE3`, `QuickVina 2`, `GNINA`, and `KITE-GA`) or five engines in **Apex+** (adding in-process GPU `KITE2` `RePaint AtomDiffusion`), rank poses with three embedded `GNINA` 3D-CNN models, and evaluate selected poses on the GPU with quantized (`Q8_G32`) `Boltz-2` dual affinity heads using a physically anchored `2.0 Å` basin consensus rule.
2. **Rescore saved poses from any docking tool (`rescore`):** Keep coordinates from an external pose library (`SDF`, `PDBQT`, `MOL2`, or `PDB`) fixed in the receptor crystal frame and compute `Boltz-2` potency ranking and binder-confidence scores directly.
3. **Run standalone fixed-pose reference scoring (`rust-engine/`):** Build the pure-Rust and embedded CUDA PTX `8.7` fixed-pose engine (`boltz2-affinity-rs`) on this branch for raw `PDB + SDF + A3M` evaluation (`score` and `score-batch`) with explicit **66-component wwPDB cofactor (`canonical_ccd`)** tokenization and modified-residue normalization (`MSE`, `YCM`, `NEP`).

![KITE Apex Affinity Workflow and CDK2 Congeneric Potency Ranking vs GNINA 1.3.3](docs/assets/kite_apex_affinity_overview.png)

> **Verify the figure data yourself (`CDK2` · `PDB 1H1Q`, `n = 16` Wang *JACS* 2015 / OpenFE congeneric inhibitors):**  
> [**Download Self-Contained Verification Package (`cdk2_1h1q_16ligands_verification.zip`, `3.52 MB`)**](examples/cdk2_1h1q_16ligands_verification.zip) · [**Inspect 16-Ligand Table (`cdk2_1h1q_16ligands_summary.csv`)**](examples/cdk2_1h1q_16ligands_summary.csv)  
> Includes `inputs/receptor_1H1Q.pdb`, `pocket_1H1Q.txt`, `chain_A.a3m.gz` (`20,334` sequences), all `16` blind `RDKit ETKDGv3` query SDFs (`seed 20261201`), raw MareNostrum 5 H100 `affinity_summary.json` / `hybrid_candidates.sdf` (`kite-apex-aff`) and raw `GNINA 1.3.3` `poses.sdf` (`<CNNaffinity>`) outputs, zero-dependency `verify_correlations.py`, and one-command Windows (`.ps1`) / Linux (`.sh`) reproduction scripts (`SHA-256: fd5fa16fcd2f7fe34775c4b2b3943bb1b6709e0754fc9013eefbb7646e69f8d2`).

---

## Table of Contents

1. [Download & SHA-256 Checksums](#download)
2. [System Requirements & Installation Check](#check-the-installation)
3. [Choose the Score (CLI Usage & Workflows)](#choose-the-score)
4. [Output Files & Unified Sign Convention](#output-files-and-unified-sign-convention)
5. [Standalone Fixed-Pose Reference Engine (`rust-engine/`)](#standalone-fixed-pose-reference-engine)
6. [Architecture, Explicit Cofactors (`canonical_ccd`), and Quantized Inference](#architecture-cofactors-and-quantized-inference)
7. [Validation & Benchmark Evidence](#validation-and-benchmark-evidence)
8. [Repository Layout, Branches & Scope Notes](#repository-layout-and-reproducibility)
9. [Licensing, Author & Citation](#licensing-author-and-citation)
10. [Acknowledgments](#acknowledgments)

---

## Download

[**13 December 2026 Release (`apex-affinity-2026.12.13`)**](https://github.com/zduzgun/kite-apex-affinity/releases/tag/apex-affinity-2026.12.13) · [**SHA-256 Checksums (`SHA256SUMS.txt`)**](https://github.com/zduzgun/kite-apex-affinity/releases/download/apex-affinity-2026.12.13/SHA256SUMS.txt)

| Platform | Product | Executable & Direct Download | Size | SHA-256 Digest |
|---|---|---|---:|---|
| **Windows `x86-64`** | **Apex** (4 physical engines + 3 CNNs + Boltz-2) | [`kite-apex-aff-windows-x86_64.exe`](https://github.com/zduzgun/kite-apex-affinity/releases/download/apex-affinity-2026.12.13/kite-apex-aff-windows-x86_64.exe) | `270.25 MB` (`270,250,737 B`) | `cabbb40cc4a0ccadf7e662dd35a3c385916a3320a0c8a73750c288dba9980a0e` |
| **Linux `x86-64`** | **Apex** (4 physical engines + 3 CNNs + Boltz-2) | [`kite-apex-aff-linux-x86_64`](https://github.com/zduzgun/kite-apex-affinity/releases/download/apex-affinity-2026.12.13/kite-apex-aff-linux-x86_64) | `273.97 MB` (`273,970,929 B`) | `c227ee14e9e05d2647f2c638664855614e13f0910688385325a9b0772a472774` |
| **Windows `x86-64`** | **Apex+** (adds in-process GPU `KITE2` diffusion) | [`kite-apex-plus-aff-windows-x86_64.exe`](https://github.com/zduzgun/kite-apex-affinity/releases/download/apex-affinity-2026.12.13/kite-apex-plus-aff-windows-x86_64.exe) | `551.42 MB` (`551,417,221 B`) | `b329df1e9e68e1c25c98c11bdd2aa78b554f7df49ff225877d23657691a7761d` |
| **Linux `x86-64`** | **Apex+** (adds in-process GPU `KITE2` diffusion) | [`kite-apex-plus-aff-linux-x86_64`](https://github.com/zduzgun/kite-apex-affinity/releases/download/apex-affinity-2026.12.13/kite-apex-plus-aff-linux-x86_64) | `555.22 MB` (`555,220,805 B`) | `a9bb6c31b08a465e01c98de1c38db11e1a6ae02ab6f890d10c006788227491b8` |

Choose the row matching your operating system. Windows executables end in `.exe`; Linux `ELF64` binaries have no file extension. Use **Apex** for standard structure-based docking and potency rescoring; select **Apex+** only when you require the additional 30-step GPU `KITE2` `RePaint AtomDiffusion` pose generator.

The [repository](https://github.com/zduzgun/kite-apex-affinity) and [four release binaries](https://github.com/zduzgun/kite-apex-affinity/releases/tag/apex-affinity-2026.12.13) are public. Every executable embeds its own `MMFF94` parameter tables, three `GNINA` ONNX CNN models, 66-component `canonical_ccd` dictionary, and `Q8_G32` `Boltz-2` weights (`Apex+` shares one unified `Q8_G32` trunk across `KITE2` diffusion and `Boltz-2` affinity scoring). All four binaries report CLI version `1.0.0-alpha.4`; record both the release tag (`apex-affinity-2026.12.13`) and the SHA-256 file hash when reporting experiments.

First-party software in this repository is licensed under the [Apache License, Version 2.0](LICENSE) (`Apache-2.0`), permitting academic and commercial use without a separate commercial agreement. Upstream `Boltz-2` weights (`MIT`), `wwPDB CCD` templates (`CC0 1.0`), and third-party components retain their respective licenses; see [`NOTICE`](NOTICE), [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), and [`TRADEMARK_POLICY.md`](TRADEMARK_POLICY.md).

---

## Check the installation

GPU `Boltz-2` affinity inference (and `KITE2` diffusion in `Apex+`) requires:
- **OS & CPU:** 64-bit Windows (`x86-64`) or Linux (`x86-64`, native or WSL2).
- **GPU:** NVIDIA GPU with compute capability `sm_80` or newer (Ampere, Ada Lovelace, or Hopper, e.g., RTX 30/40 series, A100, L40S, H100; `>= 4 GiB` free VRAM recommended; peak memory stays `<= 3.06 GiB` up to MSA depth $S = 8{,}192$).
- **Driver & Runtime:** NVIDIA driver supporting CUDA 12.8 PTX `8.7` JIT compilation and host **cuBLAS 12** (`cublas64_12.dll` on Windows `PATH` or `libcublas.so.12` on Linux `LD_LIBRARY_PATH`; `KITE_CUDA_RUNTIME_DIR` is also searched automatically). Set `CUDA_VISIBLE_DEVICES` to select a specific GPU on multi-GPU nodes.

Verify checksum integrity, embedded models, license notices, and CUDA/cuBLAS detection before running calculations:

**Windows · PowerShell**

```powershell
Get-FileHash -Algorithm SHA256 .\kite-apex-aff-windows-x86_64.exe
.\kite-apex-aff-windows-x86_64.exe license
.\kite-apex-aff-windows-x86_64.exe doctor --json
.\kite-apex-aff-windows-x86_64.exe profiles
```

**Linux · Bash**

```sh
sha256sum -c SHA256SUMS.txt --ignore-missing
chmod +x kite-apex-aff-linux-x86_64
./kite-apex-aff-linux-x86_64 license
./kite-apex-aff-linux-x86_64 doctor --json
./kite-apex-aff-linux-x86_64 profiles
```

### Docking Search Profiles (`profiles`)

| Profile | Description | Active Pose Generators |
|---|---|---|
| `hop` | Fast single-engine scan | `kite_ga` |
| `cruise` | Balanced default profile | `qvina2 + kite_ga` |
| `soar` | Deep three-engine physical search | `qvina2 + gnina + kite_ga` |
| `apex` | Full four-engine physical consensus | `kite3 + qvina2 + gnina + kite_ga` |
| `apex+` | Four physical engines + GPU diffusion *(Apex+ binary only)* | `kite3 + qvina2 + gnina + kite_ga + kite2` |

### Input File Formats
- **Receptor (`receptor.pdb`):** Crystallographic or prepared protein structure in PDB format. Supported active-site ions, organic cofactors (`66` wwPDB CCD codes), and common modified residues (`MSE`, `YCM`, `NEP`) are tokenized automatically unless `--ignore-hetatm` is passed.
- **Query Ligand (`query.sdf`):** Ligand structure in V2000 or V3000 SDF format (2D or 3D coordinates for fresh docking; 3D receptor-frame coordinates for fixed-pose rescoring).
- **Binding-Pocket Box (`config.txt` or `.json`):** Six box parameters in ångströms (`center_x`, `center_y`, `center_z`, `size_x`, `size_y`, `size_z`), written as one `key = value` entry per line.
- **Output Directory:** Supply a new output directory path for each `dock` run.

Example `config.txt`:

```ini
center_x = 12.450
center_y = -4.180
center_z = 21.900
size_x = 20.0
size_y = 20.0
size_z = 20.0
```

---

## Choose the score

### 1. Multi-Engine Docking + 3D-CNN Ranking Only

Set `--mode` explicitly (default is `cruise`). In `apex` mode, the executable pools candidates from `KITE3`, `QuickVina 2`, `GNINA`, and `KITE-GA` and ranks the merged conformer pool with the three embedded `GNINA` 3D-CNN networks on the CPU.

**Windows · PowerShell**

```powershell
.\kite-apex-aff-windows-x86_64.exe dock --mode apex receptor.pdb query.sdf config.txt cnn_run
```

**Linux · Bash**

```sh
./kite-apex-aff-linux-x86_64 dock --mode apex receptor.pdb query.sdf config.txt cnn_run
```

Inspect `cnn_run/results.csv` (`cnn_score` for pose ordering and `cnn_affinity_pk` for the CNN affinity estimate) and `cnn_run/poses.sdf` (row 1 is the top-ranked consensus pose).

### 2. Integrated Docking + In-Process Boltz-2 Pairformer Scoring (`--affinity`)

Pass `--affinity` (or use the `dock-affinity` shortcut) to evaluate selected candidate poses in-process on the GPU with `Boltz-2`. By default (`--affinity-mode hybrid --affinity-top-k 3`), the binary constructs a diverse 3-pose candidate set (`hybrid_candidates.sdf`) and computes a physically anchored basin-consensus score (`hybrid_s_rank`); pass `--affinity-mode standard` to score strictly the top-`K` CNN-ranked rows instead.

**Windows · PowerShell**

```powershell
# 4-engine Apex + 3-pose hybrid Boltz-2 affinity scoring (with chain A3M alignment)
.\kite-apex-aff-windows-x86_64.exe dock --mode apex --affinity --affinity-top-k 3 `
  --msa A:chain_A.a3m receptor.pdb query.sdf config.txt affinity_run

# 5-engine Apex+ (adds GPU KITE2 RePaint AtomDiffusion) + hybrid Boltz-2 scoring
.\kite-apex-plus-aff-windows-x86_64.exe dock --mode apex+ --affinity --affinity-top-k 3 `
  --msa A:chain_A.a3m receptor.pdb query.sdf config.txt plus_run
```

**Linux · Bash**

```sh
# 4-engine Apex + 3-pose hybrid Boltz-2 affinity scoring
./kite-apex-aff-linux-x86_64 dock --mode apex --affinity --affinity-top-k 3 \
  --msa A:chain_A.a3m receptor.pdb query.sdf config.txt affinity_run

# 5-engine Apex+ (adds GPU KITE2 RePaint AtomDiffusion) + hybrid Boltz-2 scoring
chmod +x kite-apex-plus-aff-linux-x86_64
./kite-apex-plus-aff-linux-x86_64 dock --mode apex+ --affinity --affinity-top-k 3 \
  --msa A:chain_A.a3m receptor.pdb query.sdf config.txt plus_run
```

- **Sequence Alignments (`--msa` / `--auto-msa`):** If `--msa` is omitted, the scorer builds a single-sequence query alignment directly from the receptor PDB chains. For benchmark parity and maximum potency-ranking accuracy, supply precomputed chain-matched A3M alignments (`--msa A:chain_A.a3m`, repeatable for multi-chain complexes) or pass `--auto-msa` where network access to ColabFold MMseqs2 is permitted.
- **Full `BF16-Plane` Weight Override (`--weights`):** Both binaries run embedded `Q8_G32` weights out of the box and also accept `--weights <override.kaff2>` at runtime for lossless `BF16-Plane` verification without recompilation.
- **Apex+ Resilience:** In `apex+` mode, individual `KITE2` diffusion poses that fail strict valence/hydrogenation geometry checks are filtered prior to pooling, and if `0/10` diffusion samples pass (`search_budget.kite2` in `run.json`), execution automatically falls back to the 4-engine physical pool without aborting the batch.

### 3. Universal Fixed-Pose Rescoring (`rescore`)

Use `rescore` to evaluate pre-docked or crystallographic poses from `KITE Apex`, `AutoDock Vina`, `GNINA`, `QuickVina 2`, `Matcha`, `Glide`, or any external docking workflow while holding atomic coordinates strictly fixed. Multi-pose `SDF` (`V2000`/`V3000`), torsion-scrambled `PDBQT` (resolved via heavy-atom graph isomorphism or `--ligand-ref`), `MOL2`, and `PDB` pose files are supported.

**Windows · PowerShell**

```powershell
.\kite-apex-aff-windows-x86_64.exe rescore `
  --receptor receptor.pdb `
  --poses cnn_run/poses.sdf `
  --ligand-ref query.sdf `
  --msa A:chain_A.a3m `
  --top-k 1 `
  --output first_pose.json `
  --output-csv first_pose.csv
```

**Linux · Bash**

```sh
./kite-apex-aff-linux-x86_64 rescore \
  --receptor receptor.pdb \
  --poses cnn_run/poses.sdf \
  --ligand-ref query.sdf \
  --msa A:chain_A.a3m \
  --top-k 1 \
  --output first_pose.json \
  --output-csv first_pose.csv
```

---

## Output Files and Unified Sign Convention

### Dual-Head `Boltz-2` Sign Convention

The two `Boltz-2` affinity regression heads ($\hat{y}_1, \hat{y}_2$) are trained on a $\log_{10}(\mathrm{IC}_{50}/\mu\mathrm{M})$ scale where more negative values correspond to stronger binding, while the two binary heads ($p_1, p_2 \in (0, 1)$) predict binder probability. To align directly with experimental $\mathrm{p}K_i$ and $\mathrm{p}K_d = 9 - \log_{10}(K/\mathrm{nM})$ so that **larger scores always rank stronger binders first**, KITE Apex Affinity reports:

$$\hat{y}_{\mathrm{aff}} = \frac{\hat{y}_1 + \hat{y}_2}{2}, \qquad s_{\mathrm{rank}} = -\hat{y}_{\mathrm{aff}}, \qquad p_{\mathrm{bind}} = \frac{p_1 + p_2}{2}$$

- A `+1.0` increase in $s_{\mathrm{rank}}$ corresponds to a 10-fold lower predicted $K_i$, $K_d$, or $\mathrm{IC}_{50}$ (for example, $\hat{y}_{\mathrm{aff}} = -1.160 \iff s_{\mathrm{rank}} = +1.160$, corresponding to $10^{-1.160}\,\mu\mathrm{M} \approx 69\,\mathrm{nM}$).
- Note that $s_{\mathrm{rank}}$ (centered around $1\,\mu\mathrm{M} \leftrightarrow 0.0$) has a different numerical offset from `cnn_affinity_pk` (reported on a $\mathrm{p}K$ scale around `6.0 + s_rank`); never mix raw `cnn_affinity_pk` and `s_rank` values within the same unnormalized list.

### Key Output Artifacts

| File / Field | Command | Description |
|---|---|---|
| `results.csv` (`cnn_score`, `cnn_affinity_pk`) | `dock` | Full 3D-CNN pose ranking and CNN affinity estimate across all pooled conformers |
| `poses.sdf` | `dock` | Ranked 3D conformers in the input receptor coordinate frame (record 1 = `Apex Top1`) |
| `hybrid_candidates.sdf` | `dock --affinity` | Up to 3 diverse poses selected for GPU Pairformer evaluation (physical anchor, `CNN #1`, and diverse engine/`KITE2` champion at `>= 0.15 Å` RMSD) |
| `affinity_results.csv` | `dock --affinity` | Per-pose `Boltz-2` regression heads, `s_rank`, `p_bind`, and RMSD to anchor |
| `affinity_summary.json` (`hybrid_s_rank`) | `dock --affinity` | Primary ligand potency-ranking score (`hybrid_s_rank`) and selected pose provenance |
| `first_pose.json` (`best_ranking_score`) | `rescore` | Best `s_rank` (`best_ranking_score`), per-pose head predictions, timings, and peak VRAM |
| `run.json` (`search_budget`) | `dock` | Per-engine candidate counts, seeds, runtime breakdown, and `kite2` diffusion acceptance telemetry |

---

## Standalone Fixed-Pose Reference Engine

The `main` branch also contains the source tree for the standalone fixed-pose scorer (`rust-engine/` and `cuda/`, `boltz2-affinity-rs`), tracked by cryptographic SHA-256 provenance in [`provenance.json`](provenance.json). Its Cargo dependencies are intentionally minimal (`flate2`, `libloading`, `serde`, and `serde_json`).

```sh
# Build and run unit tests (MSE/YCM/NEP normalization, Zn2+/Mg2+ CCD tokenization, seed invariance)
cargo test --locked --manifest-path rust-engine/Cargo.toml
cargo build --release --locked --manifest-path rust-engine/Cargo.toml

# Single fixed-pose evaluation with external KAFF/KAFF2 weight bundle
./rust-engine/target/release/boltz2-affinity-rs score \
  --receptor receptor.pdb \
  --ligand apex-top1.sdf \
  --msa A:alignment.a3m \
  --weights /path/to/boltz2_aff_bf16_plane.kaff2 \
  --seed 20261201 \
  --case-id P000422 \
  --output score.json

# Warm-VRAM batch evaluation across a JSON array manifest of fixed poses
./rust-engine/target/release/boltz2-affinity-rs score-batch jobs.json \
  --weights /path/to/boltz2_aff_q8_g32.kaff \
  --seed 20261201 \
  --output-jsonl batch_scores.jsonl
```

Example `jobs.json` manifest for `score-batch`:

```json
[
  {
    "case": "P000422",
    "receptor": "receptor.pdb",
    "ligand": "apex-top1.sdf",
    "msa": ["A:alignment.a3m"]
  }
]
```

Compatible standalone weight bundles recorded in [`provenance.json`](provenance.json):
- `boltz2_aff_bf16_plane.kaff2` (`290,842,678 B`, lossless `BF16` high/low byte-plane bundle, SHA-256 `b5309b5c43ecee499da253351185defca612bb86f7c5de4fc0f4dac71368e360`)
- `boltz2_aff_q8_g32.kaff` (`236,753,042 B`, 32-element block-quantized `INT8` trunk bundle, SHA-256 `71719722435e6de715ba46436d4b5ca37bcfcecf7ca7c0960ca4e30da9392538`)

---

## Architecture, Cofactors, and Quantized Inference

1. **Depth-Tiled Single-GEMM Pairformer Inference (`<= 3.06 GiB` VRAM):** Standard static-graph exports materialize unchunked $\mathcal{O}(S N_{\mathrm{tok}}^2)$ rank-4 MSA intermediates (`7.71 GiB` VRAM at $N_{\mathrm{tok}} = 226, S = 2{,}451$). KITE Apex Affinity streams `OuterProductMean` and `PairWeightedAveraging` in alignment-depth tiles of `MSA_S_CHUNK = 2,048` rows and contracts projections directly into the `[N_tok, N_tok, c_z]` pair accumulator via `cuBLAS 12` GEMMs (`41` custom PTX `8.7` kernels). Peak VRAM stays at `2.71 GiB` on `P010206` ($S = 2{,}451$) and `<= 3.06 GiB` at $S = 8{,}192$, while cold CLI startup drops from `22.40 s` (`PyTorch`) to `1.62 s` (`BF16-Plane`) and `0.71 s` (`Q8_G32`).
2. **Confidence-Gated 3-Pose Hybrid Basin Consensus:** In `dock --affinity` (`--affinity-mode hybrid`), when the physical `QuickVina 2` anchor pose satisfies `CNNscore >= 0.50` (and symmetrically `CNNscore >= 0.50` for `KITE2` diffusion candidates in `Apex+`), the scorer averages the anchor score with the strongest `Boltz-2` score within its `2.0 Å` heavy-atom RMSD local basin, applying a `0.50 log10` dead-zone margin before admitting a distant alternative mode. When the physical anchor falls below `0.50` CNN confidence, selection switches automatically to the top-3 CNN candidates.
3. **Embedded 66-Component `canonical_ccd` & Modified-Residue Normalization:** Raw PDB parsing automatically tokenizes `66` biological non-water receptor cofactors and ions derived from CC0 1.0 wwPDB Chemical Component Dictionary templates (`14` monoatomic ions: `ZN`, `MG`, `MN`, `CA`, `FE`, `FE2`, `CO`, `CU`, `NI`, `NA`, `K`, `CD`, `HG`, `LI`; nucleotides: `ATP`, `ADP`, `AMP`, `GDP`, `GTP`; coenzymes: `NAD`, `NAP`, `NDP`, `FAD`, `FMN`, `HEM`, `HEC`, `PLP`, `SAM`, `SAH`, `COA`, `TPP`, `BTN`; caps/ions: `ACE`, `NME`, `SO4`, `PO4`) with `affinity_token_mask = 0` so cofactors provide explicit 3D pocket context while only the query SDF ligand (`affinity_token_mask = 1`) is scored. Modified receptor residues `MSE -> MET` (`SE -> SD`), `YCM -> CYS`, and `NEP -> HIS` are normalized in place (`0 / 711` unsupported receptor residues across `SP_Bench-711`). Pass `--ignore-hetatm` to reproduce `ATOM`-only cofactor-stripped scoring.
4. **Seeded Reference-Conformer Augmentation:** Per-residue and ligand reference positions use platform-deterministic `SplitMix64` rigid-body `center_random_augmentation` (`--seed 20261201`). Passing `--no-augment` disables rotations/translations for exact seed-invariance ablation tests (`Delta = 0.0`), though standard seeded augmentation should always be kept for potency prediction because `Boltz-2` `AtomEncoder` was trained with random local frame orientations.

---

## Validation and Benchmark Evidence

Across all evaluations, unique compounds (`InChIKey`), scheduled ligand–series pairs, correlation-eligible pairs ($n \ge 5$ matched ligands, $\ge 3$ distinct experimental $\mathrm{p}K$ values, non-zero score variance), and completed engine runs are tracked separately. Confidence intervals for within-series Spearman ($\rho$) and Pearson ($r$) differences use `2,500`- or `10,000`-replicate target- and publication-clustered block bootstrap resampling.

### 1. Catalog-Scale Fixed-Pose Rescoring (`12,035` Pairs) & Integrated 4-Engine Execution (`1,718` Pairs)

Fixed-pose experiments hold the archived `KITE Apex Top1` 3D coordinates constant across `711` ChEMBL 37 congeneric series (`8,927` unique `InChIKey` ligands, `12,035` pairs: `10,063` $K_i$ and `1,972` $K_d$; `650` eligible series / `11,869` eligible pairs) evaluated on MareNostrum 5 NVIDIA H100 GPUs with the pinned `Boltzina / PyTorch` reference backend (`commit 509c6b9`). Integrated 4-engine `Apex` runs (`1,718` pairs, `1,615` unique ligands across `52` series; `5,154` `Q8_G32` `Boltz-2` pose evaluations; median `25.56 s/pair`, IQR `22.50–29.29 s` on H100) compare the 3-pose hybrid output directly against the first-pose CNN affinity from the same run.

| Analysis Cohort | Endpoint | Eligible Series (Blocks) | Eligible Pairs | CNN Median $\rho$ ($r$) | Boltz-2 / Hybrid Median $\rho$ ($r$) | Paired Median $\Delta\rho$ (95% Block CI) | Series Wins / Ties / Losses |
|---|---|---:|---:|---|---|---|---:|
| **`SP_Bench-711` Full Fixed-Pose** | **$K_i$** | `512` (`118`) | `9,948` | `0.163` (`0.177`) | **`0.494`** (`0.518`) | **`+0.232`** (`[+0.191, +0.338]`) | **`381 / 2 / 129`** |
| **`SP_Bench-711` Full Fixed-Pose** | **$K_d$** | `138` (`74`) | `1,921` | `0.218` (`0.237`) | **`0.500`** (`0.535`) | **`+0.146`** (`[+0.098, +0.227]`) | **`95 / 1 / 42`** |
| `SP_Bench-711` Excluding 52-Series Panel | $K_i$ | `486` (`115`) | `9,090` | `0.163` (`0.177`) | `0.488` (`0.516`) | `+0.227` (`[+0.191, +0.329]`) | `356 / 2 / 128` |
| `SP_Bench-711` Excluding 52-Series Panel | $K_d$ | `112` (`64`) | `1,061` | `0.201` (`0.217`) | `0.500` (`0.509`) | `+0.142` (`[+0.098, +0.227]`) | `76 / 1 / 35` |
| `SP_Bench-711` Series with $n \ge 10$ Ligands | $K_i$ | `378` (`93`) | `9,037` | `0.196` (`0.213`) | `0.485` (`0.520`) | `+0.217` (`[+0.172, +0.308]`) | `287 / 0 / 91` |
| `SP_Bench-711` Series with $n \ge 10$ Ligands | $K_d$ | `66` (`39`) | `1,449` | `0.268` (`0.307`) | `0.526` (`0.539`) | `+0.179` (`[+0.084, +0.297]`) | `48 / 0 / 18` |
| `SP_Bench-711` Post-2023 Expansion Subset | $K_i$ | `186` (`31`) | `4,339` | `0.066` (`0.074`) | `0.191` (`0.223`) | `+0.167` (`[+0.072, +0.311]`) | `119 / 1 / 66` |
| `SP_Bench-711` Post-2023 Expansion Subset | $K_d$ | `45` (`31`) | `734` | `0.119` (`0.197`) | `0.360` (`0.473`) | `+0.134` (`[-0.061, +0.342]`) | `26 / 0 / 19` |
| `SPBENCH-52` Fixed-Pose Subset | $K_i$ | `26` (`26`) | `858` | `0.082` (`0.155`) | `0.521` (`0.591`) | `+0.396` (`[+0.173, +0.477]`) | `25 / 0 / 1` *(21/0/5 vs raw)* |
| `SPBENCH-52` Fixed-Pose Subset | $K_d$ | `26` (`18`) | `860` | `0.324` (`0.383`) | `0.529` (`0.564`) | `+0.212` (`[+0.019, +0.342]`) | `19 / 0 / 7` |
| **`SPBENCH-52` Integrated 4-Engine `Apex`** | **$K_i$** | `26` (`26`) | `858` | `0.082` (`0.155`) | **`0.532`** (`0.560`) | **`+0.399`** (`[+0.159, +0.488]`) | **`22 / 0 / 4`** |
| **`SPBENCH-52` Integrated 4-Engine `Apex`** | **$K_d$** | `26` (`18`) | `860` | `0.324` (`0.383`) | **`0.451`** (`0.550`) | **`+0.268`** (`[+0.089, +0.364]`) | **`21 / 0 / 5`** |

- **Parity with 200-step `Boltz-2 + MSA` co-folding (`SPBENCH-52`, `1,718` pairs):** Direct paired `Fixed-Pose - Co-Folding` comparison yields median $\Delta\rho = -0.012$ (`95% CI [-0.029, +0.008]`) across the `26` $K_i$ series and `-0.021` (`95% CI [-0.046, +0.002]`) across the `26` $K_d$ series, achieving statistically indistinguishable within-series ranking at `~25×` lower H100 scoring latency (`2.32–2.69 s` fixed-pose vs. `64.9–68.8 s` co-folding) while exceeding fixed-pose `AutoDock Vina` (`0.063 Ki / 0.189 Kd`), `Vinardo` (`0.074 / 0.169`), `PIGNet2` (`0.091 / 0.045`), `GenScore` (`0.136 / 0.147`), `DeepRLI` (`0.146 / 0.189`), and `GEMS18e` (`0.195 / 0.254`) across `SP_Bench-711`.

### 2. Multi-Cohort MareNostrum 5 H100 Evaluation of `kite-apex-aff` & `kite-apex-plus-aff` (`17,544` Complexes)

In the separate `17,544`-complex MareNostrum 5 NVIDIA H100 campaign (`12,370` unique compounds across `69` `FEP+` X-ray series and `16,264` post-July-2023 crystallographic measurements), both integrated executables completed `17,267 / 17,544` (`98.42%`) complexes:

| Method | Completed / Scheduled | Median H100 Time (IQR) | `OpenFE` (`61` ser., `n=999`) $W_r$ / $W_\rho$ | *JCIM* 2026 `bRo5` Macrocycles (`n=178`) $W_r$ / $W_\rho$ | Post-2023 `Set B` $K_i$ (`n=1,447`) / $K_d$ (`n=469`) $W_\rho$ |
|---|---:|---|---|---|---|
| **`kite-apex-aff` (4-engine consensus)** | `17,267 / 17,544` (`98.42%`) | `27.41 s` (`23.56–32.88 s`) | `0.576` / **`0.560`** | **`0.664`** / **`0.576`** | `0.214` / `0.302` |
| **`kite-apex-plus-aff` (5-engine + `KITE2`)** | `17,267 / 17,544` (`98.42%`) | `37.73 s` (`33.88–43.10 s`) | `0.574` / `0.551` | `0.646` / `0.539` | `0.216` / **`0.327`** |
| `Boltz-2 + MSA` (200-step co-folding) | `4,645 / 5,240` (`88.65%`) | `68.49 s` (`64.90–73.80 s`) | **`0.589`** / `0.558` | `0.268` / `0.174` | **`0.239`** / `0.282` |
| `GNINA 1.3.3` (CUDA 3-CNN docking) | `16,225 / 17,544` | `12.13 s` (`8.98–17.09 s`) | `0.350` / `0.352` | `0.106` / `0.094` *(n=108)* | `0.069` / `0.162` |
| `Matcha` (ESM-2 + Flow Matching) | `15,447 / 17,544` | `19.65 s` (`18.90–20.60 s`) | `0.363` / `0.359` | `-0.060` / `-0.066` | `0.064` / `-0.087` |

### 3. Quantization Fidelity, Multi-Seed Stability & 28-Series Cofactor Ablation (`RTX 4070`)

| Validation Study | Scope & Hardware | Verified Quantitative Outcome |
|---|---|---|
| **Same-Tensor Kernel Parity** | `SPBENCH-406` (`406` pairs, `24` series, RTX 4070 `BF16` vs. MN5 H100 `PyTorch FP32`) | $\mathrm{MAE} = 0.00516\,\log_{10}$ ($\max|\Delta| = 0.02304$); within-series median $\rho$: `0.4242` vs. `0.4217` ($K_i$) and `0.7894` vs. `0.7891` ($K_d$) |
| **3-Seed Orientation & `Q8_G32` Fidelity** | `panel40` (`40` pairs × `3` seeds × `2` precisions × `2` cofactor modes = `480` runs, RTX 4070) | 3-seed orientation SD: `0.0097 log10` (`BF16-Plane`) and `0.0087 log10` (`Q8_G32`); same-seed `\|Q8_G32 - BF16-Plane\|` median `0.0165 log10` ($r = 0.9999$); Windows == WSL2 Linux to 16 digits on `P000422` |
| **28-Series Cofactor & Modified-AA Ablation** | `531` pairs (`486` unique ligands, `1,330` RTX 4070 passes; `22/22` non-$\mathrm{Zn}^{2+}$ co-binding series + `6` $\mathrm{Zn}^{2+}$ series) | `0` errors; `Q8_G32` vs. `BF16-Plane` $\mathrm{MAE} = 0.0141\,\log_{10}$ ($r = 0.99994$ across `134` dual-precision pairs); restoring `9` holo organic cofactor series (`ADP·Mg2+`, `ATP`, `PLP`, `NADP+`, $N = 165$) yields paired median $\Delta\rho = +0.067$ and $\Delta r = +0.088$; catalytic $\mathrm{Zn}^{2+}$ gives $\Delta s_{\mathrm{rank}} > 0$ in `29/29` `SPBENCH-406` metalloprotein complexes (`+0.203` to `+0.275 log10`) and raises $p_{\mathrm{bind}}$ in `195/213` (`91.5%`) metal complexes |
| **Cross-Platform Release Smoke Audit** | `apex-affinity-2026.12.13` Windows PE64 & WSL/Linux ELF64 on `5V8O` (`+ZN 601`, RTX 4070) | Completed `Apex` CNN, `Apex` 3-pose hybrid, `rescore --top-k 1`, and `Apex+` 3-pose hybrid runs with matching cross-platform numerical outputs |

---

## Repository Layout and Reproducibility

```text
kite-apex-affinity/
├── cuda/                  # Custom CUDA C++ / PTX 8.7 kernels (sm_80+) for standalone Pairformer inference
├── rust-engine/           # Pure-Rust standalone fixed-pose Boltz-2 scorer (boltz2-affinity-rs + canonical_ccd)
├── docs/assets/           # Pure-code vector workflow and CDK2 (PDB 1H1Q) vs GNINA 1.3.3 figure (PDF/PNG)
├── examples/              # Self-contained CDK2 (PDB 1H1Q, n = 16) raw inputs, H100 outputs, and verification ZIP/CSV
├── licenses/              # Upstream third-party license texts (Boltz-MIT.txt, Apache-2.0.txt)
├── provenance.json        # SHA-256 manifest for standalone source files, patches (0001/0002), and KAFF bundles
├── THIRD_PARTY_NOTICES.md # Component-level upstream MIT, Apache-2.0, LGPL-2.1, and CC0 attributions
├── TRADEMARK_POLICY.md    # Trademark and brand usage policy
├── NOTICE                 # Apache-2.0 Section 4(d) attribution notice
└── LICENSE                # Official Apache License, Version 2.0
```

- **Separation of Reference Source and Integrated Binaries:** The `rust-engine/` tree on `main` builds the standalone fixed-pose `boltz2-affinity-rs` engine. The integrated multi-engine executables distributed under [`apex-affinity-2026.12.13`](https://github.com/zduzgun/kite-apex-affinity/releases/tag/apex-affinity-2026.12.13) combine KITE multi-engine search and consensus modules with the `Q8_G32` `Boltz-2` engine and cannot be rebuilt from `rust-engine/` alone (auto-generated GitHub source archives on the release page snapshot `main` only).
- **Historical Provenance Boundaries:** The `12,035`-pair fixed-pose catalog benchmark used the pinned `Boltzina / PyTorch` reference backend (`commit 509c6b9`), the `1,718`-pair integrated `SPBENCH-52` evaluation used archived 4-engine Linux build `6a531403aa14...`, and the December 13, 2026 Windows/Linux release binaries (`cabbb40c...`, `c227ee14...`, `b329df1e...`, `a9bb6c31...`) are hardened closed-core builds verified across Windows and WSL2 Linux on `5V8O` and `P000422`. Even after rescoring, potency ranking varies by target and assay class (including negative within-series correlations in challenging assays and a `[-0.061, +0.342]` 95% interval on the 45-series post-2023 $K_d$ subset); predictions should always be inspected alongside top-ranked poses and validated experimentally.
- **Related High-Throughput Companion Tool:** For sub-3-second (`2.87 s` median H100) single-engine zero-CNN docking and `Q8_G32` `Boltz-2` potency screening, see the companion repository [**`zduzgun/kite-affinity-fast`**](https://github.com/zduzgun/kite-affinity-fast).

---

## Licensing, Author and Citation

### License, Commercial Use & Trademark

First-party software in this repository is licensed under the **[Apache License, Version 2.0](LICENSE)** (`SPDX-License-Identifier: Apache-2.0`), permitting both academic and commercial use, modification, and redistribution subject to its terms (no separate commercial software license is required). Third-party models, weights, datasets, and adapted open-source components retain their respective upstream licenses (`Boltz-2` [`MIT`](licenses/Boltz-MIT.txt), `wwPDB CCD` `CC0 1.0`, etc.); see [`NOTICE`](NOTICE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Names, logos, and branding (`KITE`, `KITE Studio`, `KITE Apex`, `KITE Affinity`, `AssayHub`) are governed separately by [`TRADEMARK_POLICY.md`](TRADEMARK_POLICY.md).

### Author & Correspondence

**Zekeriya Düzgün** ([ORCID: 0000-0001-6420-6292](https://orcid.org/0000-0001-6420-6292))  
Department of Medical Biology, Faculty of Medicine, Giresun University, Giresun, Türkiye  
Correspondence: `zekeriya.duzgun@giresun.edu.tr`

### Citation

```bibtex
@misc{duzgun_kite_apex_affinity_2026,
  title     = {KITE Apex Affinity: Fixed-Pose and Multi-Engine Protein--Ligand Binding-Affinity Scoring with Explicit Cofactor Context},
  author    = {D{\"u}zg{\"u}n, Zekeriya},
  year      = {2026},
  publisher = {bioRxiv},
  url       = {https://github.com/zduzgun/kite-apex-affinity}
}
```

---

## Acknowledgments

We express our warm gratitude to the open-science research groups, software maintainers, database curators, and supercomputing centers whose foundational work made **KITE Apex Affinity** possible:

- **Biomolecular Foundation & Fixed-Pose Rescoring Models:** We warmly thank the **[Boltz-2](https://github.com/jwohlwend/boltz)** team (*Passaro, Corso, Wohlwend, Reveiz, Thaler, Somnath, Getz, Portnoi, Roy, Stark, Kwabi-Addo, Beaini, Jaakkola, and Barzilay*, MIT Jameel Clinic & Recursion; [doi:10.1101/2025.06.14.659707](https://doi.org/10.1101/2025.06.14.659707)) for their outstanding contributions to biomolecular interaction and affinity modeling and for releasing their code and model weights openly under the MIT License, and the **[Boltzina](https://github.com/ohuelab/boltzina)** authors (*Furui and Ohue*, Institute of Science Tokyo; [arXiv:2508.17555](https://arxiv.org/abs/2508.17555)) for pioneering decoupled fixed-pose affinity rescoring with Boltz-2.
- **Molecular Docking, Cheminformatics & Native Inference Toolkits:** We thank the authors and maintainers of **[AutoDock Vina](https://github.com/ccsb-scripps/AutoDock-Vina)** (*Trott, Eberhardt, Santos-Martins, Tillack, Forli, and Olson*, Scripps Research), **[QuickVina 2](https://github.com/QVina/qvina)** (*Alhossary, Handoko, Mu, and Kwoh*), **[GNINA](https://github.com/gnina/gnina)** (*McNutt, Francoeur, Aggarwal, Masuda, Meli, Ragoza, Sunseri, Li, and Koes*, University of Pittsburgh), **[PLANTS](http://www.tulebaev.org)** (*Korb, Stützle, and Exner*), **[Meeko](https://github.com/forlilab/Meeko)** (*Forli Lab*), **[RDKit](https://github.com/rdkit/rdkit)** (*Greg Landrum and the RDKit community*), **[ColabFold](https://github.com/sokrypton/ColabFold)** and **[MMseqs2](https://github.com/soedinglab/MMseqs2)** (*Steinegger, Mirdita, Ovchinnikov, Söding, and colleagues*), and **[tract](https://github.com/sonos/tract)** (*Sonos open-source ONNX inference engine*) for making their algorithms, chemical perception libraries, and pretrained models openly available.
- **Open Structural Dictionaries, Bioactivity Databases & Community Benchmarks:** We thank the **[Worldwide Protein Data Bank (wwPDB)](https://www.wwpdb.org)** and **[Chemical Component Dictionary (CCD)](https://www.wwpdb.org/data/ccd)**, **[ChEMBL](https://www.ebi.ac.uk/chembl/)** (*EMBL-EBI*), **[BindingDB](https://www.bindingdb.org)**, **[OpenFreeEnergy (OpenFE)](https://github.com/OpenFreeEnergy)**, the **[Schrödinger Public Binding Free Energy Benchmark](https://github.com/schrodinger/public_binding_free_energy_benchmark)**, **[OpenBind](https://zenodo.org/records/22142262)**, **[PoseBusters](https://github.com/maabuu/posebusters)**, and **[CASF / PDBbind](http://www.pdbbind.org.cn/)**, as well as the developers of comparative docking and scoring baselines (**Vinardo**, **Matcha**, **DiffDock / DiffDock-Pocket**, **PIGNet2**, **DeepRLI**, **GenScore**, **GRIPHIN**, and **GEMS**), for curating and sharing the open structural and experimental benchmarks that drive reproducible drug-discovery research.
- **High-Performance Computing Infrastructure:** We gratefully acknowledge the **Barcelona Supercomputing Center (BSC-CNS)** for GPU computing time on **MareNostrum 5** (`acc` NVIDIA H100 partition) and **TÜBİTAK ULAKBİM High Performance and Grid Computing Center (TRUBA)** for national high-performance computing resources.
