<div align="center">

# KITE Apex Affinity

**Pure-Rust + Embedded-PTX Boltz-2 Fixed-Pose Binding-Affinity Scorer (`Zero Python · Zero PyTorch · Zero RDKit`)**

[![Source: Private Source](https://img.shields.io/badge/Source-Private%20Source%20%28All%20Rights%20Reserved%29-b45309.svg)](LICENSE)
[![Academic: No-Fee Grant](https://img.shields.io/badge/Academic%20R%26D-No--Fee%20Written%20Grant-16a34a.svg)](PRODUCT-LICENSE.md#academic-research-and-teaching)
[![Commercial: Paid Grant](https://img.shields.io/badge/Commercial-Paid%20Written%20Grant-0b63ce.svg)](PRODUCT-LICENSE.md#commercial-and-enterprise-use)
[![Engine: Rust 2021 + CUDA PTX 8.7](https://img.shields.io/badge/Engine-Rust%202021%20%2B%20PTX%208.7%20sm__80%2B-16202e.svg)](rust-engine/Cargo.toml)
[![Runtime: Zero Python · RDKit](https://img.shields.io/badge/Runtime-Zero%20Python%20%C2%B7%20PyTorch%20%C2%B7%20RDKit-0f766e.svg)](#overview--architecture)
[![Upstream Model: Boltz-2 v2.2.1 MIT](https://img.shields.io/badge/Upstream%20Model-Boltz--2%20v2.2.1%20%28MIT%29-6d28d9.svg)](NOTICE.md)

[Code & Licensing](#code-licensing--product-terms) · [Architecture](#overview--architecture) · [Quick Start](#quick-start) · [CLI Workflows](#cli-reference--scoring-workflows) · [Output Schema](#output-schema--score-interpretation) · [Cofactors & Augmentation](#cofactors-modified-residues--augmentation) · [Weights & Provenance](#weight-bundles--provenance) · [Evidence](#verification--validation-evidence) · [Attribution](#attribution--acknowledgments)

</div>

---

<p align="center">
  <img src="docs/assets/p000422_cycles_pocket.png" alt="Human SHBG (PDB 6ULB, case P000422) binding pocket with Apex Top1 steroid pose and 4 polar H-bonds rendered in KITE Studio via Blender 5.3 Cycles" width="49%" />
  <img src="docs/assets/p000422_workflow_telemetry.png" alt="KITE Apex Affinity P000422 deterministic 2D pocket interaction diagram and RTX 4070 dual-head Boltz-2 telemetry" width="49%" />
</p>
<p align="center">
  <sub><strong>Human sex hormone-binding globulin (SHBG, PDB <code>6ULB</code> &middot; smoke-test case <code>P000422</code>):</strong> Blender 5.3 Cycles raytraced binding pocket via KITE Studio (left, 128 spp + OIDN; emerald Apex Top1 docked pose with <code>TRP A:66</code>, <code>ASP A:65</code>, and <code>HIS A:81</code> phenolic H-bonds) and deterministic Rust <a href="docs/assets/p000422_2d_pocket.svg">2D pocket diagram</a> + native <code>boltz2-affinity-rs</code> dual-head RTX 4070 telemetry (right: <code>ranking_score = +1.1600</code>, <code>P_bind = 0.8482</code>, <code>BF16-Plane</code> vs. <code>Q8_G32</code> <code>|&Delta;| = 0.0010</code>, <code>9.36 ms</code> pure-Rust featurizer).</sub>
</p>

---

## Code, Licensing & Product Terms

> [!IMPORTANT]
> **Private Source — All Rights Reserved ([`LICENSE`](LICENSE), Policy v1.0 · Effective 13 December 2026):** Repository access grants **no** permission to use, publish, redistribute, sublicense, or host the private source code, models, or builds, and does not offer the current repository under Apache License 2.0. End-user usage applies strictly to expressly identified executables under a written grant ([`PRODUCT-LICENSE.md`](PRODUCT-LICENSE.md)). **Standalone `KITE3` is excluded** from all product schedules. Valid prior permissions (including historical [`Apache-2.0`](licenses/Apache-2.0.txt) grants for material they cover) and third-party notices ([`NOTICE.md`](NOTICE.md)) remain in force.

### Code, Model & Product Licensing Matrix

| Component / Scope | License / Policy | Usage & Redistribution Rules | Reference |
| --- | --- | --- | --- |
| **Repository Source & Native Engine (`boltz2-affinity-rs`)** | Private Source (Policy v1.0) | Closed development source (`All Rights Reserved`); no source access, forks, public builds, or redistribution granted by repo access. | [`LICENSE`](LICENSE) |
| **Academic Education & Noncommercial Research** | `$0` Written Product Grant (v1.0) | No-fee authorization for named executables at universities and nonprofits (teaching, noncommercial R&D, approved shared clusters, scientific publication with version/settings citation). | [`PRODUCT-LICENSE.md`](PRODUCT-LICENSE.md#academic-research-and-teaching) |
| **Commercial, Enterprise & Service Use** | Paid Written Commercial Grant | Paid agreement required for company product programs, commercial deliverables, hosted APIs, screening services, or OEM embedding. **Zero downstream drug royalty**; inputs & results remain customer-owned. | [`PRODUCT-LICENSE.md`](PRODUCT-LICENSE.md#commercial-and-enterprise-use) |
| **Product Schedules & Exclusions** | Express Executable Schedules | Covers only the named product (`KITE Affinity`, `KITE-Aff-Fast`, `KITE-Apex-Aff`, `KITE-Apex+-Aff`). **Standalone `KITE3`**, standalone `KITE Apex`, `KITE2`, and `KITE Studio` are excluded. | [`PRODUCT-LICENSE.md`](PRODUCT-LICENSE.md#product-schedules-and-component-rights) |
| **Upstream Inference Model & Reference Backend** | MIT License | `Boltz-2 v2.2.1` architecture & `boltz2_aff.ckpt` weights (**MIT**); `Boltzina` fixed-pose SP_Bench reference at commit `227f2e5` (**MIT**). | [`NOTICE.md`](NOTICE.md) · [`Boltz-MIT.txt`](licenses/Boltz-MIT.txt) |
| **Embedded Receptor & CCD Tables** | MIT + CC0 1.0 | Static amino-acid (`20` + `UNK`) and receptor cofactor/ion (`66` CCDs) tables in Boltz-2 template format (**MIT**) derived from wwPDB CCD (**CC0 1.0**). | [`canonical_aa.rs`](rust-engine/src/canonical_aa.rs) · [`canonical_ccd.rs`](rust-engine/src/canonical_ccd.rs) |
| **Direct Cargo Graph & Host CUDA** | `MIT` / `Apache-2.0` / `ISC` | Pinned Cargo crates: `flate2` (`1.1`), `serde` (`1.0`), `serde_json` (`1.0`) (`MIT OR Apache-2.0`), `libloading` (`0.9`, `ISC`). **Zero GPL crates.** NVIDIA driver & CUDA 12 cuBLAS are host-provided. | [`Cargo.toml`](rust-engine/Cargo.toml) · [`Cargo.lock`](rust-engine/Cargo.lock) |

<details>
<summary>Named Product Schedules & Component Exclusions (<code>PRODUCT-LICENSE.md</code>)</summary>

| Product | Scope of a Grant Bearing This Name |
| --- | --- |
| `KITE Affinity` | Fixed-pose scoring. External docking tools require their own permissions. |
| `KITE-Aff-Fast` | Integrated search and affinity scoring. No standalone `KITE3` rights. |
| `KITE-Apex-Aff` | Integrated Apex docking and affinity scoring for the named build. |
| `KITE-Apex+-Aff` | Integrated Apex+ docking and affinity scoring for the named build. |

Each grant covers only the named product and does not imply that a binary build is cleared for general distribution. Standalone `KITE3`, standalone `KITE Apex`, `KITE2`, and `KITE Studio` fall outside these schedules. Independently licensed third-party components and valid prior [`Apache-2.0`](licenses/Apache-2.0.txt) grants retain their respective terms.

</details>

---

## Overview & Architecture

**KITE Apex Affinity** scores a supplied protein–ligand 3D pose directly on NVIDIA GPUs using both **Boltz-2 affinity regression and binder probability heads**. Receptor coordinates and docked ligand coordinates share a single reference frame—a typical production workflow exports an **Apex Top1** docked ligand geometry and evaluates it natively in Rust + CUDA with **zero Python, PyTorch, RDKit, or `BOLTZ_CACHE` runtime dependencies**.

This private development snapshot packages the **`AGY Phase 3`** native Rust engine ([`boltz2-affinity-rs`](rust-engine/Cargo.toml) `v0.1.0`) and embedded CUDA PTX (`ISA 8.7`, `sm_80`, compiled via CUDA `12.8.93`). Exact file hashes and weight manifests live in [`provenance.json`](provenance.json), while the [Boltzina/PyTorch reference edition](https://github.com/zduzgun/kite-apex/tree/509c6b902a8c8c5c42aa500f107da43d8c5aeb4a/editions/affinity) provides an independently versioned benchmark reproduction path.

```mermaid
flowchart LR
  A["Raw Inputs: PDB + SDF + optional A3M"] --> B["Rust Featurizer: NW Align, Huckel, 66 CCDs, Cropper"]
  C["KAFF Store: BF16-Plane / Q8_G32 / KITEAFF2"] --> D["CUDA Driver + cuBLAS 12: PTX 8.7 sm_80 BF16 GEMMs"]
  B --> D
  D --> E["Dual-Head JSON: head1/2, ranking_score, prob_mean, VRAM"]
```

<details>
<summary>Repository Layout & Engine Modules</summary>

| Path | Responsibility |
| --- | --- |
| [`rust-engine/src/main.rs`](rust-engine/src/main.rs) | CLI entry point (`score`, `score-batch`, `pack-self`, legacy tensor scoring) and JSON/JSONL telemetry formatting. |
| [`rust-engine/src/featurizer.rs`](rust-engine/src/featurizer.rs) | Pure-Rust preprocessor: `.a3m`/`.a3m.gz` parser, affine-gap Needleman–Wunsch chain alignment, Hückel `4n+2` ring perception, `MSE`/`YCM`/`NEP` normalization, 66 CCD templates, and `AffinityCropper`. |
| [`rust-engine/src/init_stage.rs`](rust-engine/src/init_stage.rs) | Stage 1 embedder (`InputEmbedder`, `RelativePositionEncoder`, `ContactConditioning`, `s_init`/`z_init`) and distance-binning masks. |
| [`rust-engine/src/engine.rs`](rust-engine/src/engine.rs) | Full GPU Boltz-2 Pairformer/MSA trunk + dual affinity heads with static workspace allocation (`zero per-layer VRAM churn`). |
| [`rust-engine/src/kaff.rs`](rust-engine/src/kaff.rs) | Reader and GPU weight materializer for `KAFFV001` (`Q8_G32`/`FP16`/`Q6_G32`), `KAFFV002` (`BF16-Plane`), and self-contained `KITEAFF2` trailers. |
| [`rust-engine/src/cuda_api.rs`](rust-engine/src/cuda_api.rs) | Dynamic `nvcuda`/`libcuda` driver loader, PTX JIT initializer, and CUDA 12 cuBLAS BF16 Tensor Core GEMM dispatch. |
| [`rust-engine/src/canonical_aa.rs`](rust-engine/src/canonical_aa.rs) · [`canonical_ccd.rs`](rust-engine/src/canonical_ccd.rs) | Embedded 20+`UNK` residue conformers, `RCOV`/`BOLTZ_VDW` radii, and 66 common wwPDB ion/cofactor templates. |
| [`rust-engine/src/prng.rs`](rust-engine/src/prng.rs) | Clean-room `SplitMix64` + `Xoshiro256**` deterministic PRNG for Haar `SO(3)` rotation and `center_random_augmentation`. |
| [`cuda/kernels.cu`](cuda/kernels.cu) · [`cuda/kernels.ptx`](cuda/kernels.ptx) | Custom CUDA kernels and precompiled PTX `8.7` (`sm_80`) embedded directly into the Rust binary via `include_str!`. |
| [`LICENSE`](LICENSE) · [`PRODUCT-LICENSE.md`](PRODUCT-LICENSE.md) · [`NOTICE.md`](NOTICE.md) · [`provenance.json`](provenance.json) | Private source policy, written academic/commercial product terms, third-party attributions, and SHA-256 provenance manifest. |

</details>

---

## Quick Start

### Prerequisites & Host Environment

| Requirement | Details |
| --- | --- |
| **Toolchain (`x86_64`)** | Stable Rust + Cargo lockfile (`edition = 2021`). **Windows:** MSVC Build Tools (Visual Studio Build Tools). **Linux / WSL2:** GNU toolchain and host C linker. |
| **NVIDIA GPU** | Compute Capability **`8.0` or newer (`sm_80`+)** (Ampere / Ada / Hopper). Uses visible device `0`; override via `CUDA_VISIBLE_DEVICES`. |
| **Driver & CUDA 12 Runtime** | NVIDIA driver supporting **CUDA 12.8-generation PTX 8.7 JIT** ([driver matrix](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html#cuda-toolkit-and-corresponding-driver-versions)) and CUDA 12 cuBLAS (`cublas64_12.dll` on Windows; `libcublas.so.12` on Linux). |
| **CUDA Runtime Lookup Order** | Searches `KITE_CUDA_RUNTIME_DIR` (`./`, `nvidia/cublas/lib`, `nvidia/cuda_runtime/lib`) &rarr; `%LOCALAPPDATA%\KITE\runtime\cuda` (Windows) or `~/.local/share/kite-runtime/cuda`, `/usr/lib/wsl/lib`, `/usr/local/cuda/lib64` (Linux/WSL2) &rarr; `PATH` / `LD_LIBRARY_PATH`. |
| **Weight Bundle** | `boltz2_aff_bf16_plane.kaff2` or `boltz2_aff_q8_g32.kaff` (obtain from maintainers or internal `boltz2-pure-rust-20261210/phase1/`; verify digest against [`provenance.json`](provenance.json)). |

### 1. Build & Run Unit Tests

```sh
cargo test --locked --manifest-path rust-engine/Cargo.toml
cargo build --release --locked --manifest-path rust-engine/Cargo.toml
./rust-engine/target/release/boltz2-affinity-rs --help
```

> On Windows, invoke `.\rust-engine\target\release\boltz2-affinity-rs.exe` (in Windows PowerShell 5.1, separate commands with `;` instead of `&&`). Keep weight bundles, private inputs, CUDA libraries, and build outputs outside tracked source directories.

### 2. Score a Single Pose

**Linux / WSL2 (`sh`):**

```sh
./rust-engine/target/release/boltz2-affinity-rs score \
  --receptor receptor.pdb --ligand apex-top1.sdf --msa alignment.a3m \
  --weights /path/to/boltz2_aff_bf16_plane.kaff2 \
  --seed 20261201 --case-id example --output score.json
```

**Windows (`PowerShell`):**

```powershell
.\rust-engine\target\release\boltz2-affinity-rs.exe score `
  --receptor receptor.pdb --ligand apex-top1.sdf --msa alignment.a3m `
  --weights .\weights\boltz2_aff_bf16_plane.kaff2 `
  --seed 20261201 --case-id example --output score.json
```

---

## CLI Reference & Scoring Workflows

### Workflow 1 · Direct Raw Structure Scoring (`score`)

- **Receptor & Ligand Inputs:** Supply a receptor `.pdb` (`MODEL 1`; `altloc` resolved by occupancy) and one docked ligand pose in **V2000 or V3000 `.sdf`** (uses the first record in a multi-record SDF; strips explicit H, infers organic implicit H and Hückel `4n+2` aromaticity).
- **MSA Handling (`--msa`):** Accepts `.a3m` or `.a3m.gz` alignments up to `--max-msa-seqs 8192`. Prefix a chain filter like `--msa A:./chain-a.a3m` (single-letter prefixes followed by an absolute slash path such as `C:/...` are treated as Windows drive paths). Chains lacking **>= 80% global sequence identity** against supplied MSAs are omitted; if `--msa` is omitted, a query-only MSA is synthesized directly from the PDB sequence (note: raw benchmark validation used supplied MSAs).
- **Cropping Envelope:** `AffinityCropper` restricts inputs to `max_tokens = 256`, `max_tokens_protein = 200`, `max_atoms = 2048`, and `neighborhood_size = 10` in `Boltz2Featurizer`.

### Workflow 2 · Warm-GPU Batch Screening (`score-batch`)

Keep weights uploaded once in VRAM across an entire screening library and emit one JSON line per completed case (`--output-jsonl`):

```json
[
  {
    "case": "example",
    "receptor": "receptor.pdb",
    "ligand": "apex-top1.sdf",
    "msa": ["alignment.a3m"]
  }
]
```

```sh
./rust-engine/target/release/boltz2-affinity-rs score-batch batch.json \
  --weights /path/to/boltz2_aff_bf16_plane.kaff2 \
  --warmup --output-jsonl scores.jsonl
```

Manifest paths resolve relative to the current working directory. `score-batch` stops on the first failure—verify both the process exit status and the output JSONL line count.

### Workflow 3 · Self-Contained Binary Packaging (`pack-self`) & Legacy Tensors

- **Bundle single-file executable:** `boltz2-affinity-rs pack-self <base_binary> <weights.kaff|.kaff2> <output_binary>` appends a 64-byte aligned weight payload with a `KITEAFF2` trailer and sets `0755` permissions on Unix. Packed binaries read their embedded weights automatically when `--weights` is omitted (store outputs under gitignored `dist/`).
- **Legacy pre-dumped tensor folders:** Positional `<case_dir> [<case_dir2> ...]` arguments passed to `score` evaluate pre-featurized tensor directories directly. Use `--dump-featurized <dir>` (optionally with `--repeats 0` to bypass GPU/weight loading) to inspect featurized tensors.

<details>
<summary>Complete CLI Flag Reference (<code>rust-engine/src/main.rs</code>)</summary>

| Flag | Commands | Default / Description |
| --- | --- | --- |
| `--receptor <rec.pdb>` | `score` | Protein receptor PDB path (paired with `--ligand`). |
| `--ligand <lig.sdf>` | `score` | Docked ligand V2000/V3000 SDF pose (reads first record). |
| `--msa <[CHAIN:]aln.a3m[.gz]>` | `score` | Repeatable `.a3m` / `.a3m.gz` alignment path with optional `CHAIN:` selector. |
| `--weights <bundle.kaff\|.kaff2>` | `score`, `score-batch` | Path to KAFF weights bundle (optional when binary was built with `pack-self`). |
| `--case-id <name>` | `score` | Override output `case` identifier in JSON telemetry. |
| `--max-msa-seqs <N>` | `score`, `score-batch` | Maximum deduplicated MSA depth loaded per chain (default: `8192`). |
| `--seed <u64>` | `score`, `score-batch` | Deterministic seed for conformer & augmentation PRNG (default: `20261201`). |
| `--no-augment` | `score`, `score-batch` | Experimental ablation: disables `center_random_augmentation` & uses reference conformer `0`. |
| `--ignore-hetatm` | `score`, `score-batch` | Experimental ablation: excludes receptor CCD cofactors/ions and `MSE`/`YCM`/`NEP` HETATMs (`ATOM`-only). |
| `--repeats <N>` | `score` | Number of timed forward repeats (default: `1`; `0` with `--dump-featurized` runs CPU-only). |
| `--warmup` | `score`, `score-batch` | Run an untimed warm-up forward pass before recording telemetry. |
| `--output <result.json>` | `score` | Write pretty-printed JSON output for single-case raw scoring. |
| `--output-jsonl <results.jsonl>` | `score-batch` | Write one compact JSON record per line during warm batch execution. |
| `--dump-featurized <dir>` | `score` | Export raw `.bin` input tensors + `summary.json` for debugging. |
| `--dump-checkpoints <dir>` | `score` (legacy) | Export intermediate activation `.bin` tensors on repeat 1 in legacy tensor mode. |

</details>

---

## Output Schema & Score Interpretation

Both `score` and `score-batch` report dual regression heads, binder probabilities, dimensions, VRAM footprint, and fine-grained stage timings (single-case `score` emits `warm_total_s`, while `score-batch` emits `warm_gpu_s`):

```json
{
  "case": "P000422",
  "device": "NVIDIA GeForce RTX 4070 Laptop GPU",
  "n_atoms": 1472,
  "n_tokens": 204,
  "n_msa": 1344,
  "payload_mb": 290.842678,
  "cold_unpack_s": 0.799,
  "gpu_upload_s": 0.756,
  "cold_ready_s": 1.555,
  "featurize_ms": 9.36,
  "init_stage_s": 0.116,
  "trunk_plus_heads_s": 5.297,
  "warm_total_s": 5.413,
  "warm_end_to_end_s": 5.422,
  "head1": -1.03690922,
  "head2": -1.28306353,
  "affinity_pred_value": -1.15998638,
  "ranking_score": 1.15998638,
  "prob1": 0.86103052,
  "prob2": 0.83537662,
  "prob_mean": 0.84820354,
  "weights_vram_mib": 720.64,
  "engine_peak_vram_mib": 1982.45,
  "device_used_mib": 2177.50
}
```

| Field | Formula / Physical Meaning | Ranking Guidance |
| --- | --- | --- |
| `head1`, `head2` | Dual Boltz-2 affinity head predictions | Log10 affinity scale predictions (`log₁₀(IC₅₀ in µM)`). |
| `affinity_pred_value` | `(head1 + head2) / 2` | More negative values indicate lower predicted IC50 (µM). |
| `ranking_score` | `-affinity_pred_value` (`-(head1 + head2) / 2`) | **Higher `ranking_score` ranks stronger.** Matches experimental `pKi` / `pKd` ordering within each assay. |
| `prob1`, `prob2`, `prob_mean` | Dual binary binder probabilities & mean | Separate binder classifier output head (not algebraically coupled to `affinity_pred_value`). |
| `featurize_ms`, `warm_total_s` / `warm_gpu_s` | Rust CPU featurization & GPU forward latency | Batch mode amortizes `cold_ready_s` across all jobs in the manifest. |

---

## Cofactors, Modified Residues & Augmentation

### Modified Amino-Acid Normalization & Receptor Cofactors

- **Supported Modified Amino Acids:** Normalizes selenomethionine (`MSE` -> `MET`, mapping `SE` -> `SD`), *S*-(2-amino-2-oxoethyl)-L-cysteine (`YCM` -> `CYS`), and N1-phosphonohistidine (`NEP` -> `HIS`) while preserving shared parent heavy-atom coordinates (`0/711` unsupported modified-residue series across `SP_Bench-711`). Other unsupported modified-residue coordinates remain unresolved sequence-alignment placeholders.
- **Default CCD Inclusion (`66` Receptor Components):** With raw inputs, both `score` and `score-batch` include supported non-water receptor ions and cofactors from the embedded wwPDB CCD table ([`canonical_ccd.rs`](rust-engine/src/canonical_ccd.rs)) as nonpolymer context with `affinity_mask = false`; the query ligand remains the affinity-scored component.
- **`--ignore-hetatm` Ablation:** Omits receptor cofactors, ions, and modified-residue `HETATM` coordinates (`MSE`, `YCM`, `NEP`) for comparisons against earlier `ATOM`-only workflows. Evaluated across **28 `SP_Bench-711` series (`531` pairs, `486` unique ligands)** covering 100% (`22/22` series, `332` pairs) of co-binding non-`Zn²⁺` metals (`CO`, `FE`, `NA`), organic cofactors (`ADP`+`MG`, `ATP`, `PLP`, `NAP`), N-terminal caps (`ACE`), and modified residues (`MSE`, `YCM`, `NEP`), plus 6 representative `ZN` series (`199` pairs).

<details>
<summary>All 66 Embedded wwPDB CCD Receptor Components (<code>rust-engine/src/canonical_ccd.rs</code>)</summary>

- **Metal & Inorganic Ions (22):** `ZN`, `MG`, `MN`, `CA`, `FE`, `FE2`, `CU`, `CU1`, `CO`, `NI`, `NA`, `K`, `CL`, `BR`, `IOD`, `CD`, `HG`, `SR`, `BA`, `CS`, `RB`, `LI`
- **Oxyanions & Small Molecules (5):** `SO4`, `PO4`, `NO3`, `CO3`, `OXY`
- **Buffers, Cryoprotectants & Terminal Caps (11):** `ACT`, `EDO`, `GOL`, `DMS`, `BME`, `FMT`, `CIT`, `TAR`, `MES`, `ACE`, `NH2`
- **Hemes, Nucleotides, Flavins & Organic Cofactors (21):** `HEM`, `HEC`, `FAD`, `FMN`, `NAD`, `NAP`, `NDP`, `ATP`, `ADP`, `AMP`, `GTP`, `GDP`, `GMP`, `CTP`, `UTP`, `SAH`, `SAM`, `PLP`, `TPP`, `COA`, `ACO`
- **Carbohydrates / Glycans (7):** `NAG`, `MAN`, `BMA`, `FUC`, `GAL`, `GLC`, `SIA`

</details>

### Coordinate Augmentation Policy

> [!WARNING]
> **`--no-augment` is an experimental ablation flag only.** The Boltz-2 `AtomEncoder` uses per-residue `center_random_augmentation` during both training and standard inference. Passing `--no-augment` fixes the reference conformer (`0`) and disables Haar `SO(3)` rotation + translation—producing seed-invariant outputs across seeds on `P000422`, but shifting BF16 `affinity_pred_value` from **`−1.1600`** to **`+0.6217`** and dropping `prob_mean` from **`0.8482`** to **`0.5313`**. Keep standard augmentation and **`--seed 20261201`** for all production scoring and benchmark comparisons.

---

## Weight Bundles & Provenance

Verify bundle integrity against [`provenance.json`](provenance.json) before comparing scores:

| Artifact | Role / Precision | Exact Size (bytes) | SHA-256 Digest |
| --- | --- | ---: | --- |
| `boltz2_aff_bf16_plane.kaff2` | Phase 3 separated BF16 bit-plane bundle (`KAFFV002`) | `290,842,678` | `b5309b5c43ecee499da253351185defca612bb86f7c5de4fc0f4dac71368e360` |
| `boltz2_aff_q8_g32.kaff` | Phase 3 compact 8-bit group-32 quantized bundle (`KAFFV001`) | `236,753,042` | `71719722435e6de715ba46436d4b5ca37bcfcecf7ca7c0960ca4e30da9392538` |
| `boltz2_aff.ckpt` | Upstream `Boltz v2.2.1` PyTorch checkpoint (**MIT**, converted locally) | — | `dcc5cd3722b1c9eaa34267e4ae32f55cbbf1963f4c19319381ccfa30fdd2ca9e` |
| `boltz2_aff_bf16_fast.kaff2` | Archived Phase 2 406-pair prepared-tensor benchmark reference | `290,829,846` | `f8d7927ed0289ece925853d3f5a47bd3f169039477a4ea6595c39ebd803e8d19` |

```sh
# Linux / WSL2
sha256sum /path/to/boltz2_aff_bf16_plane.kaff2
```

```powershell
# Windows PowerShell
Get-FileHash -Algorithm SHA256 .\weights\boltz2_aff_bf16_plane.kaff2
```

---

## Verification & Validation Evidence

Run the locked Rust unit suite and release build after any source change:

```sh
cargo test --locked --manifest-path rust-engine/Cargo.toml
cargo build --release --locked --manifest-path rust-engine/Cargo.toml
```

- **Unit Coverage (`4/4` featurizer tests):** Verifies `MSE`, `YCM`, and `NEP` modified-residue normalization and `--ignore-hetatm` ablation, zinc (`ZN`) and magnesium (`MG`) template handling, and reference-position seed independence under `--no-augment`.
- **GPU Smoke Test (`P000422`):** Score the project's `P000422` receptor, Apex Top1 SDF, and matching A3M (`seed 20261201`), confirm finite `head1`/`head2` outputs and `ranking_score = -(head1 + head2) / 2`, and check exact input/weight SHA-256 digests before comparing numbers.

| Evidence | Backend & Scope | Key Verified Results |
| --- | --- | --- |
| **Source import smoke test** | Native Phase 3 on **RTX 4070 Laptop** (`P000422` raw inputs, `204` tokens, `1,344` MSA rows, `--seed 20261201`) | Windows `BF16-Plane` `affinity_pred_value`: **`−1.15998638`**; Windows & WSL2 `Q8_G32` mean: **`−1.16097605`** (both heads identical across Windows and WSL2). |
| **CCD, modified-AA & ablation patches** | `RTX 4070 Laptop` across **28 `SP_Bench-711` series** (`531` pairs, `486` unique ligands, `13` classes) + `P000422` / `P010206` | **`0/711`** unsupported modified-AA series (`YCM -> CYS`, `NEP -> HIS`); `0` errors across all `531` pairs; `Q8_G32` vs `BF16-Plane` `MAE = 0.0141`, **`r = 0.99994`** (`134` dual-precision pairs); `BF16 --ignore-hetatm` vs MN5 H100 `MAE = 0.0981`, **`r = 0.99010`** (`531` pairs). |
| **Raw-input parity validation** | Phase 3 across **40 ligand–series pairs** (`20 Ki` + `20 Kd`, `39` ligands, `24` series, `23` PDBs) | `40/40` matched reference MSA and token dimensions. Same-orientation `Q8` vs `BF16`: median `|Δ| = 0.0165`, max `0.0511`. Native `BF16` vs PyTorch `FP32` (different augmentation orientations): median `|Δ| = 0.0640`, max `0.2684` (`35/40` within `0.20`). |
| **406-pair local validation** | Archived Phase 2 `BF16-Fast` on **RTX 4070 Laptop** (prepared tensor folders) + `Q8_G32` 4-pair audit | Historical baseline for prepared-input inference alongside the 40-pair raw-input validation above. |
| **MN5 reference validation** | [Apex Affinity reference edition](https://github.com/zduzgun/kite-apex/tree/509c6b902a8c8c5c42aa500f107da43d8c5aeb4a/editions/affinity) (`Boltzina/PyTorch` on **MareNostrum 5 H100**) | `406/406` fixed-pose reference cases plus `52`-series and `711`-series `SP_Bench` campaigns (separate `Ki` and `Kd` evaluations). |

> [!NOTE]
> **Validation Boundaries:** Native Phase 3 and the PyTorch reference backend use different augmentation PRNG streams, so exact pointwise equality requires identical transformed coordinates. The remaining `220` additional `Zn²⁺` series in `SP_Bench-711` share the validated `ZN` template. Multi-GPU hardware validation beyond **NVIDIA RTX 4070 Laptop** and **NVIDIA H100 (MN5)** remains open. Phase 4 adds experimental `KITE2` pose generation in a separate development tree (two docking pilot cases).

---

## Attribution & Acknowledgments

**KITE Apex** supplied the benchmark poses, **Boltz-2** supplies the trained affinity model, and **Boltzina** supplies the fixed-pose reference architecture. See [`NOTICE.md`](NOTICE.md) for third-party licenses, [`LICENSE`](LICENSE) for the private source policy, and [`PRODUCT-LICENSE.md`](PRODUCT-LICENSE.md) for academic and paid commercial product terms (earlier valid grants remain in force).

- **Boltz-2 Model & Weights (`v2.2.1`, MIT):** [github.com/jwohlwend/boltz](https://github.com/jwohlwend/boltz/tree/v2.2.1#license) · Passaro *et al.*, [`doi:10.1101/2025.06.14.659707`](https://doi.org/10.1101/2025.06.14.659707)
- **Boltzina Fixed-Pose Reference (MIT):** [Pinned commit `227f2e5`](https://github.com/ohuelab/boltzina/tree/227f2e534a23c8bdecf50f5f37af6d81069e84ec) · [`arXiv:2508.17555`](https://arxiv.org/abs/2508.17555)

### Acknowledgments

We thank the [Boltz-2](https://github.com/jwohlwend/boltz) team for releasing their architecture and model weights openly under the MIT License, and the [Boltzina](https://github.com/ohuelab/boltzina) authors for pioneering decoupled fixed-pose affinity rescoring. We also thank the [wwPDB](https://www.wwpdb.org), [ChEMBL](https://www.ebi.ac.uk/chembl/), [ColabFold](https://github.com/sokrypton/ColabFold), [AutoDock Vina](https://github.com/ccsb-scripps/AutoDock-Vina), [GNINA](https://github.com/gnina/gnina), and [RDKit](https://github.com/rdkit/rdkit) teams for making their structural dictionaries, bioactivity databases, and open-source modeling tools available to the community, as well as the Barcelona Supercomputing Center (BSC-CNS, MareNostrum 5) and TÜBİTAK ULAKBİM (TRUBA) for high-performance computing resources.
