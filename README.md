# KITE Apex Affinity

Private source. Only specifically authorized builds qualify for [no-fee academic or paid commercial licensing](PRODUCT-LICENSE.md). KITE3 is excluded from standalone use.

KITE Apex Affinity scores a supplied protein–ligand pose with the two Boltz-2 affinity heads. Use the receptor coordinates and docked ligand coordinates from the same reference frame. A common workflow is to export an Apex Top1 pose and score that geometry with the native command below.

This private development snapshot uses the AGY Phase 3 Rust engine and embedded CUDA PTX. The [source and model manifest](provenance.json) identifies the imported files and the compatible local weight bundles. The [Boltzina/PyTorch reference edition](https://github.com/zduzgun/kite-apex/tree/509c6b902a8c8c5c42aa500f107da43d8c5aeb4a/editions/affinity) provides the benchmark backend and an independently versioned reproduction path.

## Build and runtime

Use a recent stable Rust toolchain with Cargo and a host linker. The initial Windows and Linux builds use x86-64. On Windows, use the MSVC toolchain with Visual Studio Build Tools. On Linux or WSL2, use the GNU toolchain and a C linker.

```sh
cargo build --release --locked --manifest-path rust-engine/Cargo.toml
./rust-engine/target/release/boltz2-affinity-rs --help
```

On Windows, run `rust-engine/target/release/boltz2-affinity-rs.exe`. The build embeds PTX 8.7 for `sm_80`. Scoring requires compute capability 8.0 or later, an NVIDIA driver with CUDA 12.8-generation PTX JIT support, and CUDA 12 cuBLAS. The engine selects visible device 0. On a multi-GPU system, set `CUDA_VISIBLE_DEVICES` before starting the process. Provide `cublas64_12.dll` and its companion runtime libraries through `PATH` on Windows, or `libcublas.so.12` and its companion libraries through the Linux loader or `LD_LIBRARY_PATH`. The loader also checks `KITE_CUDA_RUNTIME_DIR` and its `nvidia/cublas/lib` and `nvidia/cuda_runtime/lib` subdirectories. The scoring process uses Rust, the NVIDIA driver and CUDA libraries. Python, PyTorch, RDKit and a Boltz cache are unnecessary for this process. [NVIDIA CUDA 12.8 driver requirements](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html#cuda-toolkit-and-corresponding-driver-versions)

Use either `boltz2_aff_bf16_plane.kaff2` or `boltz2_aff_q8_g32.kaff` from `boltz2-pure-rust-20261210/phase1/` in the internal development workspace, or obtain the asset from the maintainers. Use `sha256sum` on Linux or `Get-FileHash -Algorithm SHA256` on Windows to match [provenance.json](provenance.json). The original Boltz checkpoint requires conversion to KAFF. The converter scripts and generated bundles are maintained in the internal workspace.

## Score a supplied pose

```sh
./rust-engine/target/release/boltz2-affinity-rs score \
  --receptor receptor.pdb --ligand apex-top1.sdf --msa alignment.a3m \
  --weights /path/to/boltz2_aff_bf16_plane.kaff2 \
  --seed 20261201 --case-id example --output score.json
```

In PowerShell, the corresponding command is:

```powershell
.\rust-engine\target\release\boltz2-affinity-rs.exe score --receptor receptor.pdb --ligand apex-top1.sdf --msa alignment.a3m --weights .\weights\boltz2_aff_bf16_plane.kaff2 --seed 20261201 --case-id example --output score.json
```

- Supply a protein receptor PDB and one docked ligand in V2000 or V3000 SDF. The parser uses the first record in a multi-record SDF. The native scorer handles standard amino acids and common protonation aliases. It normalizes selenomethionine (`MSE`) to `MET` (`SE` to `SD`), `S`-(2-amino-2-oxoethyl)-L-cysteine (`YCM`) to `CYS`, and N1-phosphonohistidine (`NEP`) to `HIS` while preserving shared parent heavy-atom coordinates. Other unsupported modified-residue coordinates remain unresolved sequence-alignment placeholders.
- Use a matching A3M or A3M.gz alignment for each protein chain that should contribute to the score. An optional chain prefix filters by PDB chain ID. For example, pass `--msa A:./chain-a.a3m`. A one-letter prefix followed by an absolute slash path is interpreted as a drive. When alignments are supplied, a chain without a match of at least 80% sequence identity is omitted. With no alignment, the engine builds a query-only MSA from the PDB sequence. The raw validation used supplied MSAs. The default depth limit is 8,192.
- The JSON contains the case ID, device, input dimensions, two regression heads, their mean `affinity_pred_value`, its negative `ranking_score`, two binder probabilities, their mean, timings and VRAM measurements. Single-case `score` uses `warm_total_s`, while batch output uses `warm_gpu_s`.
- Higher `ranking_score` ranks stronger. The underlying Boltz-2 regression predicts log₁₀(IC₅₀ in µM). The SP_Bench comparison uses ordering against experimental pKi and pKd within each assay. Binder probability describes a separate model output.

For multiple poses, use a manifest such as the following and invoke `score-batch batch.json --weights /path/to/weights.kaff2 --warmup --output-jsonl scores.jsonl`. The manifest paths resolve from the current working directory. The batch writes one JSON line per completed case and stops at the first failure, so check both the exit code and the number of records.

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

The scorer also accepts a prepared tensor directory as the positional argument to `score`. For local packaging, use `pack-self <base_binary> <weights> <output_binary>` and set executable permission on Linux. The packed binary reads its embedded weights by default. Store it under the ignored `dist/` directory.

## Cofactors and coordinate augmentation

With raw inputs, both `score` and `score-batch` include supported non-water receptor ions and cofactors by default. The embedded wwPDB CCD table covers 66 components. These enter the model as nonpolymer receptor context with `affinity_mask = false`; the query ligand is the affinity-scored component. Use `--ignore-hetatm` to omit receptor cofactors, ions, and modified-residue HETATM coordinates (`MSE`, `YCM`, `NEP`) for comparisons with the earlier `ATOM`-only workflow. Cofactor and modified-residue ablations were evaluated on RTX 4070 across 28 SP_Bench-711 series (531 ligand–series pairs, 486 unique ligands) covering 100% (22/22 series, 332 pairs) of co-binding non-Zn²⁺ metal (`CO`, `FE`, `NA`), organic cofactor (`ADP` + `MG`, `ATP`, `PLP`, `NAP`), N-terminal cap (`ACE`), and modified amino-acid (`MSE`, `YCM`, `NEP`) series plus six representative `ZN` series (199 pairs).

**Experimental ablation:** `--no-augment` fixes the reference conformer and disables random rotation and translation in the raw-input featurizer. This produced identical scores across three seeds in the P000422 spot check. The Boltz-2 AtomEncoder uses per-residue `center_random_augmentation` in training and standard inference. Removing it changes the score distribution. On P000422, the BF16 affinity mean shifted from −1.1600 to +0.6217 and the mean binder probability fell from 0.8482 to 0.5313. Keep standard augmentation and `--seed 20261201` for ordinary scoring and benchmark comparisons.

## Verification and evidence

Run `cargo test --locked --manifest-path rust-engine/Cargo.toml` and the locked build after a source change. The featurizer tests (4/4) cover MSE, YCM, and NEP modified-residue normalization and `--ignore-hetatm` ablation, zinc and magnesium handling, and reference-position seed independence in ablation mode. For GPU smoke testing, run the raw-input command with the project's P000422 receptor, Apex Top1 SDF and matching A3M. Read the two finite regression heads, check `ranking_score = -(head1 + head2) / 2` within floating-point tolerance and compare against the expected values below. Verify the input and weight digests before comparing scores.

| Evidence | Backend and scope |
| --- | --- |
| Source import smoke test | Native Phase 3 on RTX 4070 Laptop with P000422 raw files and seed 20261201. Windows BF16-Plane affinity mean −1.15998638. Windows and WSL2 Q8_G32 affinity mean −1.16097605, with both heads matching across the two platforms. The input has 204 tokens and 1,344 MSA rows. |
| CCD, modified-AA, and augmentation patches | P000422 and P010206 matched the Phase 3 default scores in BF16 and Q8. P000422 matched after MET-to-MSE substitution, and `0002` reduced unsupported modified residues across SP_Bench-711 to 0/711 series (`YCM -> CYS`, `NEP -> HIS`). On RTX 4070, 28 SP_Bench-711 cofactor/modified-AA series (531 pairs, 486 unique ligands, 13 classes) completed with 0 errors (`Q8_G32` vs `BF16-Plane` MAE 0.0141, `r = 0.99994` across 134 dual-precision pairs; `BF16` `--ignore-hetatm` vs MN5 H100 `MAE = 0.0981`, `r = 0.99010` across 531 pairs). |
| Raw-input validation | Phase 3, 40 ligand–series pairs (20 Ki and 20 Kd), 39 ligands, 24 series and 23 PDB structures. All 40 matched reference MSA and token dimensions. Same-orientation Q8 versus BF16 median absolute difference 0.0165, maximum 0.0511. Native BF16 versus PyTorch FP32 with different augmentation orientations had median absolute difference 0.0640 and maximum 0.2684, with 35/40 within 0.20. |
| 406-pair local validation | Archived Phase 2 BF16-Fast on RTX 4070 with prepared tensor folders. This is an earlier build using a repacked BF16 bundle. Q8_G32 has a separate four-pair prepared-input audit and the 40-pair raw-input validation listed above. |
| MN5 reference validation | [Apex Affinity reference edition](https://github.com/zduzgun/kite-apex/tree/509c6b902a8c8c5c42aa500f107da43d8c5aeb4a/editions/affinity) using Boltzina/PyTorch on H100, with 406/406 fixed-pose cases. This same backend was used for the 52-series and 711-series SP_Bench campaigns, with separate Ki and Kd comparisons. |

The raw Phase 3 and reference paths use different augmentation generators, so an exact score comparison requires matching the transformed coordinates. Phase 3 validation covers the tested protein–ligand inputs. The CCD and modified-residue updates cover all biological cofactors and modified residues present in SP_Bench-711 (28 tested series, 531 pairs; remaining 220 additional Zn²⁺ series in SP_Bench-711 share the validated `ZN` template). Multi-device validation beyond RTX 4070 Laptop and H100 remains open. Phase 4 adds experimental KITE2 pose generation in a separate development tree. Its acceptance evidence covers two docking pilot cases.

## Attribution and data

KITE Apex supplied the benchmark poses. Boltz-2 supplies the trained affinity model. Boltzina supplies the fixed-pose reference implementation. See [third-party attribution](NOTICE.md) for Boltz-2, canonical residue data and dependencies. See the [private source policy](LICENSE) and [academic and commercial product terms](PRODUCT-LICENSE.md). Earlier grants remain in force. Store private inputs, CUDA libraries, generated weight bundles and build artifacts separately. [Boltz-2 model and license](https://github.com/jwohlwend/boltz/tree/v2.2.1#license) · [Pinned Boltzina reference](https://github.com/ohuelab/boltzina/tree/227f2e534a23c8bdecf50f5f37af6d81069e84ec)

- [Boltz-2, Passaro et al.](https://doi.org/10.1101/2025.06.14.659707)
- [Boltzina](https://arxiv.org/abs/2508.17555)

## Acknowledgments

We thank the [Boltz-2](https://github.com/jwohlwend/boltz) team for releasing their architecture and model weights openly under the MIT License, and the [Boltzina](https://github.com/ohuelab/boltzina) authors for pioneering decoupled fixed-pose affinity rescoring. We also thank the [wwPDB](https://www.wwpdb.org), [ChEMBL](https://www.ebi.ac.uk/chembl/), [ColabFold](https://github.com/sokrypton/ColabFold), [AutoDock Vina](https://github.com/ccsb-scripps/AutoDock-Vina), [GNINA](https://github.com/gnina/gnina), and [RDKit](https://github.com/rdkit/rdkit) teams for making their structural dictionaries, bioactivity databases, and open-source modeling tools available to the community, as well as the Barcelona Supercomputing Center (BSC-CNS, MareNostrum 5) and TÜBİTAK ULAKBİM (TRUBA) for high-performance computing resources.
