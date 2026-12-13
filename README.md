# KITE Unified Single-File Prototype Suite (`v2.1.0`)

Zero-Python, Zero-PyTorch, Zero-RDKit, Zero-`BOLTZ_CACHE` pure-Rust + PTX single-file `Q8_G32` executables unifying molecular docking and `Boltz-2` binding affinity prediction on Windows (`x86_64`) and Linux (`x86_64`).

## Three Single-File Executables

| Binary | Footprint (Linux / Win) | Capabilities |
| --- | ---: | --- |
| **`kite-affinity`** | `238.6 MB` / `238.6 MB` | Universal multi-pose `Boltz-2 Affinity` rescorer (`SDF V2000/V3000`, torsion-scrambled `PDBQT`, `MOL2`, `PDB`, `score`, `score-batch`, `rescore-batch`, `run-docker`) |
| **`kite-apex-aff`** | `277.1 MB` / `280.5 MB` | 4-Engine `KITE Apex` (`kite3 + qvina2 + gnina + kite_ga`) + 3× embedded GNINA CNNs + in-process `Boltz-2 Affinity` (`--affinity`) |
| **`kite-apex-plus-aff`** | `558.5 MB` / `562.1 MB` | 5-Engine `KITE Apex+` (`4` physical engines + in-process GPU `kite2` `Boltz-2 RePaint AtomDiffusion`) + 3× GNINA CNNs + shared-Trunk `Boltz-2 Affinity` (`--affinity`) |

- **Optional Full `BF16-Plane` Override:** Every binary accepts `--weights <boltz2_aff_bf16_plane.kaff | boltz2_unified_bf16_plane.kaff>` at runtime without recompilation (`MAE = 0.0049–0.0054 log10` vs native PyTorch `Boltz-2`).
- **Default `--affinity` Selector (`v2.1.0` Symmetric Dual-Gate):** A single calibrated GNINA pose-plausibility threshold (`CNNscore >= 0.50`) gates both the physical anchor (`qvina2 #1`) and optional generative diffusion poses (`kite2 #1`).

See [`RELEASE-NOTES-V2.1.md`](RELEASE-NOTES-V2.1.md) and [`SHA256SUMS.json`](SHA256SUMS.json) for full verification details and binary checksums.

## Acknowledgments

We thank the [Boltz-2](https://github.com/jwohlwend/boltz) team for releasing their architecture and model weights openly under the MIT License, and the [Boltzina](https://github.com/ohuelab/boltzina) authors for pioneering decoupled fixed-pose affinity rescoring. We also thank the [AutoDock Vina](https://github.com/ccsb-scripps/AutoDock-Vina), [QuickVina 2](https://github.com/QVina/qvina), [GNINA](https://github.com/gnina/gnina), [Meeko](https://github.com/forlilab/Meeko), [RDKit](https://github.com/rdkit/rdkit), [tract](https://github.com/sonos/tract), [ColabFold](https://github.com/sokrypton/ColabFold), [wwPDB](https://www.wwpdb.org), and [ChEMBL](https://www.ebi.ac.uk/chembl/) teams for making their open-source tools, models, and structural databases available to the community, as well as the Barcelona Supercomputing Center (BSC-CNS, MareNostrum 5) and TÜBİTAK ULAKBİM (TRUBA) for high-performance computing resources.
