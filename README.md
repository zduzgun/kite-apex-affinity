# KITE Apex Affinity

Dock a ligand in a defined binding pocket, inspect the CNN ranking and optionally score selected poses with Boltz-2. You can also rescore poses saved by another docking program.

## Download

[13 December 2026 release](https://github.com/zduzgun/kite-apex-affinity/releases/tag/apex-affinity-2026.12.13) · [SHA-256 checksums](https://github.com/zduzgun/kite-apex-affinity/releases/download/apex-affinity-2026.12.13/SHA256SUMS.txt)

| Platform | Apex · four search engines | Apex+ · adds KITE2 diffusion |
|---|---|---|
| **Windows x86-64** | [Windows · Apex](https://github.com/zduzgun/kite-apex-affinity/releases/download/apex-affinity-2026.12.13/kite-apex-aff-windows-x86_64.exe)<br><code>kite-apex-aff-windows-x86_64.exe</code> | [Windows · Apex+](https://github.com/zduzgun/kite-apex-affinity/releases/download/apex-affinity-2026.12.13/kite-apex-plus-aff-windows-x86_64.exe)<br><code>kite-apex-plus-aff-windows-x86_64.exe</code> |
| **Linux x86-64** | [Linux · Apex](https://github.com/zduzgun/kite-apex-affinity/releases/download/apex-affinity-2026.12.13/kite-apex-aff-linux-x86_64)<br><code>kite-apex-aff-linux-x86_64</code> | [Linux · Apex+](https://github.com/zduzgun/kite-apex-affinity/releases/download/apex-affinity-2026.12.13/kite-apex-plus-aff-linux-x86_64)<br><code>kite-apex-plus-aff-linux-x86_64</code> |

Choose the row for your operating system. Windows files end in `.exe`. Linux files have no extension. Choose Apex unless you need the extra diffusion search.

Sign in with a GitHub account that has access to this private repository. Each file includes the model weights it uses. All four report version `1.0.0-alpha.4`. Record the release tag and file hash to identify the exact build.

Authorized academic teaching and independent noncommercial research qualify for a no-fee written grant. Commercial use requires a separate paid agreement. See the [product terms](PRODUCT-LICENSE.md), [source policy](LICENSE) and [component notices](NOTICE.md).

## Check the installation

Boltz-2 inference requires an NVIDIA GPU, a compatible driver and cuBLAS 12.

**Windows · PowerShell**

```powershell
.\kite-apex-aff-windows-x86_64.exe doctor --json
.\kite-apex-aff-windows-x86_64.exe profiles
```

**Linux · Bash**

```sh
chmod +x kite-apex-aff-linux-x86_64
./kite-apex-aff-linux-x86_64 doctor --json
./kite-apex-aff-linux-x86_64 profiles
```

Use a PDB receptor, one SDF ligand and a pocket file. A text pocket file uses `center_x`, `center_y`, `center_z`, `size_x`, `size_y` and `size_z`, one `key = value` per line in ångströms. Supply a new output directory for each run.

## Choose the score

**CNN only.** Set the profile explicitly. The default profile is Cruise. In Apex mode the program pools candidates from KITE3, QuickVina 2, GNINA and KITE-GA.

**Windows · PowerShell**

```powershell
.\kite-apex-aff-windows-x86_64.exe dock --mode apex receptor.pdb query.sdf config.txt cnn_run
```

**Linux · Bash**

```sh
./kite-apex-aff-linux-x86_64 dock --mode apex receptor.pdb query.sdf config.txt cnn_run
```

Read `cnn_score` for pose ranking and `cnn_affinity_pk` for the affinity estimate in `cnn_run/results.csv`. The first row is the highest-ranked pose.

**CNN plus Boltz-2.** Add `--affinity` to score a selected set of poses. Use the second command only if you want the additional diffusion search.

**Windows · PowerShell**

```powershell
.\kite-apex-aff-windows-x86_64.exe dock --mode apex --affinity --affinity-top-k 3 receptor.pdb query.sdf config.txt affinity_run
.\kite-apex-plus-aff-windows-x86_64.exe dock --mode apex+ --affinity --affinity-top-k 3 receptor.pdb query.sdf config.txt plus_run
```

**Linux · Bash**

```sh
./kite-apex-aff-linux-x86_64 dock --mode apex --affinity --affinity-top-k 3 receptor.pdb query.sdf config.txt affinity_run
chmod +x kite-apex-plus-aff-linux-x86_64
./kite-apex-plus-aff-linux-x86_64 dock --mode apex+ --affinity --affinity-top-k 3 receptor.pdb query.sdf config.txt plus_run
```

The default hybrid selection can choose different poses from the first three CNN rows. Read `hybrid_s_rank` in `affinity_summary.json` for the ligand ranking score and `affinity_results.csv` for individual poses. Higher scores rank first. These scores have a different scale from `cnn_affinity_pk`. In Apex+, check `search_budget.kite2` in `run.json` to see whether diffusion contributed any valid poses.

**Rescore a saved pose.** This example keeps the first CNN pose fixed.

**Windows · PowerShell**

```powershell
.\kite-apex-aff-windows-x86_64.exe rescore --receptor receptor.pdb --poses cnn_run/poses.sdf --ligand-ref query.sdf --top-k 1 --output first_pose.json
```

**Linux · Bash**

```sh
./kite-apex-aff-linux-x86_64 rescore --receptor receptor.pdb --poses cnn_run/poses.sdf --ligand-ref query.sdf --top-k 1 --output first_pose.json
```

Read `best_ranking_score` from the JSON. The examples use the receptor sequence alone. For an existing alignment, pass `--msa A:chain_A.a3m` with the actual chain identifier. Record the alignment source, seed and pose selection settings when comparing runs.

## Reproducibility

The binaries above were checked on Windows and Linux under WSL with an RTX 4070 Laptop GPU using the 5V8O example. This check covers execution on one complex. The historical fixed-pose reference implementation in this branch and the integrated executables are separate builds. The source tree on this branch alone cannot rebuild the release files.
