# Third-Party Open-Source, Model & Data Notices

KITE Apex Affinity (`boltz2-affinity-rs`)
Copyright 2026 Zekeriya Düzgün

First-party Rust and CUDA/PTX software in this repository is licensed under the Apache License, Version 2.0 (see LICENSE).

Third-party model weights, reference methods, chemical dictionaries, and libraries retain their upstream terms:
- Boltz-2 v2.2.1 architecture and model weights (`boltz2_aff.ckpt` and derived `.kaff`/`.kaff2` weight bundles): MIT License (Copyright (c) 2024-2025 Jeremy Wohlwend, Gabriele Corso, Saro Passaro, et al.; licenses/Boltz-MIT.txt).
- Boltzina fixed-pose scoring reference backend (commit 227f2e5): MIT License (Furui & Ohue, 2025).
- wwPDB Chemical Component Dictionary (canonical_aa.rs and 66-entry canonical_ccd.rs): CC0 1.0 Universal (formatted in Boltz-2 MIT template schema).
- Direct Cargo crates: flate2, serde, serde_json (MIT OR Apache-2.0); libloading (ISC). NVIDIA CUDA Driver and cuBLAS 12 are host-supplied.

Full upstream license texts are preserved in `licenses/Boltz-MIT.txt` and `licenses/Apache-2.0.txt`.
