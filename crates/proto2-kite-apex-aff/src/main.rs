//! Prototype 2 (`kite-apex-aff`): Single-File 40 MB KITE Apex (4 Physical Engines + 3 GNINA CNNs + MMFF94)
//! + Pure-Rust/PTX Boltz-2 Fixed-Pose Affinity Engine (`~278 MB` Q8_G32 single binary).

use kite_apex_dock_core::{main_entry, UnifiedCliConfig};
use std::process::ExitCode;

fn main() -> ExitCode {
    main_entry(UnifiedCliConfig {
        bin_name: "kite-apex-aff",
        product_title: "KITE Apex + Affinity (Prototype 2: 4-Engine Apex + 3 CNNs + Boltz-2 Affinity)",
        allow_apex_plus: false,
        extra_generator: None,
    })
}
