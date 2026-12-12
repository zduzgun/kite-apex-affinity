//! External Docking CLI Bridge (`--docker`).
//!
//! Wraps any external molecular docking tool (AutoDock Vina, QuickVina 2, Smina, GNINA, PLANTS,
//! KITE, or an arbitrary user command template) to execute docking and capture its output pose file
//! (`PDBQT`, `SDF`, `MOL2`, or `PDB`) for immediate GPU Boltz-2 Affinity rescoring.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

pub struct DockerRunSpec<'a> {
    /// Preset name (`vina`, `qvina2`, `smina`, `gnina`, `kite`) OR full command template
    /// containing `{out}` (and optionally `{receptor}`, `{ligand}`, `{box}`).
    pub driver_or_template: &'a str,
    pub docker_bin: Option<&'a Path>,
    pub receptor_for_docker: &'a Path,
    pub ligand_for_docker: &'a Path,
    pub pocket_box: Option<&'a Path>,
    pub extra_args: &'a [String],
    pub out_poses_path: Option<&'a Path>,
}

pub struct DockerRunOutcome {
    pub command_line: String,
    pub poses_path: PathBuf,
    pub elapsed_s: f64,
}

fn default_out_extension(driver: &str) -> &'static str {
    let low = driver.to_ascii_lowercase();
    if low.contains("gnina") || low.contains("smina_sdf") || low.contains("kite") {
        "sdf"
    } else if low.contains("plants") || low.contains("gold") {
        "mol2"
    } else {
        "pdbqt"
    }
}

pub fn run_external_docker(spec: &DockerRunSpec<'_>) -> Result<DockerRunOutcome, String> {
    let drv = spec.driver_or_template.trim();
    let out_path = match spec.out_poses_path {
        Some(p) => p.to_path_buf(),
        None => {
            let ext = default_out_extension(drv);
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis())
                .unwrap_or(0);
            std::env::temp_dir().join(format!("kite_affinity_docker_{stamp}.{ext}"))
        }
    };
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }

    let t0 = Instant::now();
    // Case A: User supplied a command template (contains whitespace or `{out}`)
    if drv.contains("{out}") || drv.contains(' ') {
        let mut cmd_str = drv.to_string();
        if drv.contains("{out}") {
            // Quote substituted paths if not already quoted in template
            let sub_rec = if drv.contains("\"{receptor}\"") {
                spec.receptor_for_docker.display().to_string()
            } else {
                format!("\"{}\"", spec.receptor_for_docker.display())
            };
            let sub_lig = if drv.contains("\"{ligand}\"") {
                spec.ligand_for_docker.display().to_string()
            } else {
                format!("\"{}\"", spec.ligand_for_docker.display())
            };
            let sub_out = if drv.contains("\"{out}\"") {
                out_path.display().to_string()
            } else {
                format!("\"{}\"", out_path.display())
            };
            cmd_str = drv
                .replace("{receptor}", &sub_rec)
                .replace("{ligand}", &sub_lig)
                .replace("{out}", &sub_out);
            if let Some(bx) = spec.pocket_box {
                let sub_box = if drv.contains("\"{box}\"") {
                    bx.display().to_string()
                } else {
                    format!("\"{}\"", bx.display())
                };
                cmd_str = cmd_str.replace("{box}", &sub_box);
            }
        }
        #[cfg(windows)]
        let status = {
            use std::os::windows::process::CommandExt;
            let mut c = Command::new("cmd.exe");
            c.raw_arg(format!("/S /C \"{cmd_str}\""));
            c.status()
        };
        #[cfg(not(windows))]
        let status = Command::new("sh").args(["-c", &cmd_str]).status();
        let status =
            status.map_err(|e| format!("failed to launch external docker `{cmd_str}`: {e}"))?;

        if !status.success() {
            return Err(format!(
                "external docker command exited with status {status}: `{cmd_str}`"
            ));
        }
        if !out_path.is_file() {
            return Err(format!(
                "external docker succeeded but expected pose file `{}` was not created",
                out_path.display()
            ));
        }
        return Ok(DockerRunOutcome {
            command_line: cmd_str,
            poses_path: out_path,
            elapsed_s: t0.elapsed().as_secs_f64(),
        });
    }

    // Case B: Preset driver (`vina`, `qvina2`, `smina`, `gnina`, `kite`)
    let bin = spec
        .docker_bin
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| drv.to_string());
    let mut cmd = Command::new(&bin);
    match drv.to_ascii_lowercase().as_str() {
        "vina" | "qvina2" | "qvina" | "smina" | "gnina" => {
            cmd.arg("--receptor")
                .arg(spec.receptor_for_docker)
                .arg("--ligand")
                .arg(spec.ligand_for_docker);
            if let Some(bx) = spec.pocket_box {
                cmd.arg("--config").arg(bx);
            }
            cmd.arg("--out").arg(&out_path);
            for a in spec.extra_args {
                cmd.arg(a);
            }
        }
        "kite" | "kite3" => {
            let bx = spec
                .pocket_box
                .ok_or("preset `--docker kite` requires `--box <config.txt|box.json>`")?;
            let work_dir = out_path.with_extension("kite_work");
            if work_dir.exists() {
                let _ = fs::remove_dir_all(&work_dir);
            }
            cmd.arg("dock")
                .arg("--mode")
                .arg("apex")
                .arg(spec.receptor_for_docker)
                .arg(spec.ligand_for_docker)
                .arg(bx)
                .arg(&work_dir);
            for a in spec.extra_args {
                cmd.arg(a);
            }
            let cmd_line = format!("{cmd:?}");
            let st = cmd
                .status()
                .map_err(|e| format!("failed to launch `{bin}`: {e}"))?;
            if !st.success() {
                return Err(format!("`{bin}` exited with {st}"));
            }
            let produced = work_dir.join("poses.sdf");
            if !produced.is_file() {
                return Err(format!("`{bin}` did not create {}", produced.display()));
            }
            fs::copy(&produced, &out_path).map_err(|e| e.to_string())?;
            return Ok(DockerRunOutcome {
                command_line: cmd_line,
                poses_path: out_path,
                elapsed_s: t0.elapsed().as_secs_f64(),
            });
        }
        other => {
            return Err(format!(
                "unknown --docker preset '{other}'; use vina, qvina2, smina, gnina, kite, or a command template containing {{out}}"
            ));
        }
    }

    let cmd_line = format!("{cmd:?}");
    let st = cmd
        .status()
        .map_err(|e| format!("failed to launch `{bin}`: {e}"))?;
    if !st.success() {
        return Err(format!("external docker `{bin}` exited with {st}"));
    }
    if !out_path.is_file() {
        return Err(format!(
            "external docker `{bin}` completed without writing {}",
            out_path.display()
        ));
    }
    Ok(DockerRunOutcome {
        command_line: cmd_line,
        poses_path: out_path,
        elapsed_s: t0.elapsed().as_secs_f64(),
    })
}
