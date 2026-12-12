//! MSA resolution: local `--msa <[CHAIN:]aln.a3m[.gz]>`, offline single-sequence (`query-only`)
//! fallback, and optional `--auto-msa` remote ColabFold MMseqs2 API client with local cache.

use crate::featurizer::receptor_chain_sequences;
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::Duration;

const COLABFOLD_API: &str = "https://api.colabfold.com";

#[derive(Deserialize)]
struct TicketResp {
    id: String,
    status: String,
}

fn fnv1a64_hex(s: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

fn curl_json_post(url: &str, form_field: &str) -> Result<Vec<u8>, String> {
    let out = Command::new("curl")
        .args([
            "-sS",
            "--fail",
            "-A",
            "kite-affinity/1.0",
            "-X",
            "POST",
            "--data-urlencode",
            form_field,
            "-d",
            "mode=all",
            url,
        ])
        .output()
        .map_err(|e| format!("failed to invoke curl for --auto-msa: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "MMseqs2 POST {url} failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(out.stdout)
}

fn curl_get(url: &str) -> Result<Vec<u8>, String> {
    let out = Command::new("curl")
        .args(["-sS", "--fail", "-L", "-A", "kite-affinity/1.0", url])
        .output()
        .map_err(|e| format!("failed to invoke curl for --auto-msa: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "MMseqs2 GET {url} failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(out.stdout)
}

/// Minimal USTAR tar reader extracting `uniref.a3m` (or concatenating `*.a3m`) from `download/{id}` `.tar.gz`.
fn extract_a3m_from_targz(tgz_bytes: &[u8]) -> Result<String, String> {
    let mut gz = GzDecoder::new(tgz_bytes);
    let mut tar = Vec::new();
    gz.read_to_end(&mut tar)
        .map_err(|e| format!("decompress MMseqs2 tar.gz: {e}"))?;

    let mut uniref: Option<String> = None;
    let mut fallback_a3m = String::new();
    let mut pos = 0usize;
    while pos + 512 <= tar.len() {
        let hdr = &tar[pos..pos + 512];
        if hdr.iter().all(|&b| b == 0) {
            break;
        }
        let name_end = hdr[0..100].iter().position(|&b| b == 0).unwrap_or(100);
        let name = String::from_utf8_lossy(&hdr[0..name_end]).to_string();
        let size_str = String::from_utf8_lossy(&hdr[124..136]);
        let size_oct = size_str.trim_matches(|c: char| c == '\0' || c.is_ascii_whitespace());
        let fsize = usize::from_str_radix(size_oct, 8).unwrap_or(0);
        let data_start = pos + 512;
        let data_end = (data_start + fsize).min(tar.len());

        if name.ends_with(".a3m") && fsize > 0 {
            // Strip NUL bytes sometimes present in ColabFold combined A3M archives
            let clean: Vec<u8> = tar[data_start..data_end]
                .iter()
                .copied()
                .filter(|&b| b != 0)
                .collect();
            let text = String::from_utf8_lossy(&clean).into_owned();
            if name.ends_with("uniref.a3m") {
                uniref = Some(text);
            } else {
                fallback_a3m.push_str(&text);
                if !fallback_a3m.ends_with('\n') {
                    fallback_a3m.push('\n');
                }
            }
        }
        let blocks = (fsize + 511) / 512;
        pos = data_start + blocks * 512;
    }
    if let Some(u) = uniref {
        Ok(u)
    } else if !fallback_a3m.trim().is_empty() {
        Ok(fallback_a3m)
    } else {
        Err("MMseqs2 archive contained no .a3m alignment files".into())
    }
}

fn fetch_colabfold_a3m_for_seq(seq: &str, out_a3m: &Path) -> Result<(), String> {
    let query = format!("q=>query\n{seq}\n");
    let submit_url = format!("{COLABFOLD_API}/ticket/msa");
    let resp_bytes = curl_json_post(&submit_url, &query)?;
    let mut ticket: TicketResp = serde_json::from_slice(&resp_bytes)
        .map_err(|e| format!("parse MMseqs2 ticket JSON: {e}"))?;

    for _ in 0..120 {
        match ticket.status.as_str() {
            "COMPLETE" => {
                let dl_url = format!("{COLABFOLD_API}/result/download/{}", ticket.id);
                let tgz = curl_get(&dl_url)?;
                let a3m = extract_a3m_from_targz(&tgz)?;
                if let Some(p) = out_a3m.parent() {
                    fs::create_dir_all(p).map_err(|e| e.to_string())?;
                }
                fs::write(out_a3m, a3m).map_err(|e| e.to_string())?;
                return Ok(());
            }
            "ERROR" | "MAINTENANCE" => {
                return Err(format!("MMseqs2 server returned status {}", ticket.status));
            }
            _ => {
                thread::sleep(Duration::from_secs(3));
                let poll_url = format!("{COLABFOLD_API}/ticket/{}", ticket.id);
                let pbytes = curl_get(&poll_url)?;
                ticket = serde_json::from_slice(&pbytes)
                    .map_err(|e| format!("parse MMseqs2 status JSON: {e}"))?;
            }
        }
    }
    Err("MMseqs2 server timed out after 360 seconds".into())
}

/// Resolves MSA specifications for `receptor_pdb`:
///   1. If `explicit_msas` is non-empty, returns `(explicit_msas, "local_a3m")`.
///   2. Else if `auto_msa` is true, fetches/caches per-unique-chain A3Ms via ColabFold MMseqs2 API
///      into `cache_dir` (default `./.kite_msa_cache`) and returns `("CHAIN:path.a3m", "auto_mmseqs2")`.
///   3. Else returns `(empty, "query_only_single_seq")` for 100% offline single-sequence inference.
pub fn resolve_msas_for_receptor(
    receptor_pdb: &Path,
    explicit_msas: &[String],
    auto_msa: bool,
    cache_dir: Option<&Path>,
    ignore_hetatm: bool,
) -> Result<(Vec<String>, &'static str), String> {
    if !explicit_msas.is_empty() {
        return Ok((explicit_msas.to_vec(), "local_a3m"));
    }
    if !auto_msa {
        return Ok((Vec::new(), "query_only_single_seq"));
    }

    let chains = receptor_chain_sequences(receptor_pdb, ignore_hetatm)?;
    let cdir = cache_dir
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("kite_affinity_msa_cache"));
    fs::create_dir_all(&cdir).map_err(|e| format!("create MSA cache {}: {e}", cdir.display()))?;

    let mut seq_to_path: HashMap<String, PathBuf> = HashMap::new();
    let mut specs: Vec<String> = Vec::with_capacity(chains.len());
    for (chain_id, seq) in chains {
        let a3m_path = if let Some(p) = seq_to_path.get(&seq) {
            p.clone()
        } else {
            let key = format!("seq_{}_{}.a3m", seq.len(), fnv1a64_hex(&seq));
            let target = cdir.join(key);
            if !target.is_file() {
                eprintln!(
                    "[kite-affinity] --auto-msa: fetching MMseqs2 alignment for chain {} ({} aa)...",
                    chain_id,
                    seq.len()
                );
                fetch_colabfold_a3m_for_seq(&seq, &target)?;
            }
            seq_to_path.insert(seq, target.clone());
            target
        };
        specs.push(format!("{}:{}", chain_id, a3m_path.display()));
    }
    Ok((specs, "auto_mmseqs2"))
}
