//! Multi-section self-packing executable trailer (`KITEPK01`) with backwards compatibility
//! for single-section `KITEAFF2` trailers.
//!
//! Layout at end of packed executable:
//!   [base executable padded to 64 B]
//!   [section 0 payload padded to 64 B]
//!   [section 1 payload padded to 64 B]
//!   ...
//!   [JSON directory bytes]
//!   [dir_len: u64 LE][total_payload_span: u64 LE][reserved: 8 B][magic: b"KITEPK01"] (32 B footer)

use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

const FOOTER_LEN: usize = 32;
const MAGIC_MULTI: &[u8; 8] = b"KITEPK01";

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SectionEntry {
    pub tag: String,
    pub rel_offset: u64,
    pub length: u64,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
struct PackDirectory {
    sections: Vec<SectionEntry>,
}

/// Reads a named section (e.g. `"KAFF"`, `"CNNS"`, `"MMFF"`) from `exe` if a `KITEPK01`
/// multi-section trailer is present.
pub fn read_embedded_section(exe: &Path, tag: &str) -> Result<Option<Vec<u8>>, String> {
    let mut f = File::open(exe).map_err(|e| e.to_string())?;
    let total = f.metadata().map_err(|e| e.to_string())?.len();
    if total < FOOTER_LEN as u64 {
        return Ok(None);
    }
    f.seek(SeekFrom::End(-(FOOTER_LEN as i64)))
        .map_err(|e| e.to_string())?;
    let mut footer = [0u8; FOOTER_LEN];
    f.read_exact(&mut footer).map_err(|e| e.to_string())?;
    if &footer[24..32] != MAGIC_MULTI {
        return Ok(None);
    }
    let dir_len = u64::from_le_bytes(footer[0..8].try_into().unwrap());
    let span_len = u64::from_le_bytes(footer[8..16].try_into().unwrap());
    if dir_len == 0 || span_len + dir_len + (FOOTER_LEN as u64) > total {
        return Err("corrupt KITEPK01 multi-section trailer".into());
    }
    let dir_start = total - (FOOTER_LEN as u64) - dir_len;
    let payload_base = dir_start - span_len;

    f.seek(SeekFrom::Start(dir_start))
        .map_err(|e| e.to_string())?;
    let mut dir_buf = vec![0u8; dir_len as usize];
    f.read_exact(&mut dir_buf).map_err(|e| e.to_string())?;
    let dir: PackDirectory =
        serde_json::from_slice(&dir_buf).map_err(|e| format!("KITEPK01 dir JSON: {e}"))?;

    for sec in &dir.sections {
        if sec.tag == tag {
            if sec.rel_offset + sec.length > span_len {
                return Err(format!("corrupt KITEPK01 section '{}'", sec.tag));
            }
            f.seek(SeekFrom::Start(payload_base + sec.rel_offset))
                .map_err(|e| e.to_string())?;
            let mut buf = vec![0u8; sec.length as usize];
            f.read_exact(&mut buf).map_err(|e| e.to_string())?;
            return Ok(Some(buf));
        }
    }
    Ok(None)
}

/// Packs one or more `(tag, bytes)` sections onto `base_bin` and writes `output_bin`.
pub fn pack_multi_sections(
    base_bin: &Path,
    sections: &[(&str, Vec<u8>)],
    output_bin: &Path,
) -> Result<serde_json::Value, String> {
    let mut out =
        fs::read(base_bin).map_err(|e| format!("read base binary {}: {e}", base_bin.display()))?;
    while out.len() % 64 != 0 {
        out.push(0);
    }
    let payload_base = out.len();
    let mut entries: Vec<SectionEntry> = Vec::with_capacity(sections.len());

    for (tag, data) in sections {
        while (out.len() - payload_base) % 64 != 0 {
            out.push(0);
        }
        let rel_offset = (out.len() - payload_base) as u64;
        let length = data.len() as u64;
        out.extend_from_slice(data);
        entries.push(SectionEntry {
            tag: (*tag).to_string(),
            rel_offset,
            length,
        });
    }
    let span_len = (out.len() - payload_base) as u64;
    let dir_bytes =
        serde_json::to_vec(&PackDirectory { sections: entries.clone() }).map_err(|e| e.to_string())?;
    let dir_len = dir_bytes.len() as u64;
    out.extend_from_slice(&dir_bytes);

    let mut footer = [0u8; FOOTER_LEN];
    footer[0..8].copy_from_slice(&dir_len.to_le_bytes());
    footer[8..16].copy_from_slice(&span_len.to_le_bytes());
    footer[24..32].copy_from_slice(MAGIC_MULTI);
    out.extend_from_slice(&footer);

    if let Some(parent) = output_bin.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    fs::write(output_bin, &out).map_err(|e| format!("write {}: {e}", output_bin.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(output_bin, fs::Permissions::from_mode(0o755));
    }

    Ok(serde_json::json!({
        "packed_binary": output_bin.display().to_string(),
        "total_bytes": out.len(),
        "total_mb": (out.len() as f64) / 1e6,
        "sections": entries,
    }))
}
