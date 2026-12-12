//! Loader and GPU weight materializer for KAFFV001 (FP16 / Q8_G32 / Q6_G32) and
//! KAFFV002 (BF16 / BF14 / BF13 separated bit-plane compressed bundles), including
//! self-contained executable trailer (`KITEAFF2`) reading and pre-fused GEMM matrices.

use super::cuda_api::{CudaContext, GpuBuf};
use flate2::read::ZlibDecoder;
use serde::Deserialize;

#[inline]
fn f16_le_to_f32(b: [u8; 2]) -> f32 {
    let h = u16::from_le_bytes(b) as u32;
    let sign = (h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1F;
    let mant = h & 0x03FF;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let shift = mant.leading_zeros() - 21;
            let m = (mant << shift) & 0x03FF;
            let e = 127 - 15 + 1 - shift;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[inline]
pub fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if ((bits >> 23) & 0xFF) == 0xFF && (bits & 0x7F_FFFF) != 0 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

#[derive(Deserialize, Clone)]
struct V1Entry {
    k: String,
    s: Vec<usize>,
    t: String,
    o: usize,
    n: usize,
}

#[derive(Deserialize)]
struct V1Meta {
    version: u32,
    tensors: Vec<V1Entry>,
}

#[derive(Deserialize, Clone)]
struct V2Entry {
    k: String,
    s: Vec<usize>,
    t: String,
    #[serde(default)]
    o: usize,
    #[serde(default)]
    n: usize,
    #[serde(default)]
    eo: usize,
    #[serde(default)]
    en: usize,
    #[serde(default)]
    so: usize,
    #[serde(default)]
    sn: usize,
}

#[derive(Deserialize)]
struct V2Meta {
    version: u32,
    exp_raw: usize,
    sm_raw: usize,
    other_raw: usize,
    tensors: Vec<V2Entry>,
}

pub enum KaffStore {
    V1 {
        entries: HashMap<String, V1Entry>,
        blob_offset: usize,
        raw: Vec<u8>,
    },
    V2 {
        entries: HashMap<String, V2Entry>,
        exp_plane: Vec<u8>,
        sm_plane: Vec<u8>,
        other_plane: Vec<u8>,
    },
}

fn zlib_decompress_exact(src: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mut dec = ZlibDecoder::new(src);
    let mut out = Vec::with_capacity(expected_len);
    dec.read_to_end(&mut out).map_err(|e| format!("zlib error: {e}"))?;
    if expected_len > 0 && out.len() != expected_len {
        return Err(format!("decompressed size mismatch: got {}, expected {expected_len}", out.len()));
    }
    Ok(out)
}

impl KaffStore {
    /// Reads embedded `KITEAFF2` trailer from current executable if present, otherwise from `path`.
    pub fn load_from_path_or_self(path: Option<&Path>) -> Result<(Self, usize), String> {
        let bytes = if let Some(p) = path {
            std::fs::read(p).map_err(|e| format!("failed to read {}: {e}", p.display()))?
        } else {
            let exe = std::env::current_exe().map_err(|e| e.to_string())?;
            Self::read_embedded_trailer(&exe)?
        };
        let payload_len = bytes.len();
        let store = Self::from_bytes(bytes)?;
        Ok((store, payload_len))
    }

    pub fn read_embedded_trailer(exe: &Path) -> Result<Vec<u8>, String> {
        if let Some(buf) = kite_affinity_core::bundle::read_embedded_section(exe, "KAFF")? {
            return Ok(buf);
        }
        let mut f = File::open(exe).map_err(|e| e.to_string())?;
        let total = f.metadata().map_err(|e| e.to_string())?.len();
        if total < 48 {
            return Err("executable does not contain an embedded KITEAFF2 weight section".into());
        }
        f.seek(SeekFrom::End(-48)).map_err(|e| e.to_string())?;
        let mut tail = [0u8; 48];
        f.read_exact(&mut tail).map_err(|e| e.to_string())?;
        if &tail[40..48] != b"KITEAFF2" {
            return Err("no KITEAFF2 embedded section found; pass --weights <file.kaff2>".into());
        }
        let size = u64::from_le_bytes(tail[0..8].try_into().unwrap()) as usize;
        if size == 0 || (size as u64) + 48 > total {
            return Err("corrupt KITEAFF2 trailer size".into());
        }
        f.seek(SeekFrom::End(-(48 + size as i64))).map_err(|e| e.to_string())?;
        let mut buf = vec![0u8; size];
        f.read_exact(&mut buf).map_err(|e| e.to_string())?;
        Ok(buf)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        if bytes.starts_with(b"KAFFZ001") {
            if bytes.len() < 16 {
                return Err("truncated KAFFZ001 archive".into());
            }
            let raw_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
            let raw_v1 = zlib_decompress_exact(&bytes[16..], raw_len)?;
            return Self::from_bytes(raw_v1);
        }
        if bytes.starts_with(b"KAFFV001") {
            let meta_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
            let meta: V1Meta = serde_json::from_slice(&bytes[16..16 + meta_len]).map_err(|e| e.to_string())?;
            if meta.version != 1 {
                return Err(format!("unsupported KAFFV001 version {}", meta.version));
            }
            let mut hdr_end = 16 + meta_len;
            if hdr_end % 64 != 0 {
                hdr_end += 64 - (hdr_end % 64);
            }
            let entries = meta.tensors.into_iter().map(|e| (e.k.clone(), e)).collect();
            Ok(Self::V1 {
                entries,
                blob_offset: hdr_end,
                raw: bytes,
            })
        } else if bytes.starts_with(b"KAFFV002") {
            let meta_z_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
            let exp_z_len = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
            let sm_z_len = u64::from_le_bytes(bytes[24..32].try_into().unwrap()) as usize;
            let other_z_len = u64::from_le_bytes(bytes[32..40].try_into().unwrap()) as usize;
            let p0 = 40;
            let p1 = p0 + meta_z_len;
            let p2 = p1 + exp_z_len;
            let p3 = p2 + sm_z_len;
            let p4 = p3 + other_z_len;
            if p4 > bytes.len() {
                return Err("truncated KAFFV002 archive".into());
            }
            let meta_raw = zlib_decompress_exact(&bytes[p0..p1], 0)?;
            let meta: V2Meta = serde_json::from_slice(&meta_raw).map_err(|e| e.to_string())?;
            if meta.version != 2 {
                return Err(format!("unsupported KAFFV002 version {}", meta.version));
            }
            let exp_plane = zlib_decompress_exact(&bytes[p1..p2], meta.exp_raw)?;
            let sm_plane = if sm_z_len == meta.sm_raw {
                bytes[p2..p3].to_vec()
            } else {
                zlib_decompress_exact(&bytes[p2..p3], meta.sm_raw)?
            };
            let other_plane = zlib_decompress_exact(&bytes[p3..p4], meta.other_raw)?;
            let entries = meta.tensors.into_iter().map(|e| (e.k.clone(), e)).collect();
            Ok(Self::V2 {
                entries,
                exp_plane,
                sm_plane,
                other_plane,
            })
        } else {
            Err("unknown weight bundle magic (expected KAFFV001 or KAFFV002)".into())
        }
    }

    pub fn has_key(&self, key: &str) -> bool {
        match self {
            Self::V1 { entries, .. } => entries.contains_key(key),
            Self::V2 { entries, .. } => entries.contains_key(key),
        }
    }

    pub fn get_f32(&self, key: &str) -> Result<Vec<f32>, String> {
        match self {
            Self::V1 { entries, blob_offset, raw } => {
                let e = entries.get(key).ok_or_else(|| format!("missing weight key {key}"))?;
                let numel: usize = e.s.iter().product();
                let slice = &raw[blob_offset + e.o..blob_offset + e.o + e.n];
                decode_v1_to_f32(&e.t, slice, numel)
            }
            Self::V2 { entries, exp_plane, sm_plane, other_plane } => {
                let e = entries.get(key).ok_or_else(|| format!("missing weight key {key}"))?;
                let numel: usize = e.s.iter().product();
                match e.t.as_str() {
                    "f32" => {
                        let s = &other_plane[e.o..e.o + e.n];
                        Ok(s.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
                    }
                    "f16" => {
                        let s = &other_plane[e.o..e.o + e.n];
                        Ok(s.chunks_exact(2).map(|c| f16_le_to_f32(c.try_into().unwrap())).collect())
                    }
                    "bf_m7" => Ok(decode_bf_plane(&exp_plane[e.eo..e.eo + e.en], &sm_plane[e.so..e.so + e.sn], numel, 7)),
                    "bf_m5" => Ok(decode_bf_plane(&exp_plane[e.eo..e.eo + e.en], &sm_plane[e.so..e.so + e.sn], numel, 5)),
                    "bf_m4" => Ok(decode_bf_plane(&exp_plane[e.eo..e.eo + e.en], &sm_plane[e.so..e.so + e.sn], numel, 4)),
                    other => Err(format!("unsupported V2 tensor dtype {other} for {key}")),
                }
            }
        }
    }

    pub fn get_bf16_bits(&self, key: &str) -> Result<Vec<u16>, String> {
        let f = self.get_f32(key)?;
        Ok(f.into_iter().map(f32_to_bf16_bits).collect())
    }

    pub fn upload_f32(&self, ctx: &Arc<CudaContext>, key: &str) -> Result<GpuBuf, String> {
        let v = self.get_f32(key)?;
        ctx.upload_f32(&v)
    }

    pub fn upload_bf16(&self, ctx: &Arc<CudaContext>, key: &str) -> Result<GpuBuf, String> {
        let v = self.get_bf16_bits(key)?;
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) };
        ctx.upload_bytes(bytes)
    }

    /// Concatenates multiple row-major 2D matrices along `dim=0` (`out_features`) and uploads as BF16.
    pub fn upload_fused_bf16(&self, ctx: &Arc<CudaContext>, keys: &[&str]) -> Result<GpuBuf, String> {
        let mut all = Vec::new();
        for &k in keys {
            all.extend(self.get_bf16_bits(k)?);
        }
        let bytes = unsafe { std::slice::from_raw_parts(all.as_ptr() as *const u8, all.len() * 2) };
        ctx.upload_bytes(bytes)
    }

    /// Concatenates multiple row-major 2D matrices along `dim=0` (`out_features`) and uploads as FP32.
    pub fn upload_fused_f32(&self, ctx: &Arc<CudaContext>, keys: &[&str]) -> Result<GpuBuf, String> {
        let mut all = Vec::new();
        for &k in keys {
            all.extend(self.get_f32(k)?);
        }
        ctx.upload_f32(&all)
    }
}

fn decode_v1_to_f32(dtype: &str, slice: &[u8], numel: usize) -> Result<Vec<f32>, String> {
    match dtype {
        "f32" => Ok(slice.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()),
        "f16" => Ok(slice.chunks_exact(2).map(|c| f16_le_to_f32(c.try_into().unwrap())).collect()),
        "q8_g32" => {
            let n_blocks = numel / 32;
            let sc_bytes = &slice[..n_blocks * 2];
            let q_bytes = &slice[n_blocks * 2..];
            let mut out = Vec::with_capacity(numel);
            for b in 0..n_blocks {
                let sc = f16_le_to_f32([sc_bytes[2 * b], sc_bytes[2 * b + 1]]);
                let qb = &q_bytes[b * 32..(b + 1) * 32];
                for &q in qb {
                    out.push((q as i8 as f32) * sc);
                }
            }
            Ok(out)
        }
        "q6_g32" => {
            let n_blocks = numel / 32;
            let sc_bytes = &slice[..n_blocks * 2];
            let q_bytes = &slice[n_blocks * 2..];
            let mut out = Vec::with_capacity(numel);
            for b in 0..n_blocks {
                let sc = f16_le_to_f32([sc_bytes[2 * b], sc_bytes[2 * b + 1]]);
                let qb = &q_bytes[b * 24..(b + 1) * 24];
                for g in 0..8 {
                    let b0 = qb[3 * g];
                    let b1 = qb[3 * g + 1];
                    let b2 = qb[3 * g + 2];
                    let u0 = (b0 & 0x3F) as i32 - 32;
                    let u1 = (((b0 >> 6) & 0x03) | ((b1 & 0x0F) << 2)) as i32 - 32;
                    let u2 = (((b1 >> 4) & 0x0F) | ((b2 & 0x03) << 4)) as i32 - 32;
                    let u3 = ((b2 >> 2) & 0x3F) as i32 - 32;
                    out.push(u0 as f32 * sc);
                    out.push(u1 as f32 * sc);
                    out.push(u2 as f32 * sc);
                    out.push(u3 as f32 * sc);
                }
            }
            Ok(out)
        }
        other => Err(format!("unsupported V1 tensor dtype {other}")),
    }
}

fn decode_bf_plane(exp: &[u8], sm: &[u8], numel: usize, mant_bits: u32) -> Vec<f32> {
    let mut out = Vec::with_capacity(numel);
    let drop_bits = 7 - mant_bits;
    for idx in 0..numel {
        let e = exp[idx] as u16;
        let sm_val: u16 = match mant_bits {
            7 => sm[idx] as u16,
            5 => {
                let grp = idx >> 2;
                let rem = idx & 3;
                let b0 = sm[grp * 3];
                let b1 = sm[grp * 3 + 1];
                let b2 = sm[grp * 3 + 2];
                match rem {
                    0 => (b0 & 0x3F) as u16,
                    1 => (((b0 >> 6) & 0x03) | ((b1 & 0x0F) << 2)) as u16,
                    2 => (((b1 >> 4) & 0x0F) | ((b2 & 0x03) << 4)) as u16,
                    _ => ((b2 >> 2) & 0x3F) as u16,
                }
            }
            4 => {
                let grp = idx >> 3;
                let rem = idx & 7;
                let base = grp * 5;
                let mut acc = 0u64;
                for i in 0..5 {
                    acc |= (sm[base + i] as u64) << (8 * i);
                }
                ((acc >> (5 * rem)) & 0x1F) as u16
            }
            _ => unreachable!(),
        };
        let sign = (sm_val >> mant_bits) & 1;
        let mant = (sm_val & ((1 << mant_bits) - 1)) << drop_bits;
        let bf_bits = (sign << 15) | (e << 7) | mant;
        out.push(f32::from_bits((bf_bits as u32) << 16));
    }
    out
}
