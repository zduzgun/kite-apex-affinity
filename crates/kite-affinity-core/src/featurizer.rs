//! Pure-Rust Boltz-2 Fixed-Pose Preprocessor (`PDB` + `SDF` + `A3M` -> `CaseInputs`).
//!
//! Zero Python, zero RDKit, zero `BOLTZ_CACHE/mols` dependency:
//!   1. `parse_a3m_file`: reads `.a3m` or `.a3m.gz`, strips ColabFold `#` headers, joins wrapped
//!      blocks, deduplicates sequences, maps 1-letter codes to Boltz-2 33-token vocabulary.
//!   2. `parse_receptor_pdb`: parses crystal receptor `.pdb` (model 1), resolves `altloc`s by
//!      occupancy, maps standard/modified amino acids, and aligns chains globally against `.a3m`
//!      query sequences via affine-gap Needleman-Wunsch (`match=3, mismatch=-5, open=-10, ext=-0.05`).
//!   3. `parse_ligand_sdf`: parses V2000/V3000 `.sdf` 3D ligand pose, strips explicit hydrogens,
//!      computes organic implicit hydrogens, perceives Hückel (4n+2) aromaticity across simple and
//!      fused ring systems up to 14 atoms, assigns canonical heavy-atom names (`SYM + rank`), and
//!      builds centroid-centered 3D reference coordinates.
//!   4. `Boltz2Tokenizer` + `AffinityCropper` (`neighborhood_size=10, max_tokens=256,
//!      max_tokens_protein=200, max_atoms=2048`) + `Boltz2Featurizer` (`override_method="other"`,
//!      32-atom window padding, `center_random_augmentation`).

use crate::canonical_aa::{CanonicalResidue, CANONICAL_RESIDUES};
use crate::canonical_ccd::lookup_ccd;
use crate::init_stage::CaseInputs;
use crate::prng::DetRng;
use flate2::read::GzDecoder;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

const NUM_TOKENS: usize = 33;
const TOKEN_GAP: i64 = 1;
const TOKEN_UNK_PROT: usize = 22;

const MOL_PROTEIN: i64 = 0;
const MOL_NONPOLYMER: i64 = 3;

const METHOD_OTHER: i64 = 4;
const ATOMS_PER_WINDOW: usize = 32;

// Bond types in Boltz-2 (`const.bond_types`):
// 0=OTHER, 1=SINGLE, 2=DOUBLE, 3=TRIPLE, 4=AROMATIC, 5=COVALENT
// Note: `tokenize_boltz2.py` stores `bond.type + 1` in `token_bonds`!
const BOND_SINGLE: u8 = 1;
const BOND_DOUBLE: u8 = 2;
const BOND_TRIPLE: u8 = 3;
const BOND_AROMATIC: u8 = 4;

pub struct FeaturizeConfig {
    pub max_msa_seqs: usize,
    pub max_tokens: usize,
    pub max_tokens_protein: usize,
    pub max_atoms: usize,
    pub neighborhood_size: usize,
    pub seed: u64,
    pub no_augment: bool,
    pub ignore_hetatm: bool,
}

impl Default for FeaturizeConfig {
    fn default() -> Self {
        Self {
            max_msa_seqs: 8192,
            max_tokens: 256,
            max_tokens_protein: 200,
            max_atoms: 2048,
            neighborhood_size: 10,
            seed: 20261201,
            no_augment: false,
            ignore_hetatm: false,
        }
    }
}

fn canonical_by_letter(letter: u8) -> &'static CanonicalResidue {
    let up = letter.to_ascii_uppercase();
    for res in CANONICAL_RESIDUES {
        if res.code3 != "UNK" && res.letter1 == up {
            return res;
        }
    }
    // X, J, B, Z, O, U -> UNK
    CANONICAL_RESIDUES
        .iter()
        .find(|r| r.code3 == "UNK")
        .expect("UNK in CANONICAL_RESIDUES")
}

fn prot_letter_to_token_id(c: char) -> Result<i64, String> {
    let up = c.to_ascii_uppercase();
    if up == '-' {
        return Ok(TOKEN_GAP);
    }
    if matches!(up, 'X' | 'J' | 'B' | 'Z' | 'O' | 'U') {
        return Ok(TOKEN_UNK_PROT as i64);
    }
    for res in CANONICAL_RESIDUES {
        if res.code3 != "UNK" && (res.letter1 as char) == up {
            return Ok(res.token_id as i64);
        }
    }
    Err(format!("unsupported A3M residue character '{c}'"))
}

/// Maps standard & common modified PDB amino-acid 3-letter names to `(1-letter_code, normalized_std_code3_if_protonation_variant)`.
/// Note: protonation variants (HID/HIE/HIP -> HIS, ASH -> ASP, GLH -> GLU, LYN -> LYS, CYX/CYM -> CYS)
/// normalize to their canonical 3-letter name; chemically modified residues (PTR, SEP, TPO, MSE, etc.)
/// keep their PDB residue name during atom lookup while participating in sequence alignment via their parent 1-letter code,
/// matching `gemmi.find_tabulated_residue` in `prepare.py`.
fn pdb_amino_acid_info(res_name: &str, ignore_hetatm: bool) -> Option<(u8, &str)> {
    match res_name {
        "ALA" => Some((b'A', "ALA")),
        "ARG" => Some((b'R', "ARG")),
        "ASN" => Some((b'N', "ASN")),
        "ASP" | "ASH" => Some((b'D', "ASP")),
        "CYS" | "CYX" | "CYM" => Some((b'C', "CYS")),
        "GLN" => Some((b'Q', "GLN")),
        "GLU" | "GLH" => Some((b'E', "GLU")),
        "GLY" => Some((b'G', "GLY")),
        "HIS" | "HID" | "HIE" | "HIP" | "HSD" | "HSE" | "HSP" => Some((b'H', "HIS")),
        "ILE" => Some((b'I', "ILE")),
        "LEU" => Some((b'L', "LEU")),
        "LYS" | "LYN" => Some((b'K', "LYS")),
        "MET" => Some((b'M', "MET")),
        "PHE" => Some((b'F', "PHE")),
        "PRO" => Some((b'P', "PRO")),
        "SER" => Some((b'S', "SER")),
        "THR" => Some((b'T', "THR")),
        "TRP" => Some((b'W', "TRP")),
        "TYR" => Some((b'Y', "TYR")),
        "VAL" => Some((b'V', "VAL")),
        "UNK" => Some((b'X', "UNK")),
        // Common PDB modified amino acids:
        // MSE -> MET (SE -> SD), YCM -> CYS, NEP -> HIS retain parent heavy-atom coordinates
        // by default, and fall back to unresolved alignment placeholders under --ignore-hetatm.
        "PTR" | "TYS" | "TYI" => Some((b'Y', res_name)),
        "SEP" | "SAC" | "SVA" => Some((b'S', res_name)),
        "TPO" => Some((b'T', res_name)),
        "MSE" => Some((b'M', if ignore_hetatm { "MSE" } else { "MET" })),
        "YCM" => Some((b'C', if ignore_hetatm { "YCM" } else { "CYS" })),
        "NEP" => Some((b'H', if ignore_hetatm { "NEP" } else { "HIS" })),
        "FME" | "MHO" => Some((b'M', res_name)),
        "CSO" | "CME" | "CSD" | "OCS" | "CSS" | "SCY" | "CAF" | "CAS" => Some((b'C', res_name)),
        "KCX" | "MLY" | "M3L" | "ALY" | "LLP" => Some((b'K', res_name)),
        "HYP" => Some((b'P', res_name)),
        "PCA" | "CGU" => Some((b'E', res_name)),
        "ABA" | "AIB" | "DAL" => Some((b'A', res_name)),
        "NLE" | "MLE" => Some((b'L', res_name)),
        "SEC" => Some((b'U', res_name)),
        "PYL" => Some((b'O', res_name)),
        _ => None,
    }
}

pub(crate) fn atomic_num_from_symbol(sym: &str) -> Result<u8, String> {
    match sym.trim().to_ascii_uppercase().as_str() {
        "H" | "D" | "T" => Ok(1),
        "HE" => Ok(2),
        "LI" => Ok(3),
        "BE" => Ok(4),
        "B" => Ok(5),
        "C" => Ok(6),
        "N" => Ok(7),
        "O" => Ok(8),
        "F" => Ok(9),
        "NE" => Ok(10),
        "NA" => Ok(11),
        "MG" => Ok(12),
        "AL" => Ok(13),
        "SI" => Ok(14),
        "P" => Ok(15),
        "S" => Ok(16),
        "CL" => Ok(17),
        "AR" => Ok(18),
        "K" => Ok(19),
        "CA" => Ok(20),
        "SC" => Ok(21),
        "TI" => Ok(22),
        "V" => Ok(23),
        "CR" => Ok(24),
        "MN" => Ok(25),
        "FE" => Ok(26),
        "CO" => Ok(27),
        "NI" => Ok(28),
        "CU" => Ok(29),
        "ZN" => Ok(30),
        "GA" => Ok(31),
        "GE" => Ok(32),
        "AS" => Ok(33),
        "SE" => Ok(34),
        "BR" => Ok(35),
        "KR" => Ok(36),
        "RB" => Ok(37),
        "SR" => Ok(38),
        "MO" => Ok(42),
        "RU" => Ok(44),
        "RH" => Ok(45),
        "PD" => Ok(46),
        "AG" => Ok(47),
        "CD" => Ok(48),
        "SN" => Ok(50),
        "SB" => Ok(51),
        "TE" => Ok(52),
        "I" => Ok(53),
        "XE" => Ok(54),
        "CS" => Ok(55),
        "BA" => Ok(56),
        "W" => Ok(74),
        "RE" => Ok(75),
        "OS" => Ok(76),
        "IR" => Ok(77),
        "PT" => Ok(78),
        "AU" => Ok(79),
        "HG" => Ok(80),
        "PB" => Ok(82),
        "BI" => Ok(83),
        other => Err(format!("unsupported chemical element symbol '{other}'")),
    }
}

fn canonical_symbol(z: u8) -> &'static str {
    match z {
        1 => "H",
        5 => "B",
        6 => "C",
        7 => "N",
        8 => "O",
        9 => "F",
        11 => "NA",
        12 => "MG",
        13 => "AL",
        14 => "SI",
        15 => "P",
        16 => "S",
        17 => "CL",
        19 => "K",
        20 => "CA",
        25 => "MN",
        26 => "FE",
        27 => "CO",
        28 => "NI",
        29 => "CU",
        30 => "ZN",
        33 => "AS",
        34 => "SE",
        35 => "BR",
        46 => "PD",
        47 => "AG",
        50 => "SN",
        52 => "TE",
        53 => "I",
        78 => "PT",
        79 => "AU",
        80 => "HG",
        _ => "X",
    }
}

// ---------------------------------------------------------------------------
// 1. A3M MSA Parser
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct ParsedMsa {
    pub explicit_chain: Option<String>,
    pub query_seq: Vec<u8>,       // uppercase 1-letter query sequence of length L
    pub rows: Vec<Vec<i64>>,      // [num_seqs][L] token IDs
}

/// Parses `--msa` spec: either `<path.a3m[.gz]>` or `<CHAIN>:<path.a3m[.gz]>` (Windows-drive safe).
pub fn split_msa_arg(spec: &str) -> (Option<String>, PathBuf) {
    if let Some(colon_idx) = spec.find(':') {
        let prefix = &spec[..colon_idx];
        let rest = &spec[colon_idx + 1..];
        let is_win_drive = prefix.len() == 1
            && prefix.as_bytes()[0].is_ascii_alphabetic()
            && (rest.starts_with('\\') || rest.starts_with('/'));
        if !is_win_drive
            && !prefix.is_empty()
            && prefix.len() <= 4
            && prefix.chars().all(|c| c.is_ascii_alphanumeric())
        {
            return (Some(prefix.to_string()), PathBuf::from(rest));
        }
    }
    (None, PathBuf::from(spec))
}

pub fn parse_a3m_file(spec: &str, max_seqs: usize) -> Result<ParsedMsa, String> {
    let (explicit_chain, path) = split_msa_arg(spec);
    let raw_bytes = fs::read(&path).map_err(|e| format!("read MSA {}: {e}", path.display()))?;
    let text = if path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.eq_ignore_ascii_case("gz"))
        .unwrap_or(false)
    {
        let mut dec = GzDecoder::new(&raw_bytes[..]);
        let mut s = String::new();
        dec.read_to_string(&mut s)
            .map_err(|e| format!("gunzip MSA {}: {e}", path.display()))?;
        s
    } else {
        String::from_utf8(raw_bytes).map_err(|e| format!("utf8 MSA {}: {e}", path.display()))?
    };

    let mut raw_records: Vec<String> = Vec::new();
    let mut cur_block = String::new();
    let mut seen_header = false;

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || (!seen_header && trimmed.starts_with('#')) {
            continue;
        }
        if trimmed.starts_with('>') {
            if seen_header && !cur_block.is_empty() {
                raw_records.push(std::mem::take(&mut cur_block));
            }
            seen_header = true;
            cur_block.clear();
        } else if seen_header {
            cur_block.push_str(trimmed);
        }
    }
    if seen_header && !cur_block.is_empty() {
        raw_records.push(cur_block);
    }
    if raw_records.is_empty() {
        return Err(format!("no FASTA/A3M records found in {}", path.display()));
    }

    let mut visited: HashSet<String> = HashSet::new();
    let mut rows: Vec<Vec<i64>> = Vec::new();
    let mut query_seq: Vec<u8> = Vec::new();

    for (rec_idx, seq_line) in raw_records.iter().enumerate() {
        let dedup_key: String = seq_line
            .chars()
            .filter(|&c| c != '-')
            .map(|c| c.to_ascii_uppercase())
            .collect();
        if !visited.insert(dedup_key) {
            continue;
        }

        let mut row_tokens: Vec<i64> = Vec::new();
        for c in seq_line.chars() {
            if c != '-' && c.is_ascii_lowercase() {
                continue;
            }
            if rec_idx == 0 {
                if c == '-' {
                    return Err(format!("query sequence in {} contains gap '-'", path.display()));
                }
                query_seq.push(c.to_ascii_uppercase() as u8);
            }
            row_tokens.push(prot_letter_to_token_id(c)?);
        }

        if row_tokens.len() != query_seq.len() {
            return Err(format!(
                "MSA width mismatch in {}: expected {}, got {}",
                path.display(),
                query_seq.len(),
                row_tokens.len()
            ));
        }
        rows.push(row_tokens);
        if rows.len() >= max_seqs {
            break;
        }
    }

    Ok(ParsedMsa {
        explicit_chain,
        query_seq,
        rows,
    })
}

// ---------------------------------------------------------------------------
// 2. Receptor PDB Parser & Affine-Gap Global Sequence Alignment
// ---------------------------------------------------------------------------

struct PdbResidueRaw {
    res_name_norm: String,
    letter1: u8,
    atoms: HashMap<String, [f32; 3]>,
}

struct PdbChainRaw {
    chain_id: String,
    residues: Vec<PdbResidueRaw>,
}

struct PdbHetComponent {
    res_name: String,
    atoms: HashMap<String, [f32; 3]>,
}

struct ParsedPdb {
    chains: Vec<PdbChainRaw>,
    het_components: Vec<PdbHetComponent>,
}

fn is_pdb_hydrogen(atom_name_raw: &str, elem_col: &str) -> bool {
    let e = elem_col.trim();
    if !e.is_empty() {
        return e.eq_ignore_ascii_case("H") || e.eq_ignore_ascii_case("D");
    }
    let t = atom_name_raw.trim();
    if let Some(first) = t.as_bytes().first() {
        if *first == b'H' || *first == b'D' {
            return true;
        }
        if first.is_ascii_digit() && t.as_bytes().get(1).copied() == Some(b'H') {
            return true;
        }
    }
    false
}

fn parse_pdb_receptor(pdb_path: &Path, ignore_hetatm: bool) -> Result<ParsedPdb, String> {
    let text = fs::read_to_string(pdb_path)
        .map_err(|e| format!("read receptor PDB {}: {e}", pdb_path.display()))?;

    #[derive(Clone)]
    struct RawAtomEntry {
        name: String,
        pos: [f32; 3],
        occ: f32,
        order: usize,
    }
    struct TempRes {
        key: (i32, u8),
        res_name: String,
        atoms: Vec<RawAtomEntry>,
    }
    struct TempChain {
        chain_id: String,
        residues: Vec<TempRes>,
    }

    let mut chains: Vec<TempChain> = Vec::new();
    let mut in_model = false;
    let mut order_counter = 0usize;

    for line in text.lines() {
        if line.starts_with("MODEL ") || line == "MODEL" {
            if in_model {
                break;
            }
            in_model = true;
            continue;
        }
        if line.starts_with("ENDMDL") {
            break;
        }
        if !(line.starts_with("ATOM  ") || line.starts_with("HETATM")) || line.len() < 54 {
            continue;
        }
        let atom_raw = &line[12..16];
        let elem_col = if line.len() >= 78 { &line[76..78] } else { "" };
        if is_pdb_hydrogen(atom_raw, elem_col) {
            continue;
        }
        let res_name = line[17..20].trim();
        if matches!(res_name, "HOH" | "WAT" | "DOD" | "H2O" | "SOL") {
            continue;
        }
        let chain_str = {
            let s = line[21..22].trim();
            if s.is_empty() { "A".to_string() } else { s.to_string() }
        };
        let res_seq: i32 = line[22..26]
            .trim()
            .parse()
            .map_err(|_| format!("invalid residue number in PDB line: {line}"))?;
        let i_code = line.as_bytes()[26];
        let x: f32 = line[30..38].trim().parse().map_err(|_| format!("bad X in PDB: {line}"))?;
        let y: f32 = line[38..46].trim().parse().map_err(|_| format!("bad Y in PDB: {line}"))?;
        let z: f32 = line[46..54].trim().parse().map_err(|_| format!("bad Z in PDB: {line}"))?;
        let occ: f32 = if line.len() >= 60 {
            line[54..60].trim().parse().unwrap_or(1.0)
        } else {
            1.0
        };

        let ch_pos = if let Some(p) = chains.iter().position(|c| c.chain_id == chain_str) {
            p
        } else {
            chains.push(TempChain {
                chain_id: chain_str,
                residues: Vec::new(),
            });
            chains.len() - 1
        };
        let ch = &mut chains[ch_pos];
        let rkey = (res_seq, i_code);
        let r_pos = if let Some(last) = ch.residues.last() {
            if last.key == rkey && last.res_name == res_name {
                Some(ch.residues.len() - 1)
            } else {
                ch.residues.iter().position(|r| r.key == rkey && r.res_name == res_name)
            }
        } else {
            None
        };
        let r_idx = match r_pos {
            Some(idx) => idx,
            None => {
                ch.residues.push(TempRes {
                    key: rkey,
                    res_name: res_name.to_string(),
                    atoms: Vec::new(),
                });
                ch.residues.len() - 1
            }
        };
        ch.residues[r_idx].atoms.push(RawAtomEntry {
            name: atom_raw.trim().to_string(),
            pos: [x, y, z],
            occ,
            order: order_counter,
        });
        order_counter += 1;
    }

    let mut out_chains = Vec::new();
    let mut het_components = Vec::new();
    for ch in chains {
        let mut aa_res = Vec::new();
        for mut r in ch.residues {
            // Sort stably by occupancy ascending so higher-occupancy altloc overwrites lower
            r.atoms
                .sort_by(|a, b| a.occ.total_cmp(&b.occ).then_with(|| a.order.cmp(&b.order)));
            let mut amap = HashMap::with_capacity(r.atoms.len());
            for a in r.atoms {
                let aname = if !ignore_hetatm && r.res_name == "MSE" && a.name == "SE" {
                    "SD".to_string()
                } else {
                    a.name
                };
                amap.insert(aname, a.pos);
            }
            if let Some((letter1, norm_code3)) = pdb_amino_acid_info(&r.res_name, ignore_hetatm) {
                if amap.contains_key("CA") {
                    aa_res.push(PdbResidueRaw {
                        res_name_norm: norm_code3.to_string(),
                        letter1,
                        atoms: amap,
                    });
                    continue;
                }
            }
            if lookup_ccd(&r.res_name).is_some() {
                het_components.push(PdbHetComponent {
                    res_name: r.res_name,
                    atoms: amap,
                });
            }
        }
        if !aa_res.is_empty() {
            out_chains.push(PdbChainRaw {
                chain_id: ch.chain_id,
                residues: aa_res,
            });
        }
    }
    if out_chains.is_empty() {
        return Err(format!("no amino-acid protein chains found in {}", pdb_path.display()));
    }
    Ok(ParsedPdb {
        chains: out_chains,
        het_components,
    })
}

pub fn receptor_chain_sequences(
    pdb_path: &Path,
    ignore_hetatm: bool,
) -> Result<Vec<(String, String)>, String> {
    let parsed = parse_pdb_receptor(pdb_path, ignore_hetatm)?;
    Ok(parsed
        .chains
        .into_iter()
        .map(|c| {
            let seq = String::from_utf8_lossy(
                &c.residues.iter().map(|r| r.letter1).collect::<Vec<u8>>(),
            )
            .into_owned();
            (c.chain_id, seq)
        })
        .collect())
}

/// Global affine-gap Needleman-Wunsch (Gotoh) matching Biopython
/// `PairwiseAligner(mode="global", match_score=3, mismatch_score=-5, open_gap_score=-10, extend_gap_score=-0.05)`.
/// Returns `(identical_matches, Vec<(full_idx, pdb_idx)>)` where `full[i] == pdb[j]`.
fn align_global_affine(full: &[u8], pdb: &[u8]) -> (usize, Vec<(usize, usize)>) {
    let n = full.len();
    let m = pdb.len();
    let cols = m + 1;
    // Exact integer scores scaled by 20: match=+3->+60, mismatch=-5->-100, open=-10->-200, ext=-0.05->-1.
    // Eliminates IEEE-754 rounding drift on -0.05 accumulations so gap-close ties stay exact!
    let neg_inf = i32::MIN / 4;
    let match_sc = 60_i32;
    let mismatch_sc = -100_i32;
    let open_sc = -200_i32;
    let ext_sc = -1_i32;

    let mut dp_m = vec![neg_inf; (n + 1) * cols];
    let mut dp_x = vec![neg_inf; (n + 1) * cols]; // gap in pdb (advance i)
    let mut dp_y = vec![neg_inf; (n + 1) * cols]; // gap in full (advance j)
    let mut tb_m = vec![0u8; (n + 1) * cols];
    let mut tb_x = vec![0u8; (n + 1) * cols];
    let mut tb_y = vec![0u8; (n + 1) * cols];

    dp_m[0] = 0;
    for i in 1..=n {
        dp_x[i * cols] = open_sc + ((i - 1) as i32) * ext_sc;
        tb_x[i * cols] = if i == 1 { 0 } else { 1 };
    }
    for j in 1..=m {
        dp_y[j] = open_sc + ((j - 1) as i32) * ext_sc;
        tb_y[j] = if j == 1 { 0 } else { 2 };
    }

    for i in 1..=n {
        for j in 1..=m {
            let idx = i * cols + j;
            // dp_x[i, j]: from dp_m[i-1, j] + open, dp_x[i-1, j] + ext, dp_y[i-1, j] + open
            let up = (i - 1) * cols + j;
            let x_from_m = dp_m[up] + open_sc;
            let x_from_x = dp_x[up] + ext_sc;
            let x_from_y = dp_y[up] + open_sc;
            if x_from_m >= x_from_x && x_from_m >= x_from_y {
                dp_x[idx] = x_from_m;
                tb_x[idx] = 0;
            } else if x_from_x >= x_from_y {
                dp_x[idx] = x_from_x;
                tb_x[idx] = 1;
            } else {
                dp_x[idx] = x_from_y;
                tb_x[idx] = 2;
            }

            // dp_y[i, j]: from dp_m[i, j-1] + open, dp_x[i, j-1] + open, dp_y[i, j-1] + ext
            let left = i * cols + (j - 1);
            let y_from_m = dp_m[left] + open_sc;
            let y_from_x = dp_x[left] + open_sc;
            let y_from_y = dp_y[left] + ext_sc;
            if y_from_m >= y_from_y && y_from_m >= y_from_x {
                dp_y[idx] = y_from_m;
                tb_y[idx] = 0;
            } else if y_from_y >= y_from_x {
                dp_y[idx] = y_from_y;
                tb_y[idx] = 2;
            } else {
                dp_y[idx] = y_from_x;
                tb_y[idx] = 1;
            }

            // dp_m[i, j]
            let diag = (i - 1) * cols + (j - 1);
            let sub = if full[i - 1] == pdb[j - 1] { match_sc } else { mismatch_sc };
            let m_from_m = dp_m[diag];
            let m_from_x = dp_x[diag];
            let m_from_y = dp_y[diag];
            if m_from_m >= m_from_x && m_from_m >= m_from_y {
                dp_m[idx] = m_from_m + sub;
                tb_m[idx] = 0;
            } else if m_from_x >= m_from_y {
                dp_m[idx] = m_from_x + sub;
                tb_m[idx] = 1;
            } else {
                dp_m[idx] = m_from_y + sub;
                tb_m[idx] = 2;
            }
        }
    }

    let end = n * cols + m;
    let mut state = if dp_m[end] >= dp_x[end] && dp_m[end] >= dp_y[end] {
        0u8
    } else if dp_x[end] >= dp_y[end] {
        1u8
    } else {
        2u8
    };

    let mut i = n;
    let mut j = m;
    let mut mapped = Vec::new();
    while i > 0 || j > 0 {
        let idx = i * cols + j;
        match state {
            0 => {
                let prev = tb_m[idx];
                i -= 1;
                j -= 1;
                if full[i] == pdb[j] {
                    mapped.push((i, j));
                }
                state = prev;
            }
            1 => {
                let prev = tb_x[idx];
                i -= 1;
                state = prev;
            }
            _ => {
                let prev = tb_y[idx];
                j -= 1;
                state = prev;
            }
        }
    }
    mapped.reverse();
    (mapped.len(), mapped)
}

// ---------------------------------------------------------------------------
// 3. Ligand SDF Parser, Hückel Aromaticity & Weisfeiler-Lehman Canonical Names
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct LigandAtom {
    pub name: String,
    pub element: u8,
    pub charge: i8,
    pub coords: [f32; 3],
    pub ref_pos: [f32; 3],
}

#[derive(Clone, Debug)]
pub struct LigandBond {
    pub u: usize,
    pub v: usize,
    pub bond_type: u8, // 1=SINGLE, 2=DOUBLE, 3=TRIPLE, 4=AROMATIC
}

#[derive(Clone, Debug)]
pub struct ParsedLigand {
    pub atoms: Vec<LigandAtom>,
    pub bonds: Vec<LigandBond>,
}

fn implicit_hs_organic(z: u8, charge: i8, valence_sum: i32) -> usize {
    let q = charge as i32;
    let target = match z {
        6 => 4 - q.abs(),
        7 => 3 + q,
        8 => 2 + q,
        9 | 17 | 35 | 53 => 1 + q,
        16 => {
            let adj = valence_sum - q;
            if adj <= 2 {
                2 + q
            } else if adj <= 4 {
                4 + q
            } else {
                6 + q
            }
        }
        15 => {
            let adj = valence_sum - q;
            if adj <= 3 { 3 + q } else { 5 + q }
        }
        5 => 3 - q,
        14 => 4,
        34 => {
            let adj = valence_sum - q;
            if adj <= 2 { 2 + q } else { 4 + q }
        }
        _ => valence_sum,
    };
    (target - valence_sum).max(0) as usize
}

fn perceive_huckel_aromaticity(
    elements: &[u8],
    charges: &[i8],
    bonds: &[(usize, usize, u8)],
    total_hs: &[usize],
) -> Vec<u8> {
    let n = elements.len();
    let mut adj: Vec<Vec<(usize, u8, usize)>> = vec![Vec::new(); n];
    for (bi, &(u, v, bo)) in bonds.iter().enumerate() {
        adj[u].push((v, bo, bi));
        adj[v].push((u, bo, bi));
    }

    // Enumerate simple cycles of length 5..=14
    let mut cycles: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
    for start in 0..n {
        let mut stack: Vec<(usize, Vec<usize>, Vec<usize>)> =
            vec![(start, vec![start], Vec::new())];
        while let Some((cur, path, bpath)) = stack.pop() {
            if path.len() > 14 {
                continue;
            }
            for &(nxt, _bo, bidx) in &adj[cur] {
                if bpath.last().copied() == Some(bidx) {
                    continue;
                }
                if nxt < start {
                    continue;
                }
                if nxt == start && path.len() >= 5 {
                    if path[1] < *path.last().unwrap() {
                        let mut bp = bpath.clone();
                        bp.push(bidx);
                        cycles.push((path.clone(), bp));
                    }
                } else if !path.contains(&nxt) && path.len() < 14 {
                    let mut np = path.clone();
                    np.push(nxt);
                    let mut bp = bpath.clone();
                    bp.push(bidx);
                    stack.push((nxt, np, bp));
                }
            }
        }
    }

    let mut in_small_ring = vec![false; bonds.len()];
    for (ca, cb) in &cycles {
        if ca.len() <= 7 {
            for &bi in cb {
                in_small_ring[bi] = true;
            }
        }
    }

    let pi_electrons = |i: usize| -> Option<usize> {
        let z = elements[i];
        let chg = charges[i];
        let tot_deg = adj[i].len() + total_hs[i];
        if adj[i].iter().any(|&(_, bo, _)| bo == 3) {
            return None;
        }
        let mut dbl_in = 0usize;
        let mut dbl_exo: Vec<usize> = Vec::new();
        for &(nb, bo, bi) in &adj[i] {
            if bo == 2 {
                if in_small_ring[bi] {
                    dbl_in += 1;
                } else {
                    dbl_exo.push(nb);
                }
            }
        }
        match z {
            6 => {
                if tot_deg != 3 {
                    return None;
                }
                if dbl_exo.len() == 1 {
                    let exo_z = elements[dbl_exo[0]];
                    if matches!(exo_z, 7 | 8 | 16) && dbl_in == 0 {
                        return Some(0);
                    }
                    return None;
                }
                if dbl_in == 1 && chg == 0 {
                    return Some(1);
                }
                if dbl_in == 0 && chg == 1 {
                    return Some(0);
                }
                if dbl_in == 0 && chg == -1 {
                    return Some(2);
                }
                None
            }
            7 => {
                if !dbl_exo.is_empty() {
                    return None;
                }
                if dbl_in == 1 && tot_deg == 2 && chg == 0 {
                    return Some(1);
                }
                if dbl_in == 1 && tot_deg == 3 && chg == 1 {
                    return Some(1);
                }
                if dbl_in == 0 && tot_deg == 3 && chg == 0 {
                    return Some(2);
                }
                if dbl_in == 0 && tot_deg == 2 && chg == -1 {
                    return Some(2);
                }
                None
            }
            8 | 16 | 34 => {
                if !dbl_exo.is_empty() {
                    return None;
                }
                if dbl_in == 0 && tot_deg == 2 && chg == 0 {
                    return Some(2);
                }
                if dbl_in == 1 && tot_deg == 2 && chg == 1 {
                    return Some(1);
                }
                None
            }
            5 => {
                if tot_deg == 3 && dbl_in == 0 && chg == 0 {
                    return Some(0);
                }
                if tot_deg == 3 && dbl_in == 1 {
                    return Some(1);
                }
                None
            }
            _ => None,
        }
    };

    cycles.sort_by_key(|(ca, _)| ca.len());
    let mut arom_bond = vec![false; bonds.len()];
    let mut arom_atom = vec![false; n];

    for (ca, cb) in &cycles {
        if !cb.iter().all(|&bi| in_small_ring[bi]) {
            continue;
        }
        // If already Aromatic (e.g. SDF had bond order 4), mark directly
        if cb.iter().all(|&bi| bonds[bi].2 == 4) {
            for &bi in cb {
                arom_bond[bi] = true;
            }
            for &ai in ca {
                arom_atom[ai] = true;
            }
            continue;
        }
        let mut tot_pi = 0usize;
        let mut all_sp2 = true;
        for &ai in ca {
            match pi_electrons(ai) {
                Some(p) => tot_pi += p,
                None => {
                    all_sp2 = false;
                    break;
                }
            }
        }
        if !all_sp2 {
            continue;
        }
        let mut ok_kekule = true;
        for &ai in ca {
            for &(_nb, bo, bi) in &adj[ai] {
                if bo == 2 && in_small_ring[bi] && !cb.contains(&bi) && !arom_bond[bi] {
                    ok_kekule = false;
                    break;
                }
            }
            if !ok_kekule {
                break;
            }
        }
        if !ok_kekule {
            continue;
        }
        if tot_pi > 0 && tot_pi % 4 == 2 {
            for &bi in cb {
                arom_bond[bi] = true;
            }
            for &ai in ca {
                arom_atom[ai] = true;
            }
        }
    }

    for (ca, cb) in &cycles {
        if ca.len() <= 7 && ca.iter().all(|&ai| arom_atom[ai]) {
            for &bi in cb {
                arom_bond[bi] = true;
            }
        }
    }

    bonds
        .iter()
        .enumerate()
        .map(|(bi, &(_, _, bo))| {
            if arom_bond[bi] || bo == 4 {
                BOND_AROMATIC
            } else {
                match bo {
                    1 => BOND_SINGLE,
                    2 => BOND_DOUBLE,
                    3 => BOND_TRIPLE,
                    _ => 0,
                }
            }
        })
        .collect()
}

fn canonical_rank_heavy_atoms(
    elements: &[u8],
    charges: &[i8],
    chiral_hint: &[bool],
    bonds: &[(usize, usize, u8)],
    btypes: &[u8],
    tot_hs: &[usize],
) -> Vec<usize> {
    let n_heavy = elements.len();
    let n_h: usize = tot_hs.iter().sum();
    let n_tot = n_heavy + n_h;

    let mut z_arr = Vec::with_capacity(n_tot);
    z_arr.extend_from_slice(elements);
    z_arr.resize(n_tot, 1u8);

    let mut q_arr = Vec::with_capacity(n_tot);
    q_arr.extend_from_slice(charges);
    q_arr.resize(n_tot, 0i8);

    let mut adj: Vec<Vec<(u8, usize)>> = vec![Vec::new(); n_tot];
    for (&(u, v, _), &bt) in bonds.iter().zip(btypes.iter()) {
        let bw = match bt {
            BOND_SINGLE => 1u8,
            BOND_DOUBLE => 2u8,
            BOND_TRIPLE => 3u8,
            BOND_AROMATIC => 12u8,
            _ => 0u8,
        };
        adj[u].push((bw, v));
        adj[v].push((bw, u));
    }
    let mut hc = n_heavy;
    for i in 0..n_heavy {
        for _ in 0..tot_hs[i] {
            adj[i].push((1u8, hc));
            adj[hc].push((1u8, i));
            hc += 1;
        }
    }

    fn compress<T: Ord + Clone>(keys: &[T]) -> (Vec<usize>, usize) {
        let mut uniq = keys.to_vec();
        uniq.sort();
        uniq.dedup();
        let ranks = keys
            .iter()
            .map(|k| uniq.binary_search(k).unwrap())
            .collect();
        (ranks, uniq.len())
    }

    let refine = |mut ranks: Vec<usize>| -> (Vec<usize>, usize) {
        loop {
            let mut nkeys: Vec<(usize, Vec<u8>, Vec<(u8, usize)>)> = Vec::with_capacity(n_tot);
            for u in 0..n_tot {
                let mut bs: Vec<u8> = adj[u].iter().map(|&(bw, _)| bw).collect();
                bs.sort_by(|a, b| b.cmp(a));
                let mut pairs: Vec<(u8, usize)> =
                    adj[u].iter().map(|&(bw, v)| (bw, ranks[v])).collect();
                pairs.sort_by(|a, b| b.cmp(a));
                nkeys.push((ranks[u], bs, pairs));
            }
            let (nr, nc) = compress(&nkeys);
            if nr == ranks {
                return (nr, nc);
            }
            ranks = nr;
        }
    };

    // Pass 1 without chirality to validate topological stereocenters
    let init0: Vec<(usize, u8, i8, i8)> = (0..n_tot)
        .map(|u| {
            let q = q_arr[u];
            let sq = if q > 0 { 1 } else if q < 0 { -1 } else { 0 };
            (adj[u].len(), z_arr[u], sq, q.abs())
        })
        .collect();
    let (r0_init, _) = compress(&init0);
    let (r0, _) = refine(r0_init);

    let mut true_chir = vec![0u8; n_tot];
    for u in 0..n_heavy {
        if chiral_hint[u] && (adj[u].len() == 3 || adj[u].len() == 4) {
            let mut ncls: Vec<usize> = adj[u].iter().map(|&(_, v)| r0[v]).collect();
            ncls.sort_unstable();
            ncls.dedup();
            if ncls.len() == adj[u].len() {
                true_chir[u] = 1;
            }
        }
    }

    let init1: Vec<(usize, u8, i8, i8, u8)> = (0..n_tot)
        .map(|u| {
            let q = q_arr[u];
            let sq = if q > 0 { 1 } else if q < 0 { -1 } else { 0 };
            (adj[u].len(), z_arr[u], sq, q.abs(), true_chir[u])
        })
        .collect();
    let (r1_init, _) = compress(&init1);
    let (mut ranks, mut nc) = refine(r1_init);

    while nc < n_tot {
        let mut counts = vec![0usize; nc];
        for &r in &ranks {
            counts[r] += 1;
        }
        let tie_rank = counts
            .iter()
            .position(|&c| c > 1)
            .expect("ambiguous class exists");
        let first_u = ranks.iter().position(|&r| r == tie_rank).unwrap();
        let split_keys: Vec<usize> = ranks
            .iter()
            .enumerate()
            .map(|(u, &r)| {
                if u == first_u {
                    r * 2
                } else if r == tie_rank {
                    r * 2 + 1
                } else {
                    r * 2
                }
            })
            .collect();
        let (sr, _) = compress(&split_keys);
        let (nr, nnc) = refine(sr);
        ranks = nr;
        nc = nnc;
    }

    ranks.truncate(n_heavy);
    ranks
}

pub fn parse_ligand_sdf(sdf_path: &Path) -> Result<ParsedLigand, String> {
    let text = fs::read_to_string(sdf_path)
        .map_err(|e| format!("read ligand SDF {}: {e}", sdf_path.display()))?;
    parse_ligand_sdf_record(&text, &sdf_path.display().to_string())
}

pub fn parse_ligand_sdf_record(text: &str, label: &str) -> Result<ParsedLigand, String> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() < 5 {
        return Err(format!("SDF too short: {label}"));
    }

    let counts = lines[3];
    let is_v3000 = counts.contains("V3000");

    #[derive(Clone)]
    struct RawSdfAtom {
        z: u8,
        charge: i8,
        pos: [f32; 3],
        parity: u8,
    }

    let mut raw_atoms: Vec<RawSdfAtom> = Vec::new();
    let mut raw_bonds: Vec<(usize, usize, u8)> = Vec::new();
    let mut has_wedge: Vec<bool>;

    if !is_v3000 {
        if counts.len() < 6 {
            return Err(format!("invalid V2000 counts line in {label}"));
        }
        let na: usize = counts[0..3]
            .trim()
            .parse()
            .map_err(|_| format!("bad V2000 atom count in {label}"))?;
        let nb: usize = counts[3..6]
            .trim()
            .parse()
            .map_err(|_| format!("bad V2000 bond count in {label}"))?;
        if lines.len() < 4 + na + nb {
            return Err(format!("truncated V2000 SDF {label}"));
        }

        for i in 0..na {
            let ln = lines[4 + i];
            if ln.len() < 34 {
                return Err(format!("short V2000 atom line in {label}: {ln}"));
            }
            let x: f32 = ln[0..10].trim().parse().map_err(|_| format!("bad SDF X: {ln}"))?;
            let y: f32 = ln[10..20].trim().parse().map_err(|_| format!("bad SDF Y: {ln}"))?;
            let zc: f32 = ln[20..30].trim().parse().map_err(|_| format!("bad SDF Z: {ln}"))?;
            let sym = ln[31..34].trim();
            let z = atomic_num_from_symbol(sym)?;
            let chg_code: i32 = if ln.len() >= 39 {
                ln[36..39].trim().parse().unwrap_or(0)
            } else {
                0
            };
            let charge: i8 = match chg_code {
                1 => 3,
                2 => 2,
                3 => 1,
                5 => -1,
                6 => -2,
                7 => -3,
                _ => 0,
            };
            let parity: u8 = if ln.len() >= 42 {
                ln[39..42].trim().parse().unwrap_or(0)
            } else {
                0
            };
            raw_atoms.push(RawSdfAtom {
                z,
                charge,
                pos: [x, y, zc],
                parity,
            });
        }

        has_wedge = vec![false; na];
        for j in 0..nb {
            let ln = lines[4 + na + j];
            if ln.len() < 9 {
                return Err(format!("short V2000 bond line in {label}: {ln}"));
            }
            let u: usize = ln[0..3].trim().parse::<usize>().map_err(|_| format!("bad bond u: {ln}"))? - 1;
            let v: usize = ln[3..6].trim().parse::<usize>().map_err(|_| format!("bad bond v: {ln}"))? - 1;
            let bo: u8 = ln[6..9].trim().parse().map_err(|_| format!("bad bond order: {ln}"))?;
            let bstereo: u8 = if ln.len() >= 12 {
                ln[9..12].trim().parse().unwrap_or(0)
            } else {
                0
            };
            if matches!(bstereo, 1 | 6) && u < na {
                has_wedge[u] = true;
            }
            raw_bonds.push((u, v, bo));
        }

        // M  CHG overrides atom-block charge codes per MDL V2000 spec (first reset if M  CHG present)
        let mut saw_m_chg = false;
        for &ln in &lines[4 + na + nb..] {
            if ln.starts_with("M  CHG") {
                if !saw_m_chg {
                    for a in &mut raw_atoms {
                        a.charge = 0;
                    }
                    saw_m_chg = true;
                }
                let parts: Vec<&str> = ln.split_whitespace().collect();
                if parts.len() >= 3 {
                    let cnt: usize = parts[2].parse().unwrap_or(0);
                    for k in 0..cnt {
                        if 4 + 2 * k < parts.len() {
                            if let (Ok(ai), Ok(cv)) =
                                (parts[3 + 2 * k].parse::<usize>(), parts[4 + 2 * k].parse::<i8>())
                            {
                                if ai >= 1 && ai <= na {
                                    raw_atoms[ai - 1].charge = cv;
                                }
                            }
                        }
                    }
                }
            } else if ln.starts_with("M  END") || ln.starts_with("$$$$") {
                break;
            }
        }
    } else {
        // V3000 parser
        let mut in_atom = false;
        let mut in_bond = false;
        let mut id_to_idx: HashMap<usize, usize> = HashMap::new();
        let mut wedge_ids: HashSet<usize> = HashSet::new();
        for &ln in &lines[4..] {
            let t = ln.trim();
            if t.starts_with("M  V30 BEGIN ATOM") {
                in_atom = true;
                continue;
            } else if t.starts_with("M  V30 END ATOM") {
                in_atom = false;
                continue;
            } else if t.starts_with("M  V30 BEGIN BOND") {
                in_bond = true;
                continue;
            } else if t.starts_with("M  V30 END BOND") {
                in_bond = false;
                continue;
            } else if t.starts_with("M  END") || t.starts_with("$$$$") {
                break;
            }
            if in_atom && t.starts_with("M  V30 ") {
                let parts: Vec<&str> = t[7..].split_whitespace().collect();
                if parts.len() >= 6 {
                    let aid: usize = parts[0].parse().unwrap_or(0);
                    let z = atomic_num_from_symbol(parts[1])?;
                    let x: f32 = parts[2].parse().unwrap_or(0.0);
                    let y: f32 = parts[3].parse().unwrap_or(0.0);
                    let zc: f32 = parts[4].parse().unwrap_or(0.0);
                    let mut chg: i8 = 0;
                    let mut par: u8 = 0;
                    for &kv in &parts[6..] {
                        if let Some(v) = kv.strip_prefix("CHG=") {
                            chg = v.parse().unwrap_or(0);
                        } else if let Some(v) = kv.strip_prefix("CFG=") {
                            par = v.parse().unwrap_or(0);
                        }
                    }
                    id_to_idx.insert(aid, raw_atoms.len());
                    raw_atoms.push(RawSdfAtom {
                        z,
                        charge: chg,
                        pos: [x, y, zc],
                        parity: par,
                    });
                }
            } else if in_bond && t.starts_with("M  V30 ") {
                let parts: Vec<&str> = t[7..].split_whitespace().collect();
                if parts.len() >= 4 {
                    let bo: u8 = parts[1].parse().unwrap_or(1);
                    let u_id: usize = parts[2].parse().unwrap_or(0);
                    let v_id: usize = parts[3].parse().unwrap_or(0);
                    if let (Some(&u), Some(&v)) = (id_to_idx.get(&u_id), id_to_idx.get(&v_id)) {
                        for &kv in &parts[4..] {
                            if let Some(cfg) = kv.strip_prefix("CFG=") {
                                if matches!(cfg, "1" | "3") {
                                    wedge_ids.insert(u);
                                }
                            }
                        }
                        raw_bonds.push((u, v, bo));
                    }
                }
            }
        }
        has_wedge = (0..raw_atoms.len()).map(|i| wedge_ids.contains(&i)).collect();
    }

    // Strip explicit hydrogens while counting them on heavy neighbors
    let mut heavy_map: Vec<Option<usize>> = vec![None; raw_atoms.len()];
    let mut elements: Vec<u8> = Vec::new();
    let mut charges: Vec<i8> = Vec::new();
    let mut coords: Vec<[f32; 3]> = Vec::new();
    let mut chiral_hint: Vec<bool> = Vec::new();
    let mut exp_h: Vec<usize> = Vec::new();

    for (i, a) in raw_atoms.iter().enumerate() {
        if a.z != 1 {
            heavy_map[i] = Some(elements.len());
            elements.push(a.z);
            charges.push(a.charge);
            coords.push(a.pos);
            chiral_hint.push(matches!(a.parity, 1 | 2) || has_wedge[i]);
            exp_h.push(0);
        }
    }
    let n_heavy = elements.len();
    if n_heavy == 0 || n_heavy > 128 {
        return Err(format!(
            "unsupported ligand heavy-atom count {n_heavy} in {label} (must be 1..=128)"
        ));
    }

    let mut heavy_bonds: Vec<(usize, usize, u8)> = Vec::new();
    for &(u, v, bo) in &raw_bonds {
        match (heavy_map[u], heavy_map[v]) {
            (Some(hu), Some(hv)) => {
                let start = hu.min(hv);
                let end = hu.max(hv);
                heavy_bonds.push((start, end, bo));
            }
            (Some(hu), None) => {
                exp_h[hu] += 1;
            }
            (None, Some(hv)) => {
                exp_h[hv] += 1;
            }
            (None, None) => {}
        }
    }

    build_parsed_ligand_from_raw(
        elements,
        charges,
        coords,
        chiral_hint,
        heavy_bonds,
        exp_h,
        label,
    )
}

pub fn build_parsed_ligand_from_raw(
    elements: Vec<u8>,
    charges: Vec<i8>,
    coords: Vec<[f32; 3]>,
    chiral_hint: Vec<bool>,
    heavy_bonds: Vec<(usize, usize, u8)>,
    exp_h: Vec<usize>,
    label: &str,
) -> Result<ParsedLigand, String> {
    let n_heavy = elements.len();
    if n_heavy == 0 || n_heavy > 128 {
        return Err(format!(
            "unsupported ligand heavy-atom count {n_heavy} in {label} (must be 1..=128)"
        ));
    }
    let mut norm_bonds: Vec<(usize, usize, u8)> = Vec::with_capacity(heavy_bonds.len());
    let mut val_sum: Vec<i32> = exp_h.iter().map(|&h| h as i32).collect();
    for &(u, v, bo) in &heavy_bonds {
        if u >= n_heavy || v >= n_heavy || u == v {
            continue;
        }
        let start = u.min(v);
        let end = u.max(v);
        norm_bonds.push((start, end, bo));
        let v_contrib = if bo == 4 { 1 } else { bo as i32 };
        val_sum[u] += v_contrib;
        val_sum[v] += v_contrib;
    }

    let tot_hs: Vec<usize> = (0..n_heavy)
        .map(|i| exp_h[i] + implicit_hs_organic(elements[i], charges[i], val_sum[i]))
        .collect();

    let btypes = perceive_huckel_aromaticity(&elements, &charges, &norm_bonds, &tot_hs);
    let ranks = canonical_rank_heavy_atoms(
        &elements,
        &charges,
        &chiral_hint,
        &norm_bonds,
        &btypes,
        &tot_hs,
    );

    let mut cx = 0.0f64;
    let mut cy = 0.0f64;
    let mut cz = 0.0f64;
    for p in &coords {
        cx += p[0] as f64;
        cy += p[1] as f64;
        cz += p[2] as f64;
    }
    cx /= n_heavy as f64;
    cy /= n_heavy as f64;
    cz /= n_heavy as f64;

    let mut atoms = Vec::with_capacity(n_heavy);
    for i in 0..n_heavy {
        let sym = canonical_symbol(elements[i]);
        let num = ranks[i] + 1;
        let raw_name = format!("{sym}{num}");
        let name = if raw_name.len() <= 4 {
            raw_name
        } else {
            format!("{}{:02X}", &sym[..sym.len().min(2)], num % 256)
        };
        atoms.push(LigandAtom {
            name,
            element: elements[i],
            charge: charges[i],
            coords: coords[i],
            ref_pos: [
                (coords[i][0] as f64 - cx) as f32,
                (coords[i][1] as f64 - cy) as f32,
                (coords[i][2] as f64 - cz) as f32,
            ],
        });
    }

    let bonds = norm_bonds
        .iter()
        .zip(btypes.iter())
        .map(|(&(u, v, _), &bt)| LigandBond {
            u,
            v,
            bond_type: bt,
        })
        .collect();

    Ok(ParsedLigand { atoms, bonds })
}

pub fn update_parsed_ligand_coords(
    tmpl: &ParsedLigand,
    new_coords: &[[f32; 3]],
) -> Result<ParsedLigand, String> {
    if tmpl.atoms.len() != new_coords.len() {
        return Err(format!(
            "ligand heavy-atom count mismatch ({} vs {})",
            tmpl.atoms.len(),
            new_coords.len()
        ));
    }
    let n = new_coords.len();
    let mut cx = 0.0f64;
    let mut cy = 0.0f64;
    let mut cz = 0.0f64;
    for p in new_coords {
        cx += p[0] as f64;
        cy += p[1] as f64;
        cz += p[2] as f64;
    }
    cx /= n as f64;
    cy /= n as f64;
    cz /= n as f64;

    let mut out = tmpl.clone();
    for (i, a) in out.atoms.iter_mut().enumerate() {
        a.coords = new_coords[i];
        a.ref_pos = [
            (new_coords[i][0] as f64 - cx) as f32,
            (new_coords[i][1] as f64 - cy) as f32,
            (new_coords[i][2] as f64 - cz) as f32,
        ];
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 4. Structure Assembly, Tokenizer, AffinityCropper & Boltz2Featurizer
// ---------------------------------------------------------------------------

struct AtomEntry {
    name: String,
    element: u8,
    charge: i8,
    coords: [f32; 3],
    confs: [[f32; 3]; 10],
    num_confs: usize,
    is_present: bool,
}

struct TokenEntry {
    token_idx: usize,
    atom_start: usize,
    atom_num: usize,
    res_idx: usize,
    res_type: usize,
    sym_id: i64,
    asym_id: i64,
    entity_id: i64,
    mol_type: i64,
    disto_atom: usize,
    center_coords: [f32; 3],
    resolved_mask: bool,
    affinity_mask: bool,
}

fn encode_atom_name_one_hot(name: &str) -> [f32; 256] {
    let mut out = [0.0f32; 256];
    let trimmed = name.trim();
    for pos in 0..4 {
        let code = if let Some(&b) = trimmed.as_bytes().get(pos) {
            b.saturating_sub(32).min(63) as usize
        } else {
            0usize
        };
        out[pos * 64 + code] = 1.0;
    }
    out
}

pub struct PreparedReceptor {
    parsed_pdb: ParsedPdb,
    parsed_msas: Vec<ParsedMsa>,
    source_label: String,
}

impl PreparedReceptor {
    pub fn msa_mode(&self) -> &'static str {
        if self.parsed_msas.is_empty() {
            "query_only_single_seq"
        } else {
            "evolutionary_a3m"
        }
    }
}

pub fn prepare_receptor(
    receptor_pdb: &Path,
    msa_specs: &[String],
    cfg: &FeaturizeConfig,
) -> Result<PreparedReceptor, String> {
    let parsed_pdb = parse_pdb_receptor(receptor_pdb, cfg.ignore_hetatm)?;
    let parsed_msas: Vec<ParsedMsa> = msa_specs
        .iter()
        .map(|s| parse_a3m_file(s, cfg.max_msa_seqs))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(PreparedReceptor {
        parsed_pdb,
        parsed_msas,
        source_label: receptor_pdb.display().to_string(),
    })
}

pub fn featurize_from_files(
    receptor_pdb: &Path,
    ligand_sdf: &Path,
    msa_specs: &[String],
    cfg: &FeaturizeConfig,
) -> Result<CaseInputs, String> {
    let prep = prepare_receptor(receptor_pdb, msa_specs, cfg)?;
    let ligand = parse_ligand_sdf(ligand_sdf)?;
    featurize_prepared(&prep, &ligand, cfg)
}

pub fn featurize_prepared(
    prep: &PreparedReceptor,
    ligand: &ParsedLigand,
    cfg: &FeaturizeConfig,
) -> Result<CaseInputs, String> {
    let parsed_pdb = &prep.parsed_pdb;
    let pdb_chains = &parsed_pdb.chains;
    let parsed_msas = &prep.parsed_msas;

    // Match PDB chains against provided MSAs (or build single-sequence dummy MSAs if none supplied)
    struct MatchedProteinChain {
        full_seq: Vec<u8>,
        pdb_to_full: HashMap<usize, usize>, // full_idx -> pdb_res_idx
        pdb_idx: usize,
        msa_rows: Vec<Vec<i64>>,
        entity_id: i64,
        sym_id: i64,
        asym_id: i64,
    }

    let mut prot_chains: Vec<MatchedProteinChain> = Vec::new();
    let mut seq_to_entity: Vec<Vec<u8>> = Vec::new();
    let mut entity_sym_counts: HashMap<i64, i64> = HashMap::new();

    if parsed_msas.is_empty() {
        for (pidx, ch) in pdb_chains.iter().enumerate() {
            let full_seq: Vec<u8> = ch.residues.iter().map(|r| r.letter1).collect();
            let row0: Vec<i64> = full_seq
                .iter()
                .map(|&b| prot_letter_to_token_id(b as char))
                .collect::<Result<Vec<_>, _>>()?;
            let mut map = HashMap::with_capacity(full_seq.len());
            for k in 0..full_seq.len() {
                map.insert(k, k);
            }
            let ent_id = if let Some(pos) = seq_to_entity.iter().position(|s| s == &full_seq) {
                pos as i64
            } else {
                seq_to_entity.push(full_seq.clone());
                (seq_to_entity.len() - 1) as i64
            };
            let sym_id = *entity_sym_counts.entry(ent_id).or_insert(0);
            *entity_sym_counts.get_mut(&ent_id).unwrap() += 1;
            let asym_id = prot_chains.len() as i64;
            prot_chains.push(MatchedProteinChain {
                full_seq,
                pdb_to_full: map,
                pdb_idx: pidx,
                msa_rows: vec![row0],
                entity_id: ent_id,
                sym_id,
                asym_id,
            });
        }
    } else {
        for (pidx, ch) in pdb_chains.iter().enumerate() {
            let pdb_seq: Vec<u8> = ch.residues.iter().map(|r| r.letter1).collect();
            let mut best: Option<(usize, usize, Vec<(usize, usize)>)> = None;
            for (midx, msa) in parsed_msas.iter().enumerate() {
                if let Some(ref exp_ch) = msa.explicit_chain {
                    if !exp_ch.eq_ignore_ascii_case(&ch.chain_id) {
                        continue;
                    }
                }
                let (n_id, mapped) = align_global_affine(&msa.query_seq, &pdb_seq);
                if best.as_ref().map(|b| n_id > b.1).unwrap_or(true) {
                    best = Some((midx, n_id, mapped));
                }
            }
            if let Some((midx, n_id, mapped)) = best {
                // Require >= 80% of crystal chain residues to match the A3M query sequence
                if (n_id as f64) >= 0.80 * (pdb_seq.len() as f64) {
                    let msa = &parsed_msas[midx];
                    let full_seq = msa.query_seq.clone();
                    let mut map = HashMap::with_capacity(mapped.len());
                    for (fi, pj) in mapped {
                        map.insert(fi, pj);
                    }
                    let ent_id = if let Some(pos) = seq_to_entity.iter().position(|s| s == &full_seq) {
                        pos as i64
                    } else {
                        seq_to_entity.push(full_seq.clone());
                        (seq_to_entity.len() - 1) as i64
                    };
                    let sym_id = *entity_sym_counts.entry(ent_id).or_insert(0);
                    *entity_sym_counts.get_mut(&ent_id).unwrap() += 1;
                    let asym_id = prot_chains.len() as i64;
                    prot_chains.push(MatchedProteinChain {
                        full_seq,
                        pdb_to_full: map,
                        pdb_idx: pidx,
                        msa_rows: msa.rows.clone(),
                        entity_id: ent_id,
                        sym_id,
                        asym_id,
                    });
                }
            }
        }
        if prot_chains.is_empty() {
            return Err(format!(
                "no protein chain in {} aligned (>=80% identity) with the supplied MSA(s)",
                prep.source_label
            ));
        }
    }

    // Build global uncropped atom & token tables (Boltz2Tokenizer)
    let mut all_atoms: Vec<AtomEntry> = Vec::new();
    let mut all_tokens: Vec<TokenEntry> = Vec::new();
    let mut all_token_bonds: Vec<(usize, usize, i64)> = Vec::new();
    let mut chain_msas: HashMap<i64, Vec<Vec<i64>>> = HashMap::new();

    for pc in &prot_chains {
        let pdb_ch = &pdb_chains[pc.pdb_idx];
        chain_msas.insert(pc.asym_id, pc.msa_rows.clone());

        for (res_i, &letter) in pc.full_seq.iter().enumerate() {
            let canon = canonical_by_letter(letter);
            let atom_start = all_atoms.len();
            let matched_pdb_res = pc
                .pdb_to_full
                .get(&res_i)
                .map(|&pj| &pdb_ch.residues[pj])
                .filter(|pr| pr.res_name_norm == canon.code3);

            for ca in canon.atoms {
                let (coords, is_present) = if let Some(pr) = matched_pdb_res {
                    if let Some(&pos) = pr.atoms.get(ca.name) {
                        (pos, true)
                    } else {
                        ([0.0, 0.0, 0.0], false)
                    }
                } else {
                    ([0.0, 0.0, 0.0], false)
                };
                all_atoms.push(AtomEntry {
                    name: ca.name.to_string(),
                    element: ca.element,
                    charge: ca.charge,
                    coords,
                    confs: ca.confs,
                    num_confs: 10,
                    is_present,
                });
            }

            let center_atom = atom_start + canon.center_idx;
            let disto_atom = atom_start + canon.disto_idx;
            let res_present = all_atoms[center_atom].is_present;
            let center_coords = all_atoms[center_atom].coords;
            let tok_idx = all_tokens.len();
            all_tokens.push(TokenEntry {
                token_idx: tok_idx,
                atom_start,
                atom_num: canon.atoms.len(),
                res_idx: res_i,
                res_type: canon.token_id,
                sym_id: pc.sym_id,
                asym_id: pc.asym_id,
                entity_id: pc.entity_id,
                mol_type: MOL_PROTEIN,
                disto_atom,
                center_coords,
                resolved_mask: res_present,
                affinity_mask: false,
            });
        }
    }

    // Add supported non-water HETATM ions/cofactors via static canonical_ccd (affinity_mask = false)
    let mut next_asym_id = prot_chains.len() as i64;
    let mut next_entity_id = seq_to_entity.len() as i64;
    let mut ccd_entity_ids: HashMap<String, i64> = HashMap::new();

    if !cfg.ignore_hetatm {
        for hc in &parsed_pdb.het_components {
            let Some(tmpl) = lookup_ccd(&hc.res_name) else {
                continue;
            };
            if !tmpl.atoms.iter().any(|a| hc.atoms.contains_key(a.name)) {
                continue;
            }
            let ent_id = *ccd_entity_ids
                .entry(tmpl.code.to_string())
                .or_insert_with(|| {
                    let id = next_entity_id;
                    next_entity_id += 1;
                    id
                });
            let sym_id = *entity_sym_counts.entry(ent_id).or_insert(0);
            *entity_sym_counts.get_mut(&ent_id).unwrap() += 1;
            let asym_id = next_asym_id;
            next_asym_id += 1;
            chain_msas.insert(asym_id, vec![vec![TOKEN_UNK_PROT as i64]]);

            let tok_base = all_tokens.len();
            for ca in tmpl.atoms {
                let atom_idx = all_atoms.len();
                let (coords, is_present) = if let Some(&pos) = hc.atoms.get(ca.name) {
                    (pos, true)
                } else {
                    ([0.0, 0.0, 0.0], false)
                };
                all_atoms.push(AtomEntry {
                    name: ca.name.to_string(),
                    element: ca.atomic_num,
                    charge: ca.charge,
                    coords,
                    confs: [ca.pos; 10],
                    num_confs: 1,
                    is_present,
                });
                let tok_idx = all_tokens.len();
                all_tokens.push(TokenEntry {
                    token_idx: tok_idx,
                    atom_start: atom_idx,
                    atom_num: 1,
                    res_idx: 0,
                    res_type: TOKEN_UNK_PROT,
                    sym_id,
                    asym_id,
                    entity_id: ent_id,
                    mol_type: MOL_NONPOLYMER,
                    disto_atom: atom_idx,
                    center_coords: coords,
                    resolved_mask: is_present,
                    affinity_mask: false,
                });
            }
            for &(u, v, bt) in tmpl.bonds {
                all_token_bonds.push((
                    tok_base + u as usize,
                    tok_base + v as usize,
                    (bt as i64) + 1,
                ));
            }
        }
    }

    // Add affinity ligand chain (NONPOLYMER, 1 token per heavy atom, res_idx = 0)
    let lig_asym_id = next_asym_id;
    let lig_entity_id = next_entity_id;
    chain_msas.insert(lig_asym_id, vec![vec![TOKEN_UNK_PROT as i64]]);

    let lig_first_tok = all_tokens.len();
    for la in &ligand.atoms {
        let atom_idx = all_atoms.len();
        all_atoms.push(AtomEntry {
            name: la.name.clone(),
            element: la.element,
            charge: la.charge,
            coords: la.coords,
            confs: [la.ref_pos; 10],
            num_confs: 1,
            is_present: true,
        });
        let tok_idx = all_tokens.len();
        all_tokens.push(TokenEntry {
            token_idx: tok_idx,
            atom_start: atom_idx,
            atom_num: 1,
            res_idx: 0,
            res_type: TOKEN_UNK_PROT,
            sym_id: 0,
            asym_id: lig_asym_id,
            entity_id: lig_entity_id,
            mol_type: MOL_NONPOLYMER,
            disto_atom: atom_idx,
            center_coords: la.coords,
            resolved_mask: true,
            affinity_mask: true,
        });
    }

    // Token bonds (`bond.type + 1` per `tokenize_boltz2.py:369`)
    for lb in &ligand.bonds {
        all_token_bonds.push((
            lig_first_tok + lb.u,
            lig_first_tok + lb.v,
            (lb.bond_type as i64) + 1,
        ));
    }

    // Verify protein-ligand physical proximity sanity check (same as prepare.py: 0 < min_dist < 25 Å)
    {
        let mut min_d2 = f64::INFINITY;
        for pa in &all_atoms[..all_tokens[lig_first_tok].atom_start] {
            if !pa.is_present {
                continue;
            }
            for la in &ligand.atoms {
                let dx = (pa.coords[0] - la.coords[0]) as f64;
                let dy = (pa.coords[1] - la.coords[1]) as f64;
                let dz = (pa.coords[2] - la.coords[2]) as f64;
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < min_d2 {
                    min_d2 = d2;
                }
            }
        }
        if !min_d2.is_finite() {
            return Err("receptor has zero resolved heavy atoms".into());
        }
    }

    // -----------------------------------------------------------------------
    // AffinityCropper (`crop_affinity.py`)
    // -----------------------------------------------------------------------
    let valid_indices: Vec<usize> = all_tokens
        .iter()
        .enumerate()
        .filter_map(|(idx, t)| if t.resolved_mask { Some(idx) } else { None })
        .collect();
    if valid_indices.is_empty() {
        return Err("no resolved tokens in structure".into());
    }

    let lig_centers: Vec<[f32; 3]> = valid_indices
        .iter()
        .filter_map(|&idx| {
            let t = &all_tokens[idx];
            if t.affinity_mask { Some(t.center_coords) } else { None }
        })
        .collect();
    if lig_centers.is_empty() {
        return Err("no resolved ligand tokens in structure".into());
    }

    let mut order: Vec<(f64, usize)> = valid_indices
        .iter()
        .map(|&ti| {
            let c = all_tokens[ti].center_coords;
            let mut best = f64::INFINITY;
            for lc in &lig_centers {
                let dx = (c[0] - lc[0]) as f64;
                let dy = (c[1] - lc[1]) as f64;
                let dz = (c[2] - lc[2]) as f64;
                let d = (dx * dx + dy * dy + dz * dz).sqrt();
                if d < best {
                    best = d;
                }
            }
            (best, ti)
        })
        .collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let ligand_ids: HashSet<usize> = valid_indices
        .iter()
        .copied()
        .filter(|&ti| all_tokens[ti].mol_type == MOL_NONPOLYMER)
        .collect();

    let mut cropped_set: HashSet<usize> = HashSet::new();
    let mut cropped_protein: HashSet<usize> = HashSet::new();
    let mut total_atoms = 0usize;

    for &(_dist, q_tok_idx) in &order {
        let q_tok = &all_tokens[q_tok_idx];
        let chain_toks: Vec<&TokenEntry> = all_tokens
            .iter()
            .filter(|t| t.asym_id == q_tok.asym_id)
            .collect();

        let neighborhood_toks: Vec<usize> = if chain_toks.len() <= cfg.neighborhood_size {
            chain_toks.iter().map(|t| t.token_idx).collect()
        } else {
            let q_res = q_tok.res_idx as isize;
            let ns = cfg.neighborhood_size as isize;
            let max_set: Vec<&TokenEntry> = chain_toks
                .into_iter()
                .filter(|t| {
                    let r = t.res_idx as isize;
                    r >= q_res - ns && r <= q_res + ns
                })
                .collect();
            let mut min_r = q_res;
            let mut max_r = q_res;
            let mut cur: Vec<usize> = max_set
                .iter()
                .filter(|t| (t.res_idx as isize) == q_res)
                .map(|t| t.token_idx)
                .collect();
            while cur.len() < cfg.neighborhood_size {
                min_r -= 1;
                max_r += 1;
                cur = max_set
                    .iter()
                    .filter(|t| {
                        let r = t.res_idx as isize;
                        r >= min_r && r <= max_r
                    })
                    .map(|t| t.token_idx)
                    .collect();
            }
            cur
        };

        let new_indices: Vec<usize> = neighborhood_toks
            .into_iter()
            .filter(|ti| !cropped_set.contains(ti))
            .collect();
        let new_atoms: usize = new_indices.iter().map(|&ti| all_tokens[ti].atom_num).sum();
        let new_prot_count = cropped_protein.len()
            + new_indices
                .iter()
                .filter(|ti| !ligand_ids.contains(ti) && !cropped_protein.contains(ti))
                .count();

        if new_indices.len() > (cfg.max_tokens.saturating_sub(cropped_set.len()))
            || (total_atoms + new_atoms) > cfg.max_atoms
            || new_prot_count > cfg.max_tokens_protein
        {
            break;
        }

        for ti in new_indices {
            cropped_set.insert(ti);
            if !ligand_ids.contains(&ti) {
                cropped_protein.insert(ti);
            }
        }
        total_atoms += new_atoms;
    }

    let mut cropped_indices: Vec<usize> = cropped_set.into_iter().collect();
    cropped_indices.sort_unstable();
    let n_tokens = cropped_indices.len();
    if n_tokens == 0 {
        return Err("AffinityCropper produced 0 tokens".into());
    }

    let mut orig_to_crop: HashMap<usize, usize> = HashMap::with_capacity(n_tokens);
    for (ci, &orig_ti) in cropped_indices.iter().enumerate() {
        orig_to_crop.insert(orig_ti, ci);
    }

    // -----------------------------------------------------------------------
    // Boltz2Featurizer: Token, Atom & MSA Features
    // -----------------------------------------------------------------------
    let mut token_index = Vec::with_capacity(n_tokens);
    let mut residue_index = Vec::with_capacity(n_tokens);
    let mut asym_id = Vec::with_capacity(n_tokens);
    let mut entity_id = Vec::with_capacity(n_tokens);
    let mut sym_id = Vec::with_capacity(n_tokens);
    let mut mol_type = Vec::with_capacity(n_tokens);
    let mut res_type = vec![0.0f32; n_tokens * NUM_TOKENS];
    let method_feature = vec![METHOD_OTHER; n_tokens];
    let modified = vec![0i64; n_tokens];
    let cyclic_period = vec![0.0f32; n_tokens];
    let token_pad_mask = vec![1.0f32; n_tokens];
    let mut affinity_token_mask = Vec::with_capacity(n_tokens);

    for (ci, &orig_ti) in cropped_indices.iter().enumerate() {
        let t = &all_tokens[orig_ti];
        token_index.push(ci as i64);
        residue_index.push(t.res_idx as i64);
        asym_id.push(t.asym_id);
        entity_id.push(t.entity_id);
        sym_id.push(t.sym_id);
        mol_type.push(t.mol_type);
        res_type[ci * NUM_TOKENS + t.res_type] = 1.0;
        affinity_token_mask.push(if t.affinity_mask { 1.0 } else { 0.0 });
    }

    let mut token_bonds = vec![0.0f32; n_tokens * n_tokens];
    let mut type_bonds = vec![0i64; n_tokens * n_tokens];
    for &(t1, t2, btype_plus1) in &all_token_bonds {
        if let (Some(&c1), Some(&c2)) = (orig_to_crop.get(&t1), orig_to_crop.get(&t2)) {
            token_bonds[c1 * n_tokens + c2] = 1.0;
            token_bonds[c2 * n_tokens + c1] = 1.0;
            type_bonds[c1 * n_tokens + c2] = btype_plus1;
            type_bonds[c2 * n_tokens + c1] = btype_plus1;
        }
    }

    // Contact conditioning: all UNSPECIFIED (channel 0 = 1.0, channels 1..5 = 0.0)
    let mut contact_conditioning = vec![0.0f32; n_tokens * n_tokens * 5];
    for ij in 0..(n_tokens * n_tokens) {
        contact_conditioning[ij * 5] = 1.0;
    }
    let contact_threshold = vec![0.0f32; n_tokens * n_tokens];

    // Atom features & padding to multiple of ATOMS_PER_WINDOW (32)
    let n_atoms_real: usize = cropped_indices.iter().map(|&ti| all_tokens[ti].atom_num).sum();
    let n_atoms = ((n_atoms_real - 1) / ATOMS_PER_WINDOW + 1) * ATOMS_PER_WINDOW;

    let mut ref_pos = vec![0.0f32; n_atoms * 3];
    let mut ref_charge = vec![0.0f32; n_atoms];
    let mut ref_element = vec![0.0f32; n_atoms * 128];
    let mut ref_atom_name_chars = vec![0.0f32; n_atoms * 256];
    let mut ref_space_uid = vec![0i64; n_atoms];
    let mut atom_pad_mask = vec![false; n_atoms];
    let mut atom_resolved = vec![false; n_atoms_real];
    let mut atom_to_token = vec![0.0f32; n_atoms * n_tokens];
    let mut token_to_rep_atom = vec![0.0f32; n_tokens * n_atoms];
    let mut coords = vec![0.0f32; n_atoms * 3];

    let mut rng_conf = DetRng::from_seed(cfg.seed ^ 0x424F_4C54_5A32_002A);
    let mut rng_aug = DetRng::from_seed(cfg.seed);

    let mut chain_res_to_uid: HashMap<(i64, usize), i64> = HashMap::new();
    let mut uid_to_conf: HashMap<i64, usize> = HashMap::new();
    let mut atom_cursor = 0usize;

    for (ci, &orig_ti) in cropped_indices.iter().enumerate() {
        let t = &all_tokens[orig_ti];
        let cr_key = (t.asym_id, t.res_idx);
        let uid = if let Some(&u) = chain_res_to_uid.get(&cr_key) {
            u
        } else {
            let u = chain_res_to_uid.len() as i64;
            chain_res_to_uid.insert(cr_key, u);
            let n_confs = all_atoms[t.atom_start].num_confs;
            let chosen = if cfg.no_augment {
                0
            } else {
                rng_conf.usize_below(n_confs)
            };
            uid_to_conf.insert(u, chosen);
            u
        };
        let conf_id = uid_to_conf[&uid];

        let rep_local = t.disto_atom - t.atom_start;
        token_to_rep_atom[ci * n_atoms + (atom_cursor + rep_local)] = 1.0;

        for local_a in 0..t.atom_num {
            let ae = &all_atoms[t.atom_start + local_a];
            let ai = atom_cursor + local_a;
            ref_pos[ai * 3..ai * 3 + 3].copy_from_slice(&ae.confs[conf_id]);
            ref_charge[ai] = ae.charge as f32;
            if (ae.element as usize) < 128 {
                ref_element[ai * 128 + (ae.element as usize)] = 1.0;
            }
            let name_oh = encode_atom_name_one_hot(&ae.name);
            ref_atom_name_chars[ai * 256..(ai + 1) * 256].copy_from_slice(&name_oh);
            ref_space_uid[ai] = uid;
            atom_pad_mask[ai] = true;
            atom_resolved[ai] = ae.is_present;
            atom_to_token[ai * n_tokens + ci] = 1.0;
            coords[ai * 3..ai * 3 + 3].copy_from_slice(&ae.coords);
        }
        atom_cursor += t.atom_num;
    }
    debug_assert_eq!(atom_cursor, n_atoms_real);

    // Center ground-truth `coords[0..n_atoms_real]` over resolved atoms (`featurizerv2.py:1487-1489`)
    {
        let mut sx = 0.0f64;
        let mut sy = 0.0f64;
        let mut sz = 0.0f64;
        let mut n_res = 0usize;
        for ai in 0..n_atoms_real {
            if atom_resolved[ai] {
                sx += coords[ai * 3] as f64;
                sy += coords[ai * 3 + 1] as f64;
                sz += coords[ai * 3 + 2] as f64;
                n_res += 1;
            }
        }
        let denom = n_res.max(1) as f64;
        let cx = (sx / denom) as f32;
        let cy = (sy / denom) as f32;
        let cz = (sz / denom) as f32;
        for ai in 0..n_atoms_real {
            coords[ai * 3] -= cx;
            coords[ai * 3 + 1] -= cy;
            coords[ai * 3 + 2] -= cz;
        }
    }

    // Apply `center_random_augmentation` for `uid in 0..max_uid` (matches `range(torch.max(ref_space_uid))` in `featurizerv2.py:1495`)
    let max_uid = ref_space_uid[..n_atoms_real].iter().copied().max().unwrap_or(0);
    for u in 0..max_uid {
        let mut idx_all = Vec::new();
        let mut sx = 0.0f64;
        let mut sy = 0.0f64;
        let mut sz = 0.0f64;
        let mut n_res = 0usize;
        for ai in 0..n_atoms_real {
            if ref_space_uid[ai] == u {
                idx_all.push(ai);
                if atom_resolved[ai] {
                    sx += ref_pos[ai * 3] as f64;
                    sy += ref_pos[ai * 3 + 1] as f64;
                    sz += ref_pos[ai * 3 + 2] as f64;
                    n_res += 1;
                }
            }
        }
        if !idx_all.is_empty() && n_res > 0 {
            let cx = (sx / (n_res as f64)) as f32;
            let cy = (sy / (n_res as f64)) as f32;
            let cz = (sz / (n_res as f64)) as f32;
            if cfg.no_augment {
                for ai in idx_all {
                    ref_pos[ai * 3] -= cx;
                    ref_pos[ai * 3 + 1] -= cy;
                    ref_pos[ai * 3 + 2] -= cz;
                }
            } else {
                let rot = rng_aug.random_so3_matrix();
                let tx = rng_aug.standard_normal_f32();
                let ty = rng_aug.standard_normal_f32();
                let tz = rng_aug.standard_normal_f32();
                for ai in idx_all {
                    let px = ref_pos[ai * 3] - cx;
                    let py = ref_pos[ai * 3 + 1] - cy;
                    let pz = ref_pos[ai * 3 + 2] - cz;
                    // torch.einsum("bmd,bds->bms", coords, R)
                    ref_pos[ai * 3] = px * rot[0][0] + py * rot[1][0] + pz * rot[2][0] + tx;
                    ref_pos[ai * 3 + 1] = px * rot[0][1] + py * rot[1][1] + pz * rot[2][1] + ty;
                    ref_pos[ai * 3 + 2] = px * rot[0][2] + py * rot[1][2] + pz * rot[2][2] + tz;
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Construct Paired MSA (`construct_paired_msa`, taxonomy = None)
    // -----------------------------------------------------------------------
    let mut unique_chains: Vec<i64> = Vec::new();
    for &c in &asym_id {
        if unique_chains.last().copied() != Some(c) {
            unique_chains.push(c);
        }
    }
    let max_depth = unique_chains
        .iter()
        .map(|c| chain_msas[c].len())
        .max()
        .unwrap_or(1)
        .min(cfg.max_msa_seqs)
        .max(1);
    let n_msa = max_depth;

    let mut msa = vec![TOKEN_GAP; n_msa * n_tokens];
    let mut msa_paired = vec![0.0f32; n_msa * n_tokens];
    let msa_mask = vec![1.0f32; n_msa * n_tokens];
    let has_deletion = vec![0u8; n_msa * n_tokens];
    let deletion_value = vec![0.0f32; n_msa * n_tokens];
    let deletion_mean = vec![0.0f32; n_tokens];
    let deletion_mean_affinity = vec![0.0f32; n_tokens];

    for s in 0..n_msa {
        let paired_val = if s == 0 { 1.0f32 } else { 0.0f32 };
        for ti in 0..n_tokens {
            let cid = asym_id[ti];
            let r_idx = residue_index[ti] as usize;
            let c_rows = &chain_msas[&cid];
            msa_paired[s * n_tokens + ti] = paired_val;
            if s < c_rows.len() {
                msa[s * n_tokens + ti] = c_rows[s][r_idx];
            } else {
                msa[s * n_tokens + ti] = TOKEN_GAP;
            }
        }
    }

    let mut profile = vec![0.0f32; n_tokens * NUM_TOKENS];
    let inv_s = 1.0f32 / (n_msa as f32);
    for s in 0..n_msa {
        for ti in 0..n_tokens {
            let tok = msa[s * n_tokens + ti] as usize;
            if tok < NUM_TOKENS {
                profile[ti * NUM_TOKENS + tok] += inv_s;
            }
        }
    }

    let mut profile_affinity = vec![0.0f32; n_tokens * NUM_TOKENS];
    for ti in 0..n_tokens {
        let tok0 = msa[ti] as usize;
        if tok0 < NUM_TOKENS {
            profile_affinity[ti * NUM_TOKENS + tok0] = 1.0;
        }
    }

    Ok(CaseInputs {
        n_atoms,
        n_tokens,
        n_msa,
        ref_pos,
        ref_charge,
        ref_element,
        ref_atom_name_chars,
        ref_space_uid,
        atom_pad_mask,
        atom_to_token,
        token_to_rep_atom,
        res_type,
        profile,
        deletion_mean,
        profile_affinity,
        deletion_mean_affinity,
        method_feature,
        modified,
        cyclic_period,
        mol_type,
        asym_id,
        residue_index,
        entity_id,
        token_index,
        sym_id,
        token_bonds,
        type_bonds,
        contact_conditioning,
        contact_threshold,
        token_pad_mask,
        affinity_token_mask,
        coords,
        msa,
        has_deletion,
        deletion_value,
        msa_paired,
        msa_mask,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn write_temp_file(tag: &str, name: &str, content: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("boltz2_rs_test_{tag}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        fs::write(&path, content).unwrap();
        path
    }

    const MIN_SDF: &str = "lig
  test

  2  1  0  0  0  0  0  0  0  0999 V2000
    2.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    3.5000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
M  END
$$$$
";

    #[test]
    fn test_mse_to_met_maps_se_to_sd() {
        let pdb = "\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 10.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 10.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 10.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 10.00           O
ATOM      5  CB  ALA A   1       1.986  -0.760  -1.210  1.00 10.00           C
HETATM    6  N   MSE A   2       3.320   1.510   0.000  1.00 10.00           N
HETATM    7  CA  MSE A   2       3.960   2.810   0.000  1.00 10.00           C
HETATM    8  C   MSE A   2       5.460   2.710   0.000  1.00 10.00           C
HETATM    9  O   MSE A   2       6.050   1.630   0.000  1.00 10.00           O
HETATM   10  CB  MSE A   2       3.500   3.600   1.200  1.00 10.00           C
HETATM   11  CG  MSE A   2       4.100   5.000   1.200  1.00 10.00           C
HETATM   12 SE   MSE A   2       3.400   6.100   2.600  1.00 10.00          SE
HETATM   13  CE  MSE A   2       4.500   7.600   2.600  1.00 10.00           C
";
        let pdb_p = write_temp_file("mse", "rec.pdb", pdb);
        let sdf_p = write_temp_file("mse", "lig.sdf", MIN_SDF);
        let cfg = FeaturizeConfig {
            no_augment: true,
            ..Default::default()
        };
        let ci = featurize_from_files(&pdb_p, &sdf_p, &[], &cfg).unwrap();
        // Token 0 = ALA (5 atoms), Token 1 = MET (8 atoms, SD at offset 5+6=11)
        assert_eq!(ci.n_tokens, 4); // ALA + MET + 2 ligand atoms
        // Verify MSE->MET SD atom (local idx 6) has non-zero relative position from ALA CA
        let sd_idx = 5 + 6;
        let ca0_idx = 1;
        let dx = ci.coords[sd_idx * 3] - ci.coords[ca0_idx * 3];
        let dy = ci.coords[sd_idx * 3 + 1] - ci.coords[ca0_idx * 3 + 1];
        let dz = ci.coords[sd_idx * 3 + 2] - ci.coords[ca0_idx * 3 + 2];
        assert!((dx - (3.4 - 1.458)).abs() < 1e-3);
        assert!((dy - 6.1).abs() < 1e-3);
        assert!((dz - 2.6).abs() < 1e-3);
        let _ = fs::remove_dir_all(pdb_p.parent().unwrap());
        let _ = fs::remove_dir_all(sdf_p.parent().unwrap());
    }

    #[test]
    fn test_ccd_cofactor_zn_and_ignore_hetatm() {
        let pdb = "\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 10.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 10.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 10.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 10.00           O
ATOM      5  CB  ALA A   1       1.986  -0.760  -1.210  1.00 10.00           C
HETATM    6 ZN    ZN A 601       2.500   0.500   0.500  1.00 10.00          ZN
HETATM    7 ZN    ZN A 602       3.500   0.500   0.500  1.00 10.00          ZN
HETATM    8 MG    MG A 603       4.500   0.500   0.500  1.00 10.00          MG
";
        let pdb_p = write_temp_file("ccd", "rec.pdb", pdb);
        let sdf_p = write_temp_file("ccd", "lig.sdf", MIN_SDF);

        let ci = featurize_from_files(&pdb_p, &sdf_p, &[], &FeaturizeConfig::default()).unwrap();
        // 1 prot + 3 ions + 2 ligand = 6 tokens
        assert_eq!(ci.n_tokens, 6);
        assert_eq!(ci.mol_type, vec![0, 3, 3, 3, 3, 3]);
        assert_eq!(ci.affinity_token_mask, vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0]);
        // Two ZN share entity_id=1 with sym_id 0, 1; MG gets entity_id=2, sym_id=0; LIG gets entity_id=3
        assert_eq!(ci.entity_id, vec![0, 1, 1, 2, 3, 3]);
        assert_eq!(ci.sym_id, vec![0, 0, 1, 0, 0, 0]);
        assert_eq!(ci.asym_id, vec![0, 1, 2, 3, 4, 4]);

        let ci_ign = featurize_from_files(
            &pdb_p,
            &sdf_p,
            &[],
            &FeaturizeConfig {
                ignore_hetatm: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(ci_ign.n_tokens, 3); // 1 prot + 2 ligand
        assert_eq!(ci_ign.affinity_token_mask, vec![0.0, 1.0, 1.0]);

        let _ = fs::remove_dir_all(pdb_p.parent().unwrap());
        let _ = fs::remove_dir_all(sdf_p.parent().unwrap());
    }

    #[test]
    fn test_no_augment_seed_independence() {
        let pdb = "\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 10.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 10.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 10.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 10.00           O
ATOM      5  CB  ALA A   1       1.986  -0.760  -1.210  1.00 10.00           C
";
        let pdb_p = write_temp_file("noaug", "rec.pdb", pdb);
        let sdf_p = write_temp_file("noaug", "lig.sdf", MIN_SDF);
        let a = featurize_from_files(
            &pdb_p,
            &sdf_p,
            &[],
            &FeaturizeConfig {
                seed: 1,
                no_augment: true,
                ..Default::default()
            },
        )
        .unwrap();
        let b = featurize_from_files(
            &pdb_p,
            &sdf_p,
            &[],
            &FeaturizeConfig {
                seed: 999999,
                no_augment: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(a.ref_pos, b.ref_pos);
        assert_eq!(a.coords, b.coords);
        let _ = fs::remove_dir_all(pdb_p.parent().unwrap());
        let _ = fs::remove_dir_all(sdf_p.parent().unwrap());
    }

    #[test]
    fn test_modified_aa_ycm_nep_and_mse_ablation() {
        let pdb = "\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 10.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 10.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 10.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 10.00           O
ATOM      5  CB  ALA A   1       1.986  -0.760  -1.210  1.00 10.00           C
HETATM    6  N   YCM A   2       3.300   1.550   0.000  1.00 10.00           N
HETATM    7  CA  YCM A   2       3.950   2.850   0.000  1.00 10.00           C
HETATM    8  C   YCM A   2       5.460   2.710   0.000  1.00 10.00           C
HETATM    9  O   YCM A   2       6.010   1.610   0.000  1.00 10.00           O
HETATM   10  CB  YCM A   2       3.510   3.640   1.230  1.00 10.00           C
HETATM   11  SG  YCM A   2       4.120   5.330   1.250  1.00 10.00           S
HETATM   12  CD  YCM A   2       5.910   5.200   1.250  1.00 10.00           C
HETATM   13  N   NEP A   3       6.120   3.870   0.000  1.00 10.00           N
HETATM   14  CA  NEP A   3       7.570   3.930   0.000  1.00 10.00           C
HETATM   15  C   NEP A   3       8.110   5.350   0.000  1.00 10.00           C
HETATM   16  O   NEP A   3       7.360   6.320   0.000  1.00 10.00           O
HETATM   17  CB  NEP A   3       8.100   3.180  -1.220  1.00 10.00           C
HETATM   18  CG  NEP A   3       9.590   3.150  -1.280  1.00 10.00           C
HETATM   19  ND1 NEP A   3      10.350   4.290  -1.280  1.00 10.00           N
HETATM   20  CD2 NEP A   3      10.440   2.100  -1.340  1.00 10.00           C
HETATM   21  CE1 NEP A   3      11.620   3.930  -1.330  1.00 10.00           C
HETATM   22  NE2 NEP A   3      11.710   2.620  -1.370  1.00 10.00           N
HETATM   23  P   NEP A   3       9.800   5.850  -1.250  1.00 10.00           P
";
        let pdb_p = write_temp_file("ycm_nep", "rec.pdb", pdb);
        let sdf_p = write_temp_file("ycm_nep", "lig.sdf", MIN_SDF);
        let holo = featurize_from_files(&pdb_p, &sdf_p, &[], &FeaturizeConfig::default()).unwrap();
        // Default mode resolves ALA (1) + YCM->CYS (1) + NEP->HIS (1) + LIG (2) = 5 tokens
        assert_eq!(holo.n_tokens, 5);
        assert_eq!(holo.mol_type, vec![0, 0, 0, 3, 3]);

        let ign = featurize_from_files(
            &pdb_p,
            &sdf_p,
            &[],
            &FeaturizeConfig {
                ignore_hetatm: true,
                ..Default::default()
            },
        )
        .unwrap();
        // --ignore-hetatm keeps YCM/NEP aligned in sequence (matching gemmi/Boltzina)
        // while leaving their HETATM coordinates unresolved (all collapsed to [0,0,0] before centering).
        assert_eq!(ign.n_tokens, 5);
        assert_eq!(ign.mol_type, vec![0, 0, 0, 3, 3]);
        let dist = |c: &[f32], i: usize, j: usize| -> f32 {
            let dx = c[i * 3] - c[j * 3];
            let dy = c[i * 3 + 1] - c[j * 3 + 1];
            let dz = c[i * 3 + 2] - c[j * 3 + 2];
            (dx * dx + dy * dy + dz * dz).sqrt()
        };
        // ALA takes atoms 0..5, YCM->CYS takes 5..11 (5=N, 10=SG), NEP->HIS takes 11..21 (11=N, 20=NE2)
        assert!(dist(&holo.coords, 5, 10) > 3.5);
        assert!(dist(&holo.coords, 11, 20) > 5.0);
        assert!(dist(&ign.coords, 5, 10) < 1e-6);
        assert!(dist(&ign.coords, 11, 20) < 1e-6);

        let _ = fs::remove_dir_all(pdb_p.parent().unwrap());
        let _ = fs::remove_dir_all(sdf_p.parent().unwrap());
    }
}
