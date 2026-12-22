use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use ed25519_compact::Seed;
use sha2::{Digest, Sha256, Sha512};

const MAINNET_VERSION: u8 = 70; // "V..."
const TESTNET_VERSION: u8 = 127; // "t..."
const CHILD_TAG: &[u8] = b"vyrion";
const B58_ALPHABET: &[u8] = b"123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
const BATCH_SIZE: u64 = 1024;
const MAX_B58_LEN: usize = 36;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Network {
    Mainnet,
    Testnet,
    Regtest,
}

impl Network {
    fn version(self) -> u8 {
        match self {
            Network::Mainnet => MAINNET_VERSION,
            Network::Testnet | Network::Regtest => TESTNET_VERSION,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Network::Mainnet => "mainnet",
            Network::Testnet => "testnet",
            Network::Regtest => "regtest",
        }
    }

    fn leading_char(self) -> char {
        match self {
            Network::Mainnet => 'V',
            Network::Testnet | Network::Regtest => 't',
        }
    }

    fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "main" | "mainnet" => Ok(Network::Mainnet),
            "test" | "testnet" => Ok(Network::Testnet),
            "regtest" => Ok(Network::Regtest),
            other => Err(format!("unknown network '{other}' (expected: main, test, regtest)")),
        }
    }
}

#[derive(Clone, Debug)]
struct Config {
    network: Network,
    prefix: String,
    suffix: String,
    contains: String,
    ignore_case: bool,
    threads: usize,
    count: u64,
    save_wallet: Option<PathBuf>,
    force: bool,
    out_file: Option<PathBuf>,
    quiet: bool,
    check_addr: Option<String>,
    gpu: bool,
    device: i32,
    grid: Option<u32>,
    block: u32,
    batch: Option<u64>,
}

/// Computes the exact child Ed25519 seed matching Vyrion's `blockchain.ChildKey(seed, index)`:
/// `SHA-512(seed || "vyrion" || uint32_be(index))[:32]`.
#[inline(always)]
fn derive_child_seed(wallet_seed: &[u8; 32], index: u32) -> [u8; 32] {
    let mut input = [0u8; 42];
    input[..32].copy_from_slice(wallet_seed);
    input[32..38].copy_from_slice(CHILD_TAG);
    input[38..42].copy_from_slice(&index.to_be_bytes());
    let hash = Sha512::digest(input);
    let mut out = [0u8; 32];
    out.copy_from_slice(&hash[..32]);
    out
}

/// Derives the Ed25519 public key bytes from a 32-byte Ed25519 seed.
#[inline(always)]
fn ed25519_pubkey(ed_seed: &[u8; 32]) -> [u8; 32] {
    let kp = ed25519_compact::KeyPair::from_seed(Seed::new(*ed_seed));
    *kp.pk
}

/// Vyrion's `blockchain.HashPub(pub)` for plain 32-byte Ed25519 public keys:
/// `SHA-256(pub)[:20]`.
#[inline(always)]
fn hash_pub(pub_key: &[u8]) -> [u8; 20] {
    let h = Sha256::digest(pub_key);
    let mut out = [0u8; 20];
    out.copy_from_slice(&h[..20]);
    out
}

/// Computes `DoubleSHA(b)[:4]` into the checksum slot.
#[inline(always)]
fn checksum4(payload: &[u8; 21]) -> [u8; 4] {
    let first = Sha256::digest(payload);
    let second = Sha256::digest(first);
    [second[0], second[1], second[2], second[3]]
}

/// Encodes `[version, addr_hash[..20], checksum[..4]]` into a stack Base58 buffer.
/// Returns the length written into `out`.
#[inline(always)]
fn encode_address_buf(addr_hash: &[u8; 20], version: u8, out: &mut [u8; MAX_B58_LEN]) -> usize {
    let mut raw = [0u8; 25];
    raw[0] = version;
    raw[1..21].copy_from_slice(addr_hash);
    let cs = checksum4(raw[..21].try_into().unwrap());
    raw[21..25].copy_from_slice(&cs);
    bs58::encode(raw).onto(&mut out[..]).expect("36 bytes fits any 25-byte Base58 string")
}

#[cfg(test)]
fn encode_address(addr_hash: &[u8; 20], version: u8) -> String {
    let mut buf = [0u8; MAX_B58_LEN];
    let n = encode_address_buf(addr_hash, version, &mut buf);
    std::str::from_utf8(&buf[..n]).unwrap().to_owned()
}

fn decode_address(s: &str, expected_version: u8) -> Result<[u8; 20], String> {
    let raw = bs58::decode(s.trim())
        .into_vec()
        .map_err(|_| "not a valid Vyrion address (invalid base58 character)".to_string())?;
    if raw.len() != 25 {
        return Err("not a valid Vyrion address (bad decoded length)".to_string());
    }
    let payload: &[u8; 21] = raw[..21].try_into().unwrap();
    let cs = checksum4(payload);
    if cs != raw[21..25] {
        return Err("address checksum mismatch (typo?)".to_string());
    }
    if raw[0] != expected_version {
        return Err(format!(
            "address is for a different network (version {}, expected {})",
            raw[0], expected_version
        ));
    }
    let mut hash = [0u8; 20];
    hash.copy_from_slice(&raw[1..21]);
    Ok(hash)
}

fn derive_address_from_wallet_seed(wallet_seed: &[u8; 32], version: u8, out: &mut [u8; MAX_B58_LEN]) -> usize {
    let child = derive_child_seed(wallet_seed, 0);
    let pk = ed25519_pubkey(&child);
    let h = hash_pub(&pk);
    encode_address_buf(&h, version, out)
}

fn is_b58_char(b: u8) -> bool {
    B58_ALPHABET.contains(&b)
}

fn validate_b58_pattern(label: &str, pat: &str, ignore_case: bool) -> Result<(), String> {
    for ch in pat.chars() {
        if !ch.is_ascii() {
            return Err(format!("{label} contains non-ASCII character '{ch}'"));
        }
        let b = ch as u8;
        if ignore_case {
            let lower = b.to_ascii_lowercase();
            let upper = b.to_ascii_uppercase();
            if !is_b58_char(lower) && !is_b58_char(upper) {
                return Err(format!(
                    "{label} contains '{ch}', which cannot appear in Base58 addresses (invalid: 0, O, I, l, punctuation)"
                ));
            }
        } else if !is_b58_char(b) {
            return Err(format!(
                "{label} contains '{ch}', which is not a valid Base58 character (invalid: 0, O, I, l, punctuation)"
            ));
        }
    }
    Ok(())
}

/// Returns the lexicographically smallest and largest Base58 strings produced
/// by a 25-byte payload starting with `version`.
fn version_b58_bounds(version: u8) -> (String, String) {
    let mut min_raw = [0u8; 25];
    min_raw[0] = version;
    let mut max_raw = [0xFFu8; 25];
    max_raw[0] = version;
    (bs58::encode(min_raw).into_string(), bs58::encode(max_raw).into_string())
}

fn normalize_prefix(network: Network, raw: &str, ignore_case: bool) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(String::new());
    }
    let lead = network.leading_char();
    let full = if trimmed.starts_with(lead) || (ignore_case && trimmed.to_ascii_lowercase().starts_with(lead.to_ascii_lowercase())) {
        // Keep the user's explicit leading network char (canonicalized to network lead).
        let mut s = String::with_capacity(trimmed.len());
        s.push(lead);
        s.push_str(&trimmed[1..]);
        s
    } else {
        format!("{lead}{trimmed}")
    };

    validate_b58_pattern("prefix", &full, ignore_case)?;

    // Ensure the requested prefix is mathematically reachable for this network version byte.
    let (min_b58, max_b58) = version_b58_bounds(network.version());
    if min_b58.len() == max_b58.len() && full.len() >= 2 {
        let min_c = min_b58.as_bytes()[1];
        let max_c = max_b58.as_bytes()[1];
        let min_idx = B58_ALPHABET.iter().position(|&x| x == min_c).unwrap();
        let max_idx = B58_ALPHABET.iter().position(|&x| x == max_c).unwrap();
        let want_c = full.as_bytes()[1];
        let reachable = if ignore_case {
            let lo = want_c.to_ascii_lowercase();
            let hi = want_c.to_ascii_uppercase();
            B58_ALPHABET[min_idx..=max_idx].iter().any(|&c| c == lo || c == hi)
        } else {
            B58_ALPHABET[min_idx..=max_idx].contains(&want_c)
        };
        if !reachable {
            return Err(format!(
                "prefix '{full}' is impossible on {} (valid range starts with '{min_b58}'..'{max_b58}'; 2nd char must be in '{}..{}')",
                network.name(),
                min_c as char,
                max_c as char
            ));
        }
    }

    if full.len() > max_b58.len() {
        return Err(format!(
            "prefix '{full}' is longer than a Vyrion address ({} chars)",
            max_b58.len()
        ));
    }

    Ok(full)
}

#[inline(always)]
fn ascii_eq(a: u8, b: u8, ignore_case: bool) -> bool {
    if ignore_case {
        a.to_ascii_lowercase() == b.to_ascii_lowercase()
    } else {
        a == b
    }
}

#[derive(Clone)]
struct Matcher {
    prefix: Vec<u8>,
    suffix: Vec<u8>,
    contains: Vec<u8>,
    ignore_case: bool,
}

impl Matcher {
    fn new(prefix: &str, suffix: &str, contains: &str, ignore_case: bool) -> Self {
        let norm = |s: &str| {
            if ignore_case {
                s.to_ascii_lowercase().into_bytes()
            } else {
                s.as_bytes().to_vec()
            }
        };
        Self {
            prefix: norm(prefix),
            suffix: norm(suffix),
            contains: norm(contains),
            ignore_case,
        }
    }

    #[inline(always)]
    fn matches(&self, addr: &[u8]) -> bool {
        if !self.prefix.is_empty() {
            if addr.len() < self.prefix.len() {
                return false;
            }
            for i in 0..self.prefix.len() {
                if !ascii_eq(addr[i], self.prefix[i], self.ignore_case) {
                    return false;
                }
            }
        }
        if !self.suffix.is_empty() {
            if addr.len() < self.suffix.len() {
                return false;
            }
            let off = addr.len() - self.suffix.len();
            for i in 0..self.suffix.len() {
                if !ascii_eq(addr[off + i], self.suffix[i], self.ignore_case) {
                    return false;
                }
            }
        }
        if !self.contains.is_empty() {
            let needle = &self.contains;
            if addr.len() < needle.len() {
                return false;
            }
            let mut found = false;
            'outer: for start in 0..=(addr.len() - needle.len()) {
                for j in 0..needle.len() {
                    if !ascii_eq(addr[start + j], needle[j], self.ignore_case) {
                        continue 'outer;
                    }
                }
                found = true;
                break;
            }
            if !found {
                return false;
            }
        }
        true
    }
}

/// Estimates expected attempts (1 in N) for the configured pattern.
fn estimate_difficulty(network: Network, prefix: &str, suffix: &str, contains: &str, ignore_case: bool) -> f64 {
    let char_space = |b: u8| -> f64 {
        if !ignore_case {
            return 58.0;
        }
        if b.is_ascii_alphabetic() {
            let lo = b.to_ascii_lowercase();
            let hi = b.to_ascii_uppercase();
            if is_b58_char(lo) && is_b58_char(hi) {
                29.0 // both cases exist in Base58
            } else {
                58.0 // only one case exists (I/i, L/l, O/o)
            }
        } else {
            58.0
        }
    };

    let mut difficulty = 1.0_f64;

    if prefix.len() > 1 {
        let (min_b58, max_b58) = version_b58_bounds(network.version());
        let min_idx = B58_ALPHABET.iter().position(|&x| x == min_b58.as_bytes()[1]).unwrap();
        let max_idx = B58_ALPHABET.iter().position(|&x| x == max_b58.as_bytes()[1]).unwrap();
        let second_span = (max_idx - min_idx + 1) as f64;
        // 2nd character has reduced alphabet due to fixed version byte.
        let mut second_hits = 1.0;
        if ignore_case && prefix.as_bytes()[1].is_ascii_alphabetic() {
            let lo = prefix.as_bytes()[1].to_ascii_lowercase();
            let hi = prefix.as_bytes()[1].to_ascii_uppercase();
            let mut hits = 0.0;
            for &c in &B58_ALPHABET[min_idx..=max_idx] {
                if c == lo || c == hi {
                    hits += 1.0;
                }
            }
            if hits > 0.0 {
                second_hits = hits;
            }
        }
        difficulty *= second_span / second_hits;
        for &b in &prefix.as_bytes()[2..] {
            difficulty *= char_space(b);
        }
    }

    for &b in suffix.as_bytes() {
        difficulty *= char_space(b);
    }

    if !contains.is_empty() {
        let mut exact = 1.0_f64;
        for &b in contains.as_bytes() {
            exact *= char_space(b);
        }
        let positions = 34usize.saturating_sub(contains.len()).max(1) as f64;
        difficulty *= (exact / positions).max(1.0);
    }

    difficulty
}

fn format_duration(secs: f64) -> String {
    if !secs.is_finite() || secs < 0.0 {
        return "unknown".to_string();
    }
    if secs < 1.0 {
        return format!("{:.0}ms", secs * 1000.0);
    }
    if secs < 60.0 {
        return format!("{secs:.1}s");
    }
    if secs < 3600.0 {
        return format!("{:.1}m", secs / 60.0);
    }
    if secs < 86400.0 {
        return format!("{:.1}h", secs / 3600.0);
    }
    let days = secs / 86400.0;
    if days < 365.0 {
        return format!("{days:.1}d");
    }
    format!("{:.1}y", days / 365.25)
}

fn format_count(n: f64) -> String {
    if n < 1_000.0 {
        format!("{n:.0}")
    } else if n < 1_000_000.0 {
        format!("{:.1}K", n / 1_000.0)
    } else if n < 1_000_000_000.0 {
        format!("{:.2}M", n / 1_000_000.0)
    } else if n < 1_000_000_000_000.0 {
        format!("{:.2}B", n / 1_000_000_000.0)
    } else {
        format!("{:.2}T", n / 1_000_000_000_000.0)
    }
}

/// Builds an unencrypted `wallet.dat` JSON compatible with `node/internal/wallet/wallet.go`.
/// When `vyriond` loads this file, `fillPubs()` keeps index 0 and automatically derives
/// its quantum-ready SLH-DSA twin (`pq`).
fn build_wallet_json(wallet_seed: &[u8; 32], now_unix: i64) -> String {
    let root_pub = ed25519_pubkey(wallet_seed);
    let child0_seed = derive_child_seed(wallet_seed, 0);
    let child0_pub = ed25519_pubkey(&child0_seed);

    format!(
        "{{\n  \"version\": 1,\n  \"pub\": \"{}\",\n  \"encrypted\": false,\n  \"seed\": \"{}\",\n  \"addresses\": [\n    {{\n      \"index\": 0,\n      \"label\": \"Default\",\n      \"created\": {},\n      \"pub\": \"{}\"\n    }}\n  ],\n  \"address_book\": [],\n  \"tx_labels\": {{}},\n  \"created\": {}\n}}\n",
        hex::encode(root_pub),
        hex::encode(wallet_seed),
        now_unix,
        hex::encode(child0_pub),
        now_unix
    )
}

fn print_help() {
    println!(
        "vyrion-vanity - Fast multithreaded vanity address generator for Vyrion

USAGE:
    vyrion-vanity [OPTIONS] [PREFIX]
    vyrion-vanity <PrefixAfterV> [true|false]       (legacy positional syntax)

OPTIONS:
    -p, --prefix <STR>         Desired prefix (with or without leading V/t)
    -s, --suffix <STR>         Desired suffix
    -c, --contains <STR>       Substring required anywhere in the address
    -i, --ignore-case          Case-insensitive matching
    -n, --network <NET>        Network: main (default, V...), test, or regtest (t...)
        --gpu                  Run on NVIDIA CUDA GPU (RTX 5070 Ti / sm_120)
        --device <N>           CUDA device index (default: 0)
        --grid <N>             CUDA grid block count (default: SMs * 8)
        --block <N>            CUDA threads per block (default: 256)
        --batch <N>            Keys per GPU launch (default: auto)
    -t, --threads <N>          Number of CPU worker threads (default: all cores)
        --count <N>            Stop after finding N matches (default: 1)
        --save-wallet <PATH>   Save matched seed as a Vyrion wallet.dat JSON file
        --force                Allow overwriting an existing file with --save-wallet
    -o, --out <PATH>           Append matched addresses and seeds to a text file
        --check <ADDR>         Validate a Vyrion address checksum & network
    -q, --quiet                Suppress periodic progress updates
    -h, --help                 Show this help message

EXAMPLES:
    vyrion-vanity WoLf
    vyrion-vanity --gpu --prefix VyRn -i
    vyrion-vanity -p VWolf -i
    vyrion-vanity --prefix AI --suffix 99 -t 8
    vyrion-vanity --network test --prefix Lab --save-wallet wallet.dat
    vyrion-vanity --check VXuG3Km3Y4PAx5FYHUUxY2QyTS8jwpQa75

SECURITY:
    Run offline if generating high-value keys. Keys are derived locally using OS
    entropy (getrandom) with Vyrion's native wallet derivation (ChildKey index 0)."
    );
}

fn parse_args<I: IntoIterator<Item = String>>(args: I) -> Result<Option<Config>, String> {
    let mut cfg = Config {
        network: Network::Mainnet,
        prefix: String::new(),
        suffix: String::new(),
        contains: String::new(),
        ignore_case: false,
        threads: thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        count: 1,
        save_wallet: None,
        force: false,
        out_file: None,
        quiet: false,
        check_addr: None,
        gpu: false,
        device: 0,
        grid: None,
        block: 256,
        batch: None,
    };

    let mut positionals = Vec::new();
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_help();
                return Ok(None);
            }
            "-p" | "--prefix" => {
                cfg.prefix = iter.next().ok_or("missing value for --prefix")?;
            }
            "-s" | "--suffix" => {
                cfg.suffix = iter.next().ok_or("missing value for --suffix")?;
            }
            "-c" | "--contains" => {
                cfg.contains = iter.next().ok_or("missing value for --contains")?;
            }
            "-i" | "--ignore-case" => cfg.ignore_case = true,
            "-n" | "--network" => {
                let v = iter.next().ok_or("missing value for --network")?;
                cfg.network = Network::parse(&v)?;
            }
            "-t" | "--threads" => {
                let v = iter.next().ok_or("missing value for --threads")?;
                let n: usize = v.parse().map_err(|_| format!("invalid thread count '{v}'"))?;
                if n == 0 {
                    return Err("thread count must be at least 1".to_string());
                }
                cfg.threads = n;
            }
            "--gpu" => cfg.gpu = true,
            "--device" => {
                let v = iter.next().ok_or("missing value for --device")?;
                cfg.device = v.parse().map_err(|_| format!("invalid --device '{v}'"))?;
            }
            "--grid" => {
                let v = iter.next().ok_or("missing value for --grid")?;
                let n: u32 = v.parse().map_err(|_| format!("invalid --grid '{v}'"))?;
                if n == 0 {
                    return Err("--grid must be at least 1".to_string());
                }
                cfg.grid = Some(n);
            }
            "--block" => {
                let v = iter.next().ok_or("missing value for --block")?;
                let n: u32 = v.parse().map_err(|_| format!("invalid --block '{v}'"))?;
                if n == 0 || n > 1024 {
                    return Err("--block must be in 1..=1024".to_string());
                }
                cfg.block = n;
            }
            "--batch" => {
                let v = iter.next().ok_or("missing value for --batch")?;
                let n: u64 = v.parse().map_err(|_| format!("invalid --batch '{v}'"))?;
                if n == 0 {
                    return Err("--batch must be at least 1".to_string());
                }
                cfg.batch = Some(n);
            }
            "--count" => {
                let v = iter.next().ok_or("missing value for --count")?;
                let n: u64 = v.parse().map_err(|_| format!("invalid --count '{v}'"))?;
                if n == 0 {
                    return Err("--count must be at least 1".to_string());
                }
                cfg.count = n;
            }
            "--save-wallet" => {
                let v = iter.next().ok_or("missing value for --save-wallet")?;
                cfg.save_wallet = Some(PathBuf::from(v));
            }
            "--force" => cfg.force = true,
            "-o" | "--out" => {
                let v = iter.next().ok_or("missing value for --out")?;
                cfg.out_file = Some(PathBuf::from(v));
            }
            "--check" => {
                let v = iter.next().ok_or("missing value for --check")?;
                cfg.check_addr = Some(v);
            }
            "-q" | "--quiet" => cfg.quiet = true,
            s if s.starts_with('-') => {
                return Err(format!("unknown option '{s}' (try --help)"));
            }
            pos => positionals.push(pos.to_string()),
        }
    }

    if cfg.check_addr.is_some() {
        return Ok(Some(cfg));
    }

    if !positionals.is_empty() && cfg.prefix.is_empty() {
        cfg.prefix = positionals[0].clone();
        if positionals.len() > 1 {
            match positionals[1].to_ascii_lowercase().as_str() {
                "true" | "1" | "yes" => cfg.ignore_case = true,
                "false" | "0" | "no" => cfg.ignore_case = false,
                other => {
                    return Err(format!(
                        "unexpected positional argument '{other}' (expected true|false or use flags; try --help)"
                    ));
                }
            }
        }
        if positionals.len() > 2 {
            return Err("too many positional arguments (try --help)".to_string());
        }
    } else if !positionals.is_empty() {
        return Err(format!(
            "unexpected positional argument '{}' (already specified --prefix)",
            positionals[0]
        ));
    }

    if cfg.prefix.is_empty() && cfg.suffix.is_empty() && cfg.contains.is_empty() {
        return Err("specify at least one of --prefix, --suffix, or --contains (try --help)".to_string());
    }

    if cfg.count > 1 && cfg.save_wallet.is_some() {
        return Err("--save-wallet can only be used with --count 1".to_string());
    }

    if let Some(ref p) = cfg.save_wallet {
        if p.exists() && !cfg.force {
            return Err(format!(
                "refusing to overwrite existing wallet file '{}' (pass --force to overwrite)",
                p.display()
            ));
        }
    }

    cfg.prefix = normalize_prefix(cfg.network, &cfg.prefix, cfg.ignore_case)?;
    if !cfg.suffix.is_empty() {
        validate_b58_pattern("suffix", &cfg.suffix, cfg.ignore_case)?;
    }
    if !cfg.contains.is_empty() {
        validate_b58_pattern("contains", &cfg.contains, cfg.ignore_case)?;
    }

    Ok(Some(cfg))
}

fn run_output(
    cfg: &Config,
    found_list: &[(String, [u8; 32])],
    elapsed: Duration,
    total: u64,
) -> Result<(), String> {
    let rate = if elapsed.as_secs_f64() > 0.0 {
        total as f64 / elapsed.as_secs_f64()
    } else {
        0.0
    };

    if !cfg.quiet {
        println!(
            "\n\nFound {} match(es) in {:.2?} ({} checked, {:.0} keys/s)",
            found_list.len(),
            elapsed,
            total,
            rate
        );
    }

    let mut out_text = String::new();
    for (idx, (addr, seed)) in found_list.iter().enumerate() {
        let seed_hex = hex::encode(seed);
        if found_list.len() > 1 {
            println!("\n--- Match #{} ---", idx + 1);
        } else {
            println!();
        }
        println!("Address:  {addr}");
        println!("Seed Hex: {seed_hex}");
        let _ = writeln!(out_text, "{addr} {seed_hex}");
    }

    if let Some(ref out_path) = cfg.out_file {
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(out_path)
            .map_err(|e| format!("failed to open '{}': {e}", out_path.display()))?;
        f.write_all(out_text.as_bytes())
            .map_err(|e| format!("failed to write '{}': {e}", out_path.display()))?;
        if !cfg.quiet {
            println!("\nAppended result(s) to {}", out_path.display());
        }
    }

    if let Some(ref wallet_path) = cfg.save_wallet {
        let (_, seed) = &found_list[0];
        let now_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64;
        let json = build_wallet_json(seed, now_unix);
        fs::write(wallet_path, json)
            .map_err(|e| format!("failed to write wallet file '{}': {e}", wallet_path.display()))?;
        if !cfg.quiet {
            println!("\nSaved wallet file to {}", wallet_path.display());
            println!("Encrypt it immediately after importing into your Vyrion data folder.");
        }
    }

    Ok(())
}

/// Converts a Base58 string (padded to exact 34-char Vyrion address length) into a 25-byte
/// big-endian value. Returns `None` if it overflows 25 bytes (`> [0xFF; 25]`).
fn b58_padded_to_25(prefix: &str, pad_char: char, target_len: usize) -> Option<[u8; 25]> {
    let mut s = String::with_capacity(target_len);
    s.push_str(prefix);
    while s.len() < target_len {
        s.push(pad_char);
    }
    let bytes = bs58::decode(&s).into_vec().ok()?;
    if bytes.len() > 25 {
        return None;
    }
    let mut out = [0u8; 25];
    out[25 - bytes.len()..].copy_from_slice(&bytes);
    Some(out)
}

/// Expands a prefix (optionally case-insensitive) into up to `max_ranges` exact 25-byte
/// `[lo, hi]` numeric ranges for fast GPU prefix rejection before DoubleSHA/Base58.
fn compute_prefix_ranges(
    network: Network,
    prefix: &str,
    ignore_case: bool,
    max_ranges: usize,
) -> Option<Vec<([u8; 25], [u8; 25])>> {
    if prefix.is_empty() {
        return None;
    }
    let (min_b58, max_b58) = version_b58_bounds(network.version());
    if min_b58.len() != max_b58.len() {
        return None;
    }
    let target_len = min_b58.len(); // 34 on both mainnet (70) and testnet (127)
    let min_c = min_b58.as_bytes()[1];
    let max_c = max_b58.as_bytes()[1];
    let min_idx = B58_ALPHABET.iter().position(|&x| x == min_c)?;
    let max_idx = B58_ALPHABET.iter().position(|&x| x == max_c)?;

    let mut min_ver_raw = [0u8; 25];
    min_ver_raw[0] = network.version();
    let mut max_ver_raw = [0xFFu8; 25];
    max_ver_raw[0] = network.version();

    let mut expanded = vec![String::new()];
    for (pos, ch) in prefix.chars().enumerate() {
        let b = ch as u8;
        let mut choices = Vec::with_capacity(2);
        if pos == 0 {
            choices.push(network.leading_char());
        } else if ignore_case && b.is_ascii_alphabetic() {
            let lo = b.to_ascii_lowercase();
            let hi = b.to_ascii_uppercase();
            if is_b58_char(hi) {
                choices.push(hi as char);
            }
            if is_b58_char(lo) && lo != hi {
                choices.push(lo as char);
            }
        } else {
            choices.push(ch);
        }

        if pos == 1 {
            choices.retain(|c| {
                B58_ALPHABET[min_idx..=max_idx].contains(&(*c as u8))
            });
        }

        if choices.is_empty() || expanded.len() * choices.len() > max_ranges {
            return None;
        }
        let mut next = Vec::with_capacity(expanded.len() * choices.len());
        for s in &expanded {
            for &c in &choices {
                let mut ns = s.clone();
                ns.push(c);
                next.push(ns);
            }
        }
        expanded = next;
    }

    let mut ranges = Vec::with_capacity(expanded.len());
    for s in expanded {
        let mut lo = b58_padded_to_25(&s, '1', target_len).unwrap_or(min_ver_raw);
        let mut hi = b58_padded_to_25(&s, 'z', target_len).unwrap_or(max_ver_raw);
        if lo < min_ver_raw {
            lo = min_ver_raw;
        }
        if hi > max_ver_raw {
            hi = max_ver_raw;
        }
        if lo <= hi {
            ranges.push((lo, hi));
        }
    }
    if ranges.is_empty() {
        None
    } else {
        Some(ranges)
    }
}

#[cfg(feature = "cuda")]
mod cuda_backend {
    use super::*;
    use std::ffi::CStr;
    use std::os::raw::{c_char, c_int};

    extern "C" {
        fn vyrion_cuda_init(
            device_id: c_int,
            device_name_buf: *mut c_char,
            name_len: usize,
            out_sms: *mut c_int,
            out_major: *mut c_int,
            out_minor: *mut c_int,
            err_buf: *mut c_char,
            err_len: usize,
        ) -> c_int;

        fn vyrion_cuda_free();

        fn vyrion_cuda_derive_one(
            wallet_seed: *const u8,
            version: u8,
            out_pub: *mut u8,
            out_addr_hash: *mut u8,
            out_addr_b58: *mut u8,
            out_addr_len: *mut u32,
            err_buf: *mut c_char,
            err_len: usize,
        ) -> c_int;

        fn vyrion_cuda_search(
            base_seed: *const u8,
            start_counter: u64,
            batch_keys: u64,
            grid_blocks: u32,
            block_threads: u32,
            version: u8,
            ignore_case: u8,
            prefix: *const u8,
            prefix_len: u32,
            suffix: *const u8,
            suffix_len: u32,
            contains: *const u8,
            contains_len: u32,
            range_lo: *const u8,
            range_hi: *const u8,
            num_ranges: u32,
            out_counters: *mut u64,
            max_hits: u32,
            out_hit_count: *mut u32,
            err_buf: *mut c_char,
            err_len: usize,
        ) -> c_int;
    }

    fn c_err(buf: &[c_char]) -> String {
        unsafe { CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned() }
    }

    pub struct CudaContext {
        pub name: String,
        pub sms: i32,
        pub major: i32,
        pub minor: i32,
    }

    impl CudaContext {
        pub fn init(device_id: i32) -> Result<Self, String> {
            let mut name_buf = vec![0 as c_char; 256];
            let mut err_buf = vec![0 as c_char; 512];
            let mut sms: c_int = 0;
            let mut major: c_int = 0;
            let mut minor: c_int = 0;

            let rc = unsafe {
                vyrion_cuda_init(
                    device_id,
                    name_buf.as_mut_ptr(),
                    name_buf.len(),
                    &mut sms,
                    &mut major,
                    &mut minor,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(format!("CUDA init failed (rc={rc}): {}", c_err(&err_buf)));
            }
            let name = unsafe { CStr::from_ptr(name_buf.as_ptr()).to_string_lossy().into_owned() };
            Ok(Self { name, sms, major, minor })
        }

        pub fn self_test(&self, version: u8) -> Result<(), String> {
            let test_seed = [0x42u8; 32];
            let expected_child = derive_child_seed(&test_seed, 0);
            let expected_pub = ed25519_pubkey(&expected_child);
            let expected_hash = hash_pub(&expected_pub);
            let mut expected_buf = [0u8; MAX_B58_LEN];
            let expected_len = encode_address_buf(&expected_hash, version, &mut expected_buf);

            let mut gpu_pub = [0u8; 32];
            let mut gpu_hash = [0u8; 20];
            let mut gpu_b58 = [0u8; MAX_B58_LEN];
            let mut gpu_len: u32 = 0;
            let mut err_buf = vec![0 as c_char; 512];

            let rc = unsafe {
                vyrion_cuda_derive_one(
                    test_seed.as_ptr(),
                    version,
                    gpu_pub.as_mut_ptr(),
                    gpu_hash.as_mut_ptr(),
                    gpu_b58.as_mut_ptr(),
                    &mut gpu_len,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(format!("GPU self-test launch failed: {}", c_err(&err_buf)));
            }
            if gpu_pub != expected_pub {
                return Err(format!(
                    "GPU self-test pubkey mismatch!\n  GPU: {}\n  CPU: {}",
                    hex::encode(gpu_pub),
                    hex::encode(expected_pub)
                ));
            }
            if gpu_hash != expected_hash {
                return Err(format!(
                    "GPU self-test addr_hash mismatch!\n  GPU: {}\n  CPU: {}",
                    hex::encode(gpu_hash),
                    hex::encode(expected_hash)
                ));
            }
            if &gpu_b58[..gpu_len as usize] != &expected_buf[..expected_len] {
                return Err(format!(
                    "GPU self-test Base58 mismatch!\n  GPU: {}\n  CPU: {}",
                    String::from_utf8_lossy(&gpu_b58[..gpu_len as usize]),
                    String::from_utf8_lossy(&expected_buf[..expected_len])
                ));
            }
            Ok(())
        }
    }

    impl Drop for CudaContext {
        fn drop(&mut self) {
            unsafe { vyrion_cuda_free() };
        }
    }

    pub fn run_gpu(cfg: Config) -> Result<(), String> {
        let version = cfg.network.version();
        let ctx = CudaContext::init(cfg.device)?;
        ctx.self_test(version)?;

        let grid = cfg.grid.unwrap_or((ctx.sms.max(1) as u32) * 8);
        let block = cfg.block;
        let batch_keys = cfg.batch.unwrap_or((grid as u64) * (block as u64) * 8);
        let difficulty = estimate_difficulty(
            cfg.network,
            &cfg.prefix,
            &cfg.suffix,
            &cfg.contains,
            cfg.ignore_case,
        );

        let ranges = if cfg.suffix.is_empty() && cfg.contains.is_empty() {
            compute_prefix_ranges(cfg.network, &cfg.prefix, cfg.ignore_case, 16)
        } else {
            None
        };

        let (lo_flat, hi_flat, num_ranges) = if let Some(ref rs) = ranges {
            let mut lo = Vec::with_capacity(rs.len() * 25);
            let mut hi = Vec::with_capacity(rs.len() * 25);
            for (a, b) in rs {
                lo.extend_from_slice(a);
                hi.extend_from_slice(b);
            }
            (lo, hi, rs.len() as u32)
        } else {
            (Vec::new(), Vec::new(), 0u32)
        };

        if !cfg.quiet {
            let mut desc = Vec::new();
            if !cfg.prefix.is_empty() {
                desc.push(format!("prefix '{}'", cfg.prefix));
            }
            if !cfg.suffix.is_empty() {
                desc.push(format!("suffix '{}'", cfg.suffix));
            }
            if !cfg.contains.is_empty() {
                desc.push(format!("contains '{}'", cfg.contains));
            }
            println!(
                "GPU: {} (sm_{}{}, {} SMs) | grid={} block={} batch={}",
                ctx.name, ctx.major, ctx.minor, ctx.sms, grid, block, batch_keys
            );
            println!(
                "Self-test passed (CPU == GPU bit-for-bit). Fast range filter: {}",
                if num_ranges > 0 {
                    format!("ON ({num_ranges} range(s))")
                } else {
                    "OFF (full Base58 on GPU)".to_string()
                }
            );
            println!(
                "Searching Vyrion {} (version {}) for {}{}...",
                cfg.network.name(),
                version,
                desc.join(" + "),
                if cfg.ignore_case { " (case-insensitive)" } else { "" }
            );
            println!("Est. average difficulty: ~{} keys per match", format_count(difficulty));
        }

        let mut base_seed = [0u8; 32];
        getrandom::getrandom(&mut base_seed).map_err(|e| format!("getrandom failed: {e}"))?;
        let mut start_counter = u64::from_le_bytes(base_seed[24..32].try_into().unwrap());
        let matcher = Matcher::new(&cfg.prefix, &cfg.suffix, &cfg.contains, cfg.ignore_case);

        let max_hits: u32 = 1024;
        let mut hit_counters = vec![0u64; max_hits as usize];
        let mut err_buf = vec![0 as c_char; 512];
        let mut found_list: Vec<(String, [u8; 32])> = Vec::new();
        let mut total_checked: u64 = 0;
        let start = Instant::now();
        let mut last_report = Instant::now();

        let pref_bytes = cfg.prefix.as_bytes();
        let suff_bytes = cfg.suffix.as_bytes();
        let cont_bytes = cfg.contains.as_bytes();

        while (found_list.len() as u64) < cfg.count {
            let mut hit_count: u32 = 0;
            let rc = unsafe {
                vyrion_cuda_search(
                    base_seed.as_ptr(),
                    start_counter,
                    batch_keys,
                    grid,
                    block,
                    version,
                    if cfg.ignore_case { 1 } else { 0 },
                    if pref_bytes.is_empty() { std::ptr::null() } else { pref_bytes.as_ptr() },
                    pref_bytes.len() as u32,
                    if suff_bytes.is_empty() { std::ptr::null() } else { suff_bytes.as_ptr() },
                    suff_bytes.len() as u32,
                    if cont_bytes.is_empty() { std::ptr::null() } else { cont_bytes.as_ptr() },
                    cont_bytes.len() as u32,
                    if lo_flat.is_empty() { std::ptr::null() } else { lo_flat.as_ptr() },
                    if hi_flat.is_empty() { std::ptr::null() } else { hi_flat.as_ptr() },
                    num_ranges,
                    hit_counters.as_mut_ptr(),
                    max_hits,
                    &mut hit_count,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if rc != 0 {
                return Err(format!("CUDA search failed (rc={rc}): {}", c_err(&err_buf)));
            }

            total_checked = total_checked.saturating_add(batch_keys);
            start_counter = start_counter.wrapping_add(batch_keys);

            // Host-side reference verification of every candidate returned by the GPU.
            let mut addr_buf = [0u8; MAX_B58_LEN];
            for &ctr in &hit_counters[..hit_count as usize] {
                let mut seed = base_seed;
                seed[24..32].copy_from_slice(&ctr.to_le_bytes());
                let n = derive_address_from_wallet_seed(&seed, version, &mut addr_buf);
                if matcher.matches(&addr_buf[..n]) {
                    let addr_str = std::str::from_utf8(&addr_buf[..n]).unwrap().to_owned();
                    found_list.push((addr_str, seed));
                    if (found_list.len() as u64) >= cfg.count {
                        break;
                    }
                }
            }

            if !cfg.quiet && (last_report.elapsed() >= Duration::from_secs(1) || (found_list.len() as u64) >= cfg.count) {
                let elapsed = start.elapsed().as_secs_f64();
                let rate = if elapsed > 0.0 { total_checked as f64 / elapsed } else { 0.0 };
                let eta = if rate > 0.0 { format_duration(difficulty / rate) } else { "?".to_string() };
                print!(
                    "\rChecked: {:>12} ({:.0} keys/s) | Elapsed: {} | Est. avg: {}   ",
                    total_checked,
                    rate,
                    format_duration(elapsed),
                    eta
                );
                let _ = io::stdout().flush();
                last_report = Instant::now();
            }
        }

        run_output(&cfg, &found_list, start.elapsed(), total_checked)
    }
}

fn run(cfg: Config) -> Result<(), String> {
    if let Some(ref addr) = cfg.check_addr {
        let ver = cfg.network.version();
        match decode_address(addr, ver) {
            Ok(hash) => {
                println!(
                    "VALID {} address (version {}): {}\nAddrHash: {}",
                    cfg.network.name(),
                    ver,
                    addr.trim(),
                    hex::encode(hash)
                );
                return Ok(());
            }
            Err(e) => return Err(format!("INVALID address: {e}")),
        }
    }

    if cfg.gpu {
        #[cfg(feature = "cuda")]
        {
            return cuda_backend::run_gpu(cfg);
        }
        #[cfg(not(feature = "cuda"))]
        {
            return Err(
                "this build does not include CUDA GPU support (rebuild with: cargo build --release --features cuda)"
                    .to_string(),
            );
        }
    }

    let difficulty = estimate_difficulty(
        cfg.network,
        &cfg.prefix,
        &cfg.suffix,
        &cfg.contains,
        cfg.ignore_case,
    );

    if !cfg.quiet {
        let mut desc = Vec::new();
        if !cfg.prefix.is_empty() {
            desc.push(format!("prefix '{}'", cfg.prefix));
        }
        if !cfg.suffix.is_empty() {
            desc.push(format!("suffix '{}'", cfg.suffix));
        }
        if !cfg.contains.is_empty() {
            desc.push(format!("contains '{}'", cfg.contains));
        }
        println!(
            "Searching Vyrion {} (version {}) for {}{} across {} thread(s)...",
            cfg.network.name(),
            cfg.network.version(),
            desc.join(" + "),
            if cfg.ignore_case { " (case-insensitive)" } else { "" },
            cfg.threads
        );
        println!("Est. average difficulty: ~{} keys per match", format_count(difficulty));
    }

    let matcher = Arc::new(Matcher::new(&cfg.prefix, &cfg.suffix, &cfg.contains, cfg.ignore_case));
    let attempts = Arc::new(AtomicU64::new(0));
    let matches_found = Arc::new(AtomicU64::new(0));
    let done = Arc::new(AtomicBool::new(false));
    let results: Arc<Mutex<Vec<(String, [u8; 32])>>> = Arc::new(Mutex::new(Vec::new()));
    let start = Instant::now();
    let version = cfg.network.version();
    let target_count = cfg.count;

    let mut handles = Vec::with_capacity(cfg.threads);
    for _ in 0..cfg.threads {
        let matcher = Arc::clone(&matcher);
        let attempts = Arc::clone(&attempts);
        let matches_found = Arc::clone(&matches_found);
        let done = Arc::clone(&done);
        let results = Arc::clone(&results);

        handles.push(thread::spawn(move || {
            // Seed each worker with 32 bytes of OS entropy. The last 8 bytes act as a
            // little-endian counter, avoiding getrandom syscall overhead in the hot loop
            // while preserving 192 bits of independent cryptographic entropy per worker.
            let mut seed = [0u8; 32];
            getrandom::getrandom(&mut seed).expect("OS CSPRNG failed");
            let mut counter = u64::from_le_bytes(seed[24..32].try_into().unwrap());
            let mut addr_buf = [0u8; MAX_B58_LEN];
            let mut local_count: u64 = 0;

            while !done.load(Ordering::Relaxed) {
                seed[24..32].copy_from_slice(&counter.to_le_bytes());
                counter = counter.wrapping_add(1);

                let addr_len = derive_address_from_wallet_seed(&seed, version, &mut addr_buf);
                local_count += 1;

                if matcher.matches(&addr_buf[..addr_len]) {
                    let prev = matches_found.fetch_add(1, Ordering::SeqCst);
                    if prev < target_count {
                        let addr_str = std::str::from_utf8(&addr_buf[..addr_len]).unwrap().to_owned();
                        results.lock().unwrap().push((addr_str, seed));
                    }
                    if prev + 1 >= target_count {
                        done.store(true, Ordering::SeqCst);
                        break;
                    }
                }

                if local_count >= BATCH_SIZE {
                    attempts.fetch_add(local_count, Ordering::Relaxed);
                    local_count = 0;
                }
            }

            if local_count > 0 {
                attempts.fetch_add(local_count, Ordering::Relaxed);
            }
        }));
    }

    // Progress reporter loop on main thread.
    let mut last_report = Instant::now();
    while !done.load(Ordering::Relaxed) {
        thread::sleep(Duration::from_millis(100));
        if !cfg.quiet && last_report.elapsed() >= Duration::from_secs(1) {
            let total = attempts.load(Ordering::Relaxed);
            let elapsed = start.elapsed().as_secs_f64();
            let rate = if elapsed > 0.0 { total as f64 / elapsed } else { 0.0 };
            let eta = if rate > 0.0 { format_duration(difficulty / rate) } else { "?".to_string() };
            print!(
                "\rChecked: {:>12} ({:.0} keys/s) | Elapsed: {} | Est. avg: {}   ",
                total,
                rate,
                format_duration(elapsed),
                eta
            );
            let _ = io::stdout().flush();
            last_report = Instant::now();
        }
    }

    for h in handles {
        let _ = h.join();
    }

    let elapsed = start.elapsed();
    let total = attempts.load(Ordering::Relaxed);
    let found_list = results.lock().unwrap();

    run_output(&cfg, &found_list, elapsed, total)
}

fn main() {
    match parse_args(std::env::args().skip(1)) {
        Ok(None) => {}
        Ok(Some(cfg)) => {
            if let Err(e) = run(cfg) {
                eprintln!("ERROR: {e}");
                std::process::exit(1);
            }
        }
        Err(e) => {
            eprintln!("ERROR: {e}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base58_vector_matches_go() {
        // From node/internal/blockchain/encoding_test.go TestBase58RoundTrip
        assert_eq!(bs58::encode(b"hello world").into_string(), "StV1DL6CwTryKyV");
    }

    #[test]
    fn mainnet_known_addresses_validate() {
        // From node/internal/blockchain/params.go & hybrid_test.go
        for addr in [
            "VXuG3Km3Y4PAx5FYHUUxY2QyTS8jwpQa75",
            "VHs8buiDnzX7htNPKdvDyczCwZGMCuRMHJ",
            "VF3oyKuXULuH7EAVfbumr6QaDfRnQ2fudm",
            "VGMif76x9B8oVXB79N3A4PnqrWsQdsoKr1",
            "VNYi48kyv74KrpqeRysmiPT6eSKpUAkQ7c",
        ] {
            let h = decode_address(addr, MAINNET_VERSION).expect("valid mainnet address");
            assert_eq!(encode_address(&h, MAINNET_VERSION), addr);
            assert!(decode_address(addr, TESTNET_VERSION).is_err());
        }
    }

    #[test]
    fn typo_rejected() {
        assert!(decode_address("VXuG3Km3Y4PAx5FYHUUxY2QyTS8jwpQa76", MAINNET_VERSION).is_err());
    }

    #[test]
    fn hybrid_known_answer_matches_ed25519_and_hash() {
        // From node/internal/blockchain/hybrid_test.go TestHybridKnownAnswers
        let seed_hash = Sha256::digest(b"vyrion hybrid known answer");
        let mut seed = [0u8; 32];
        seed.copy_from_slice(&seed_hash);
        let pk = ed25519_pubkey(&seed);
        let slh_pub = hex::decode("c0b96b15f340e2c0257a0317842dbe5b286976ce927c420372de68141b5fdc4e").unwrap();
        let mut hybrid_input = Vec::with_capacity(128);
        hybrid_input.extend_from_slice(b"VYRION/HYBRID/ED25519+SLH-DSA-SHA2-128s/v1");
        hybrid_input.extend_from_slice(&pk);
        hybrid_input.extend_from_slice(&slh_pub);
        let h = Sha256::digest(&hybrid_input);
        let mut addr_hash = [0u8; 20];
        addr_hash.copy_from_slice(&h[..20]);
        assert_eq!(
            encode_address(&addr_hash, MAINNET_VERSION),
            "VNYi48kyv74KrpqeRysmiPT6eSKpUAkQ7c"
        );
    }

    #[test]
    fn wallet_seed_derivation_and_json_consistent() {
        let seed = [0x42u8; 32];
        let mut buf = [0u8; MAX_B58_LEN];
        let n = derive_address_from_wallet_seed(&seed, MAINNET_VERSION, &mut buf);
        let addr = std::str::from_utf8(&buf[..n]).unwrap();
        assert!(addr.starts_with('V'));
        assert!(decode_address(addr, MAINNET_VERSION).is_ok());

        let t_n = derive_address_from_wallet_seed(&seed, TESTNET_VERSION, &mut buf);
        let t_addr = std::str::from_utf8(&buf[..t_n]).unwrap();
        assert!(t_addr.starts_with('t'));
        assert!(decode_address(t_addr, TESTNET_VERSION).is_ok());

        // Verify JSON contains exact expected fields and pubkey matches address #0.
        let json = build_wallet_json(&seed, 1_700_000_000);
        let child0_pub = hex::encode(ed25519_pubkey(&derive_child_seed(&seed, 0)));
        assert!(json.contains("\"version\": 1"));
        assert!(json.contains("\"encrypted\": false"));
        assert!(json.contains(&hex::encode(seed)));
        assert!(json.contains(&child0_pub));
        assert!(json.contains("\"address_book\": []"));
        assert!(json.contains("\"tx_labels\": {}"));
    }

    #[test]
    fn prefix_normalization_and_validation() {
        assert_eq!(normalize_prefix(Network::Mainnet, "WoLf", false).unwrap(), "VWoLf");
        assert_eq!(normalize_prefix(Network::Mainnet, "VWoLf", false).unwrap(), "VWoLf");
        assert_eq!(normalize_prefix(Network::Testnet, "Lab", false).unwrap(), "tLab");
        assert_eq!(normalize_prefix(Network::Testnet, "tLab", false).unwrap(), "tLab");
        // Lowercase 'l' is invalid Base58 (case-sensitive), but allowed case-insensitively ('L' is valid).
        assert!(normalize_prefix(Network::Mainnet, "Wolf", false).is_err());
        assert_eq!(normalize_prefix(Network::Mainnet, "Wolf", true).unwrap(), "VWolf");
        assert!(normalize_prefix(Network::Mainnet, "000", false).is_err());
        assert!(normalize_prefix(Network::Mainnet, "OAI", false).is_err());
        assert!(normalize_prefix(Network::Mainnet, "III", false).is_err());
        assert!(normalize_prefix(Network::Mainnet, "lll", false).is_err());
        // Case-insensitive allows 'o'/'i'/'l' since 'o'/'i'/'L' exist in Base58, while '0' never does.
        assert!(normalize_prefix(Network::Mainnet, "Ao", true).is_ok());
        assert!(normalize_prefix(Network::Mainnet, "o", true).is_err()); // 2nd char on mainnet is uppercase/digits
        assert!(normalize_prefix(Network::Mainnet, "0", true).is_err());
    }

    #[test]
    fn version_bounds_sane() {
        let (min_m, max_m) = version_b58_bounds(MAINNET_VERSION);
        let (min_t, max_t) = version_b58_bounds(TESTNET_VERSION);
        println!("mainnet bounds: {min_m} .. {max_m}");
        println!("testnet bounds: {min_t} .. {max_t}");
        assert!(min_m.starts_with('V') && max_m.starts_with('V'));
        assert!(min_t.starts_with('t') && max_t.starts_with('t'));
        // Verify impossible 2nd char on mainnet is rejected.
        assert!(normalize_prefix(Network::Mainnet, "V1", false).is_err());
    }

    #[test]
    fn matcher_modes() {
        let addr = b"VWolf123456789abcdefghijkmnopqrst";
        assert!(Matcher::new("VWolf", "", "", false).matches(addr));
        assert!(!Matcher::new("Vwolf", "", "", false).matches(addr));
        assert!(Matcher::new("Vwolf", "", "", true).matches(addr));
        assert!(Matcher::new("", "rst", "", false).matches(addr));
        assert!(Matcher::new("", "", "9abc", false).matches(addr));
        assert!(Matcher::new("VWolf", "RST", "9ABC", true).matches(addr));
    }

    #[test]
    fn prefix_ranges_cover_known_addresses() {
        let known = "VXuG3Km3Y4PAx5FYHUUxY2QyTS8jwpQa75";
        let raw_vec = bs58::decode(known).into_vec().unwrap();
        let raw: [u8; 25] = raw_vec.try_into().unwrap();
        let rs = compute_prefix_ranges(Network::Mainnet, "VXuG", false, 16).unwrap();
        assert_eq!(rs.len(), 1);
        assert!(raw >= rs[0].0 && raw <= rs[0].1);

        let other_vec = bs58::decode("VHs8buiDnzX7htNPKdvDyczCwZGMCuRMHJ").into_vec().unwrap();
        let other: [u8; 25] = other_vec.try_into().unwrap();
        assert!(!(other >= rs[0].0 && other <= rs[0].1));

        // Case-insensitive expansion covers VAi, VAi -> 2 ranges (since A at pos 1 is only valid uppercase).
        let rs_ci = compute_prefix_ranges(Network::Mainnet, "VAi", true, 16).unwrap();
        assert!(rs_ci.len() >= 1 && rs_ci.len() <= 2);
    }
}
