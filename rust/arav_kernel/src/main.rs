//! ARAV Rust Streaming Kernel
//!
//! Provides high-throughput, constant-memory streaming primitives used by ARAV's
//! Data Intelligence Engine:
//!   1. `sha256 <file>` — Streaming RFC 6234 SHA-256 content fingerprint (64 KiB buffer).
//!   2. `moments <file> <col_index>` — Single-pass Pebay/Welford online moments
//!      (count, missing, mean, variance, std, skewness, kurtosis, min, max) over CSV columns.
//!
//! Zero external crate dependencies for deterministic offline builds and auditable security.

use std::env;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::process;

// --- Pure-std RFC 6234 SHA-256 ---

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffer_len: usize,
    total_bits: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buffer: [0u8; 64],
            buffer_len: 0,
            total_bits: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        let deltas = [a, b, c, d, e, f, g, h];
        for i in 0..8 {
            self.state[i] = self.state[i].wrapping_add(deltas[i]);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buffer_len > 0 {
            let take = (64 - self.buffer_len).min(data.len());
            self.buffer[self.buffer_len..self.buffer_len + take].copy_from_slice(&data[..take]);
            self.buffer_len += take;
            data = &data[take..];
            if self.buffer_len == 64 {
                let block = self.buffer;
                self.compress(&block);
                self.buffer_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: [u8; 64] = data[..64].try_into().unwrap();
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buffer[..data.len()].copy_from_slice(data);
            self.buffer_len = data.len();
        }
    }

    fn finalize(mut self) -> String {
        let total_bits = self.total_bits;
        self.buffer[self.buffer_len] = 0x80;
        self.buffer_len += 1;
        if self.buffer_len > 56 {
            for b in &mut self.buffer[self.buffer_len..64] {
                *b = 0;
            }
            let block = self.buffer;
            self.compress(&block);
            self.buffer = [0u8; 64];
            self.buffer_len = 0;
        } else {
            for b in &mut self.buffer[self.buffer_len..56] {
                *b = 0;
            }
        }
        self.buffer[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let block = self.buffer;
        self.compress(&block);

        let mut hex = String::with_capacity(64);
        for word in self.state {
            hex.push_str(&format!("{:08x}", word));
        }
        hex
    }
}

pub fn sha256_file(path: &str) -> io::Result<(String, u64)> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    let mut total_bytes: u64 = 0;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total_bytes += n as u64;
    }
    Ok((hasher.finalize(), total_bytes))
}

// --- Single-Pass Online Statistical Moments (Pebay 2008 / Terriberry) ---

#[derive(Debug, Default, Clone)]
pub struct OnlineMoments {
    pub count: u64,
    pub missing: u64,
    pub mean: f64,
    pub m2: f64,
    pub m3: f64,
    pub m4: f64,
    pub min: f64,
    pub max: f64,
}

impl OnlineMoments {
    pub fn new() -> Self {
        Self {
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            ..Default::default()
        }
    }

    pub fn push(&mut self, x: f64) {
        if !x.is_finite() {
            self.missing += 1;
            return;
        }
        let n1 = self.count as f64;
        self.count += 1;
        let n = self.count as f64;
        if x < self.min {
            self.min = x;
        }
        if x > self.max {
            self.max = x;
        }
        let delta = x - self.mean;
        let delta_n = delta / n;
        let delta_n2 = delta_n * delta_n;
        let term1 = delta * delta_n * n1;
        self.mean += delta_n;
        self.m4 += term1 * delta_n2 * (n * n - 3.0 * n + 3.0)
            + 6.0 * delta_n2 * self.m2
            - 4.0 * delta_n * self.m3;
        self.m3 += term1 * delta_n * (n - 2.0) - 3.0 * delta_n * self.m2;
        self.m2 += term1;
    }

    pub fn variance(&self) -> f64 {
        if self.count < 2 {
            0.0
        } else {
            self.m2 / ((self.count - 1) as f64)
        }
    }

    pub fn std(&self) -> f64 {
        self.variance().sqrt()
    }

    pub fn skewness(&self) -> f64 {
        if self.count < 3 || self.m2 == 0.0 {
            0.0
        } else {
            let n = self.count as f64;
            (n.sqrt() * self.m3) / self.m2.powf(1.5)
        }
    }

    pub fn excess_kurtosis(&self) -> f64 {
        if self.count < 4 || self.m2 == 0.0 {
            0.0
        } else {
            let n = self.count as f64;
            (n * self.m4) / (self.m2 * self.m2) - 3.0
        }
    }
}

pub fn stream_csv_moments(path: &str, col_index: usize) -> io::Result<OnlineMoments> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut moments = OnlineMoments::new();
    for (line_idx, line) in reader.lines().enumerate() {
        let line = line?;
        if line_idx == 0 {
            continue; // skip header
        }
        if line.trim().is_empty() {
            continue;
        }
        if let Some(cell) = line.split(',').nth(col_index) {
            let trimmed = cell.trim().trim_matches('"');
            if trimmed.is_empty() {
                moments.missing += 1;
            } else if let Ok(v) = trimmed.parse::<f64>() {
                moments.push(v);
            } else {
                moments.missing += 1;
            }
        } else {
            moments.missing += 1;
        }
    }
    Ok(moments)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage:\n  arav_kernel sha256 <file>\n  arav_kernel moments <csv_file> <col_index>");
        process::exit(2);
    }

    match args[1].as_str() {
        "sha256" => match sha256_file(&args[2]) {
            Ok((digest, bytes)) => {
                println!(
                    "{{\"sha256\":\"{}\",\"bytes\":{},\"engine\":\"rust_arav_kernel\"}}",
                    digest, bytes
                );
            }
            Err(e) => {
                eprintln!("Error: {}", e);
                process::exit(1);
            }
        },
        "moments" => {
            if args.len() < 4 {
                eprintln!("Usage: arav_kernel moments <csv_file> <col_index>");
                process::exit(2);
            }
            let col_idx: usize = args[3].parse().unwrap_or_else(|_| {
                eprintln!("Invalid column index");
                process::exit(2);
            });
            match stream_csv_moments(&args[2], col_idx) {
                Ok(m) => {
                    let min_v = if m.count > 0 { m.min } else { 0.0 };
                    let max_v = if m.count > 0 { m.max } else { 0.0 };
                    println!(
                        "{{\"count\":{},\"missing\":{},\"mean\":{:.10},\"variance\":{:.10},\"std\":{:.10},\"skewness\":{:.10},\"excess_kurtosis\":{:.10},\"min\":{:.10},\"max\":{:.10},\"engine\":\"rust_arav_kernel\"}}",
                        m.count,
                        m.missing,
                        m.mean,
                        m.variance(),
                        m.std(),
                        m.skewness(),
                        m.excess_kurtosis(),
                        min_v,
                        max_v
                    );
                }
                Err(e) => {
                    eprintln!("Error: {}", e);
                    process::exit(1);
                }
            }
        }
        other => {
            eprintln!("Unknown subcommand: {}", other);
            process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sha256_known_vectors() {
        let mut h = Sha256::new();
        h.update(b"");
        assert_eq!(
            h.finalize(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );

        let mut h2 = Sha256::new();
        h2.update(b"abc");
        assert_eq!(
            h2.finalize(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn test_online_moments_accuracy() {
        let vals = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        let mut m = OnlineMoments::new();
        for v in vals {
            m.push(v);
        }
        assert_eq!(m.count, 8);
        assert!((m.mean - 5.0).abs() < 1e-12);
        // Sample variance = 32 / 7 = 4.5714285714...
        assert!((m.variance() - (32.0 / 7.0)).abs() < 1e-10);
        assert!((m.min - 2.0).abs() < 1e-12);
        assert!((m.max - 9.0).abs() < 1e-12);
    }
}
