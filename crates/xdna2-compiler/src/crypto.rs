// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust RFC 6234 SHA-256 / SHA-512, RFC 8032 Ed25519 verification,
//! and fail-closed signed receipt verification for `pjrt-xdna2-receipt/v1`.
//!
//! Zero external crate dependencies: fast, offline-auditable, and Miri-clean.

use std::fmt;

/// Domain prefix matching `scripts/receipt_bind.py`.
pub const RECEIPT_SIGNATURE_DOMAIN: &str = "pjrt-xdna2-rs:receipt:v1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CryptoError {
    InvalidHex,
    InvalidLength,
    InvalidPublicKey,
    InvalidSignature,
    ReceiptFormat(String),
    PayloadHashMismatch,
    ArtifactHashMismatch,
    PublicKeyMismatch,
}

impl fmt::Display for CryptoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CryptoError::InvalidHex => write!(f, "invalid hexadecimal encoding"),
            CryptoError::InvalidLength => write!(f, "invalid cryptographic key/signature length"),
            CryptoError::InvalidPublicKey => write!(f, "invalid Ed25519 public key point"),
            CryptoError::InvalidSignature => write!(f, "Ed25519 signature verification failed"),
            CryptoError::ReceiptFormat(msg) => write!(f, "malformed receipt envelope: {msg}"),
            CryptoError::PayloadHashMismatch => write!(f, "receipt payload_sha256 mismatch"),
            CryptoError::ArtifactHashMismatch => write!(f, "artifact SHA-256 mismatch"),
            CryptoError::PublicKeyMismatch => write!(f, "receipt public key does not match pinned key"),
        }
    }
}

impl std::error::Error for CryptoError {}

pub fn hex_encode(bytes: &[u8]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(LUT[(b >> 4) as usize] as char);
        out.push(LUT[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn hex_decode(s: &str) -> Result<Vec<u8>, CryptoError> {
    if !s.len().is_multiple_of(2) {
        return Err(CryptoError::InvalidHex);
    }
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes.as_chunks::<2>().0 {
        let hi = hex_nibble(chunk[0])?;
        let lo = hex_nibble(chunk[1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8, CryptoError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(CryptoError::InvalidHex),
    }
}

// ============================================================================
// RFC 6234 SHA-256
// ============================================================================

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut padded = Vec::with_capacity((data.len() + 9).div_ceil(64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for block in padded.as_chunks::<64>().0 {
        for (i, chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub fn sha256_hex(data: &[u8]) -> String {
    hex_encode(&sha256(data))
}

// ============================================================================
// RFC 6234 SHA-512 (used by RFC 8032 Ed25519)
// ============================================================================

const SHA512_K: [u64; 80] = [
    0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfec4d3b2f, 0xe9b5dba58189dbbc,
    0x3956c25bf348b538, 0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118,
    0xd807aa98a3030242, 0x12835b0145706fbe, 0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f, 0x80deb1fe3b1696b1, 0x9bdc06a725c71235, 0xc19bf174cf692694,
    0xe49b69c19ef14ad2, 0xefbe4786384f25e3, 0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65,
    0x2de92c6f592b0275, 0x4a7484aa6ea6e483, 0x5cb0a9dcbd41fbd4, 0x76f988da831153b5,
    0x983e5152ee66dfab, 0xa831c66d2db43210, 0xb00327c898fb213f, 0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2, 0xd5a79147930aa725, 0x06ca6351e003826f, 0x142929670a0e6e70,
    0x27b70a8546d22ffc, 0x2e1b21385c26c926, 0x4d2c6dfc5ac42aed, 0x53380d139d95b3df,
    0x650a73548baf63de, 0x766a0abb3c77b2a8, 0x81c2c92e47edaee6, 0x92722c851482353b,
    0xa2bfe8a14cf10364, 0xa81a664bbc423001, 0xc24b8b70d0f89791, 0xc76c51a30654be30,
    0xd192e819d6ef5218, 0xd69906245565a910, 0xf40e35855771202a, 0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8, 0x1e376c085141ab53, 0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5b9cca4f7763e373, 0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x8cc702081a6439ec,
    0x90befffa23631e28, 0xa4506cebde82bde9, 0xbef9a3f7b2c67915, 0xc67178f2e372532b,
    0xca273eceea26619c, 0xd186b8c721c0c207, 0xeada7dd6cde0eb1e, 0xf57d4f7fee6ed178,
    0x06f067aa72176fba, 0x0a637dc5a2c898a6, 0x113f9804bef90dae, 0x1b710b35131c471b,
    0x28db77f523047d84, 0x32caab7b40c72493, 0x3c9ebe0a15c9bebc, 0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6, 0x597f299cfc657e2a, 0x5fcb6fab3ad6faec, 0x6c44198c4a475817,
];

pub fn sha512(slices: &[&[u8]]) -> [u8; 64] {
    let mut h: [u64; 8] = [
        0x6a09e667f3bcc908, 0xbb67ae8584caa73b, 0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1,
        0x510e527fade682d1, 0x9b05688c2b3e6c1f, 0x1f83d9abfb41bd6b, 0x5be0cd19137e2179,
    ];
    let total_len: usize = slices.iter().map(|s| s.len()).sum();
    let bit_len = (total_len as u128) * 8;
    let mut padded = Vec::with_capacity((total_len + 17).div_ceil(128) * 128);
    for s in slices {
        padded.extend_from_slice(s);
    }
    padded.push(0x80);
    while (padded.len() % 128) != 112 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u64; 80];
    for block in padded.as_chunks::<128>().0 {
        for (i, chunk) in block.as_chunks::<8>().0.iter().enumerate() {
            w[i] = u64::from_be_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA512_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 64];
    for (i, word) in h.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&word.to_be_bytes());
    }
    out
}

// ============================================================================
// RFC 8032 Ed25519 Signature Verification (GF(2^255 - 19))
// ============================================================================

/// Canonical field element modulo `p = 2^255 - 19` in 4 little-endian `u64` limbs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Fe([u64; 4]);

const P: [u64; 4] = [
    0xffff_ffff_ffff_ffed,
    0xffff_ffff_ffff_ffff,
    0xffff_ffff_ffff_ffff,
    0x7fff_ffff_ffff_ffff,
];

/// Curve order `L = 2^252 + 27742317777372353535851937790883648493` (little-endian limbs).
const L_ORDER: [u64; 4] = [
    0x5812_631a_5cf5_d3ed,
    0x14de_f9de_a2f7_9cd6,
    0x0000_0000_0000_0000,
    0x1000_0000_0000_0000,
];

/// `d = -121665 / 121666 mod p`.
const EDWARDS_D: Fe = Fe([
    0x75eb_4dca_1359_78a3,
    0x0070_0a4d_4141_d8ab,
    0x8cc7_4079_7779_e898,
    0x5203_6cee_2b6f_fe73,
]);

/// `sqrt(-1) = 2^((p-1)/4) mod p`.
const SQRT_M1: Fe = Fe([
    0xc4ee_1b27_4a0e_a0b0,
    0x2f43_1806_ad2f_e478,
    0x2b4d_0099_3dfb_d7a7,
    0x2b83_2480_4fc1_df0b,
]);

/// Base point `B = (Bx, By)` on Ed25519.
const BASE_X: Fe = Fe([
    0xc956_2d60_8f25_d51a,
    0x692c_c760_9525_a7b2,
    0xc0a4_e231_fdd6_dc5c,
    0x2169_36d3_cd6e_53fe,
]);

const BASE_Y: Fe = Fe([
    0x6666_6666_6666_6658,
    0x6666_6666_6666_6666,
    0x6666_6666_6666_6666,
    0x6666_6666_6666_6666,
]);

fn limbs_ge(a: [u64; 4], b: [u64; 4]) -> bool {
    for i in (0..4).rev() {
        if a[i] != b[i] {
            return a[i] > b[i];
        }
    }
    true
}

fn limbs_sub(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let mut out = [0u64; 4];
    let mut borrow: u128 = 0;
    for i in 0..4 {
        let av = a[i] as u128;
        let bv = (b[i] as u128) + borrow;
        if av >= bv {
            out[i] = (av - bv) as u64;
            borrow = 0;
        } else {
            out[i] = ((1u128 << 64) + av - bv) as u64;
            borrow = 1;
        }
    }
    out
}

fn limbs_from_le_bytes(b: &[u8; 32]) -> [u64; 4] {
    [
        u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
        u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
        u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]),
        u64::from_le_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]),
    ]
}

impl Fe {
    const ZERO: Fe = Fe([0, 0, 0, 0]);
    const ONE: Fe = Fe([1, 0, 0, 0]);

    fn reduce_once(mut limbs: [u64; 4]) -> Fe {
        if limbs_ge(limbs, P) {
            limbs = limbs_sub(limbs, P);
        }
        if limbs_ge(limbs, P) {
            limbs = limbs_sub(limbs, P);
        }
        Fe(limbs)
    }

    fn add(self, rhs: Fe) -> Fe {
        let mut out = [0u64; 4];
        let mut carry: u128 = 0;
        for i in 0..4 {
            let sum = (self.0[i] as u128) + (rhs.0[i] as u128) + carry;
            out[i] = sum as u64;
            carry = sum >> 64;
        }
        // If carry == 1, add 2^256 ≡ 38 (mod p)
        if carry != 0 {
            let mut c: u128 = carry * 38;
            for limb in &mut out {
                let s = (*limb as u128) + c;
                *limb = s as u64;
                c = s >> 64;
            }
        }
        Self::reduce_once(out)
    }

    fn sub(self, rhs: Fe) -> Fe {
        if limbs_ge(self.0, rhs.0) {
            Self::reduce_once(limbs_sub(self.0, rhs.0))
        } else {
            // self + p - rhs
            let diff = limbs_sub(rhs.0, self.0);
            Self::reduce_once(limbs_sub(P, diff))
        }
    }

    fn neg(self) -> Fe {
        if self == Fe::ZERO {
            Fe::ZERO
        } else {
            Fe(limbs_sub(P, self.0))
        }
    }

    fn mul(self, rhs: Fe) -> Fe {
        let mut t = [0u128; 8];
        for i in 0..4 {
            let mut carry: u128 = 0;
            for j in 0..4 {
                let prod = (self.0[i] as u128) * (rhs.0[j] as u128) + t[i + j] + carry;
                t[i + j] = prod & 0xffff_ffff_ffff_ffff;
                carry = prod >> 64;
            }
            t[i + 4] += carry;
        }
        // Reduce upper 4 limbs via 2^256 ≡ 38 (mod p)
        let mut r = [0u64; 4];
        let mut carry: u128 = 0;
        for i in 0..4 {
            let acc = t[i] + t[i + 4] * 38 + carry;
            r[i] = acc as u64;
            carry = acc >> 64;
        }
        // Reduce remaining carry * 38
        let mut c2 = carry * 38;
        for limb in &mut r {
            let acc = (*limb as u128) + c2;
            *limb = acc as u64;
            c2 = acc >> 64;
        }
        if c2 != 0 {
            let mut c3 = c2 * 38;
            for limb in &mut r {
                let acc = (*limb as u128) + c3;
                *limb = acc as u64;
                c3 = acc >> 64;
            }
        }
        Self::reduce_once(r)
    }

    fn square(self) -> Fe {
        self.mul(self)
    }

    /// Raises `self` to `exp` (little-endian 256-bit exponent).
    fn pow(self, exp: [u64; 4]) -> Fe {
        let mut res = Fe::ONE;
        let mut base = self;
        for limb in exp {
            for bit in 0..64 {
                if (limb >> bit) & 1 == 1 {
                    res = res.mul(base);
                }
                base = base.square();
            }
        }
        res
    }

    fn is_odd(self) -> bool {
        (self.0[0] & 1) == 1
    }
}

#[derive(Clone, Copy)]
struct ExtPoint {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

impl ExtPoint {
    fn identity() -> Self {
        Self {
            x: Fe::ZERO,
            y: Fe::ONE,
            z: Fe::ONE,
            t: Fe::ZERO,
        }
    }

    fn basepoint() -> Self {
        Self {
            x: BASE_X,
            y: BASE_Y,
            z: Fe::ONE,
            t: BASE_X.mul(BASE_Y),
        }
    }

    fn decompress(bytes: &[u8; 32]) -> Option<Self> {
        let sign = (bytes[31] >> 7) & 1;
        let mut y_bytes = *bytes;
        y_bytes[31] &= 0x7f;
        let y_limbs = limbs_from_le_bytes(&y_bytes);
        if limbs_ge(y_limbs, P) {
            return None;
        }
        let y = Fe(y_limbs);
        let y2 = y.square();
        let u = y2.sub(Fe::ONE);
        let v = EDWARDS_D.mul(y2).add(Fe::ONE);

        // (p - 5) / 8 = 2^252 - 3
        const P_MINUS_5_DIV_8: [u64; 4] = [
            0xffff_ffff_ffff_fffd,
            0xffff_ffff_ffff_ffff,
            0xffff_ffff_ffff_ffff,
            0x0fff_ffff_ffff_ffff,
        ];
        let v3 = v.square().mul(v);
        let v7 = v3.square().mul(v);
        let mut x = u.mul(v3).mul(u.mul(v7).pow(P_MINUS_5_DIV_8));

        let check = v.mul(x.square());
        if check != u {
            if check == u.neg() {
                x = x.mul(SQRT_M1);
            } else {
                return None;
            }
        }
        if x == Fe::ZERO && sign == 1 {
            return None;
        }
        if (x.is_odd() as u8) != sign {
            x = x.neg();
        }
        Some(Self {
            x,
            y,
            z: Fe::ONE,
            t: x.mul(y),
        })
    }

    /// Unified Edwards extended-coordinate addition (RFC 8032 §5.1.4).
    fn add(self, q: Self) -> Self {
        let a = self.y.sub(self.x).mul(q.y.sub(q.x));
        let b = self.y.add(self.x).mul(q.y.add(q.x));
        let c = self.t.mul(Fe([2, 0, 0, 0])).mul(EDWARDS_D).mul(q.t);
        let d = self.z.mul(Fe([2, 0, 0, 0])).mul(q.z);
        let e = b.sub(a);
        let f = d.sub(c);
        let g = d.add(c);
        let h = b.add(a);
        Self {
            x: e.mul(f),
            y: g.mul(h),
            t: e.mul(h),
            z: f.mul(g),
        }
    }

    fn scalar_mul(self, scalar_limbs: [u64; 4]) -> Self {
        let mut acc = Self::identity();
        let mut cur = self;
        for limb in scalar_limbs {
            for bit in 0..64 {
                if (limb >> bit) & 1 == 1 {
                    acc = acc.add(cur);
                }
                cur = cur.add(cur);
            }
        }
        acc
    }

    fn eq_projective(self, other: Self) -> bool {
        self.x.mul(other.z) == other.x.mul(self.z) && self.y.mul(other.z) == other.y.mul(self.z)
    }
}

/// Reduces a 512-bit little-endian integer `h` modulo `L_ORDER` via binary shift-subtract.
fn reduce_512_mod_l(h: &[u8; 64]) -> [u64; 4] {
    let mut rem = [0u64; 4];
    for byte_idx in (0..64).rev() {
        let byte = h[byte_idx];
        for bit_idx in (0..8).rev() {
            // rem = (rem << 1) | bit
            let mut carry = ((byte >> bit_idx) & 1) as u64;
            for limb in &mut rem {
                let next_carry = *limb >> 63;
                *limb = (*limb << 1) | carry;
                carry = next_carry;
            }
            if carry != 0 || limbs_ge(rem, L_ORDER) {
                rem = limbs_sub(rem, L_ORDER);
            }
        }
    }
    rem
}

/// Verifies an RFC 8032 Ed25519 signature (`[u8; 64]`) under `public_key` (`[u8; 32]`).
pub fn ed25519_verify(
    public_key: &[u8; 32],
    message: &[u8],
    signature: &[u8; 64],
) -> Result<(), CryptoError> {
    let mut r_bytes = [0u8; 32];
    let mut s_bytes = [0u8; 32];
    r_bytes.copy_from_slice(&signature[..32]);
    s_bytes.copy_from_slice(&signature[32..]);

    let s_limbs = limbs_from_le_bytes(&s_bytes);
    if limbs_ge(s_limbs, L_ORDER) {
        return Err(CryptoError::InvalidSignature);
    }

    let a_pt = ExtPoint::decompress(public_key).ok_or(CryptoError::InvalidPublicKey)?;
    let r_pt = ExtPoint::decompress(&r_bytes).ok_or(CryptoError::InvalidSignature)?;

    let h = sha512(&[&r_bytes, public_key, message]);
    let k_limbs = reduce_512_mod_l(&h);

    let lhs = ExtPoint::basepoint().scalar_mul(s_limbs);
    let rhs = r_pt.add(a_pt.scalar_mul(k_limbs));
    if lhs.eq_projective(rhs) {
        Ok(())
    } else {
        Err(CryptoError::InvalidSignature)
    }
}

// ============================================================================
// Fail-Closed Signed Receipt Verifier (interoperates with `scripts/receipt_bind.py`)
// ============================================================================

/// Verifies a canonical-JSON signed receipt produced by `scripts/receipt_bind.py`
/// against raw artifact bytes and an optional pinned Ed25519 public key (hex).
pub fn verify_signed_receipt_json(
    receipt_json: &str,
    artifact_bytes: &[u8],
    expected_public_key_hex: Option<&str>,
) -> Result<String, CryptoError> {
    let trimmed = receipt_json.trim();
    let payload_slice = extract_json_object_field(trimmed, "\"payload\":")?;
    let payload_sha_str = extract_json_string_field(trimmed, "\"payload_sha256\":\"")?;
    let sig_domain = extract_json_string_field(trimmed, "\"domain\":\"")?;
    let sig_alg = extract_json_string_field(trimmed, "\"algorithm\":\"")?;
    let pub_hex = extract_json_string_field(trimmed, "\"public_key_hex\":\"")?;
    let sig_hex = extract_json_string_field(trimmed, "\"signature_hex\":\"")?;
    let artifact_sha_str = extract_json_string_field(payload_slice, "\"sha256\":\"")?;

    if sig_alg != "Ed25519" {
        return Err(CryptoError::ReceiptFormat(format!(
            "unsupported signature algorithm: {sig_alg}"
        )));
    }
    if sig_domain != RECEIPT_SIGNATURE_DOMAIN {
        return Err(CryptoError::ReceiptFormat(format!(
            "unexpected signature domain: {sig_domain}"
        )));
    }
    if let Some(pinned) = expected_public_key_hex {
        if !pub_hex.eq_ignore_ascii_case(pinned) {
            return Err(CryptoError::PublicKeyMismatch);
        }
    }

    let computed_payload_sha = sha256_hex(payload_slice.as_bytes());
    if computed_payload_sha != payload_sha_str {
        return Err(CryptoError::PayloadHashMismatch);
    }

    let pub_vec = hex_decode(pub_hex)?;
    let sig_vec = hex_decode(sig_hex)?;
    let pub_arr: [u8; 32] = pub_vec.try_into().map_err(|_| CryptoError::InvalidLength)?;
    let sig_arr: [u8; 64] = sig_vec.try_into().map_err(|_| CryptoError::InvalidLength)?;

    let mut msg = Vec::with_capacity(RECEIPT_SIGNATURE_DOMAIN.len() + 1 + payload_slice.len());
    msg.extend_from_slice(RECEIPT_SIGNATURE_DOMAIN.as_bytes());
    msg.push(b'\n');
    msg.extend_from_slice(payload_slice.as_bytes());

    ed25519_verify(&pub_arr, &msg, &sig_arr)?;

    let computed_artifact_sha = sha256_hex(artifact_bytes);
    if computed_artifact_sha != artifact_sha_str {
        return Err(CryptoError::ArtifactHashMismatch);
    }

    Ok(computed_artifact_sha)
}

fn extract_json_string_field<'a>(src: &'a str, key_prefix: &str) -> Result<&'a str, CryptoError> {
    let start = src
        .find(key_prefix)
        .ok_or_else(|| CryptoError::ReceiptFormat(format!("missing key {key_prefix}")))?
        + key_prefix.len();
    let rest = &src[start..];
    let end = rest
        .find('"')
        .ok_or_else(|| CryptoError::ReceiptFormat(format!("unterminated string for {key_prefix}")))?;
    Ok(&rest[..end])
}

fn extract_json_object_field<'a>(src: &'a str, key_prefix: &str) -> Result<&'a str, CryptoError> {
    let start = src
        .find(key_prefix)
        .ok_or_else(|| CryptoError::ReceiptFormat(format!("missing object key {key_prefix}")))?
        + key_prefix.len();
    let rest = src[start..].trim_start();
    if !rest.starts_with('{') {
        return Err(CryptoError::ReceiptFormat("payload is not a JSON object".into()));
    }
    let mut depth: usize = 0;
    let mut in_str = false;
    let mut escaped = false;
    for (idx, ch) in rest.char_indices() {
        if in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => depth += 1,
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Ok(&rest[..=idx]);
                }
            }
            _ => {}
        }
    }
    Err(CryptoError::ReceiptFormat("unterminated payload JSON object".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_rfc_and_empty_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn ed25519_rfc8032_official_vectors() {
        // RFC 8032 Section 7.1 TEST 1 (empty message)
        let pk1: [u8; 32] = hex_decode(
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
        )
        .unwrap()
        .try_into()
        .unwrap();
        let sig1: [u8; 64] = hex_decode(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155\
             5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        )
        .unwrap()
        .try_into()
        .unwrap();
        assert_eq!(ed25519_verify(&pk1, b"", &sig1), Ok(()));

        // Flip 1 bit in signature -> rejected
        let mut bad_sig = sig1;
        bad_sig[0] ^= 0x01;
        assert_eq!(
            ed25519_verify(&pk1, b"", &bad_sig),
            Err(CryptoError::InvalidSignature)
        );

        // RFC 8032 Section 7.1 TEST 2 (1-byte message 0x72)
        let pk2: [u8; 32] = hex_decode(
            "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
        )
        .unwrap()
        .try_into()
        .unwrap();
        let sig2: [u8; 64] = hex_decode(
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da\
             085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
        )
        .unwrap()
        .try_into()
        .unwrap();
        assert_eq!(ed25519_verify(&pk2, &[0x72], &sig2), Ok(()));
        assert_eq!(
            ed25519_verify(&pk2, &[0x73], &sig2),
            Err(CryptoError::InvalidSignature)
        );
    }
}
