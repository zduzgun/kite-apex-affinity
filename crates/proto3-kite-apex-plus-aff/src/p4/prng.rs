//! Clean-room deterministic PRNGs for Boltz-2 conformer selection and
//! `center_random_augmentation` (uniform Haar SO(3) rotation + N(0, 1) translation).
//!
//! Uses SplitMix64 + Xoshiro256** (public-domain / CC0 reference algorithms by Sebastiano Vigna).

use std::f64::consts::TAU;

pub struct DetRng {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl DetRng {
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = seed;
        let mut next_sm = || -> u64 {
            sm = sm.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = sm;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        };
        Self {
            s: [next_sm(), next_sm(), next_sm(), next_sm()],
            spare_normal: None,
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline]
    pub fn usize_below(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        (self.next_u64() % (bound as u64)) as usize
    }

    #[inline]
    pub fn next_f64_open01(&mut self) -> f64 {
        // Uniform in (0, 1] using top 53 bits
        let bits = (self.next_u64() >> 11) + 1;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    pub fn standard_normal_f32(&mut self) -> f32 {
        self.next_gaussian_f64() as f32
    }

    pub fn next_gaussian_f64(&mut self) -> f64 {
        if let Some(v) = self.spare_normal.take() {
            return v;
        }
        let u1 = self.next_f64_open01();
        let u2 = self.next_f64_open01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = TAU * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }

    pub fn random_rotation_3x3(&mut self) -> [[f64; 3]; 3] {
        let m = self.random_so3_matrix();
        [
            [m[0][0] as f64, m[0][1] as f64, m[0][2] as f64],
            [m[1][0] as f64, m[1][1] as f64, m[1][2] as f64],
            [m[2][0] as f64, m[2][1] as f64, m[2][2] as f64],
        ]
    }

    /// Uniform Haar random SO(3) rotation matrix via normalized 4D Gaussian quaternion,
    /// matching `random_rotations` (`quaternion_to_matrix(random_quaternions)`) in Boltz-2.
    pub fn random_so3_matrix(&mut self) -> [[f32; 3]; 3] {
        let mut q0 = self.standard_normal_f32();
        let mut q1 = self.standard_normal_f32();
        let mut q2 = self.standard_normal_f32();
        let mut q3 = self.standard_normal_f32();
        let norm_sq = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
        if norm_sq < 1e-12 {
            return [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ];
        }
        let sign = if q0 < 0.0 { -1.0f32 } else { 1.0f32 };
        let inv = 1.0f32 / (norm_sq.sqrt() * sign);
        q0 *= inv;
        q1 *= inv;
        q2 *= inv;
        q3 *= inv;
        let two_s = 2.0f32;
        let (r, i, j, k) = (q0, q1, q2, q3);
        [
            [
                1.0 - two_s * (j * j + k * k),
                two_s * (i * j - k * r),
                two_s * (i * k + j * r),
            ],
            [
                two_s * (i * j + k * r),
                1.0 - two_s * (i * i + k * k),
                two_s * (j * k - i * r),
            ],
            [
                two_s * (i * k - j * r),
                two_s * (j * k + i * r),
                1.0 - two_s * (i * i + j * j),
            ],
        ]
    }
}
