//! Fast, deterministic, zero-dependency PRNG (`Xoshiro256++` seeded via `SplitMix64`).

#[cfg(all(not(feature = "std"), not(test)))]
use crate::math::FloatExt;

/// Deterministic pseudo-random number generator (`Xoshiro256++`).
#[derive(Debug, Clone)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    /// Seeds a new generator from a 64-bit seed.
    #[must_use]
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = seed;
        let mut next_sm = || {
            sm = sm.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = sm;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let mut s = [next_sm(), next_sm(), next_sm(), next_sm()];
        if s == [0; 4] {
            s[0] = 1;
        }
        Self { s }
    }

    /// Generates the next random `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);

        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform `f64` in `[min, max)`.
    #[inline]
    pub fn range_f64(&mut self, min: f64, max: f64) -> f64 {
        min + (max - min) * self.next_f64()
    }

    /// Standard normal sample `N(0, 1)` via Box–Muller transform.
    pub fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * core::f64::consts::PI * u2).cos()
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;

    #[test]
    fn determinism_and_distinctness() {
        let mut a = Rng::from_seed(123_456);
        let mut b = Rng::from_seed(123_456);
        let mut c = Rng::from_seed(123_457);

        let seq_a: Vec<u64> = (0..64).map(|_| a.next_u64()).collect();
        let seq_b: Vec<u64> = (0..64).map(|_| b.next_u64()).collect();
        let seq_c: Vec<u64> = (0..64).map(|_| c.next_u64()).collect();

        assert_eq!(seq_a, seq_b);
        assert_ne!(seq_a, seq_c);

        // Edge seeds (0 and u64::MAX) should produce non-degenerate, distinct streams.
        let mut z = Rng::from_seed(0);
        let mut m = Rng::from_seed(u64::MAX);
        assert_ne!(z.next_u64(), m.next_u64());
    }

    #[test]
    fn next_f64_and_range_f64_bounds() {
        let mut rng = Rng::from_seed(999);
        for _ in 0..10_000 {
            let u = rng.next_f64();
            assert!((0.0..1.0).contains(&u), "next_f64 out of [0, 1): {u}");

            let v = rng.range_f64(-15.0, 25.0);
            assert!(
                (-15.0..25.0).contains(&v),
                "range_f64 out of [-15, 25): {v}"
            );
        }
    }

    #[test]
    fn next_normal_finite_and_unit_gaussian_moments() {
        let mut rng = Rng::from_seed(777);
        const N: usize = 20_000;
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for _ in 0..N {
            let z = rng.next_normal();
            assert!(z.is_finite(), "next_normal produced non-finite value: {z}");
            sum += z;
            sum_sq += z * z;
        }
        let mean = sum / N as f64;
        let variance = sum_sq / N as f64 - mean * mean;
        assert!(mean.abs() < 0.04, "normal mean out of range: {mean}");
        assert!(
            (variance - 1.0).abs() < 0.06,
            "normal variance out of range: {variance}"
        );
    }
}
