//! Pure-Rust IEEE-754 `f64` math fallback for `#![no_std]` builds.
//!
//! When the default `std` feature is enabled, standard library inherent methods are used directly
//! with zero overhead. When `std` is disabled (`--no-default-features`), [`FloatExt`] supplies
//! full `f64`-precision (`~1e-15`) transcendental and rounding routines with zero external
//! dependencies so the crate compiles cleanly for bare-metal Cortex-M, RISC-V, and WASM targets.

#![allow(dead_code)]

use core::f64::consts::{FRAC_2_PI, FRAC_PI_2, FRAC_PI_4, FRAC_PI_6, LN_2, LOG2_E, PI, SQRT_2};

/// High-precision split of `pi / 2` for Cody–Waite range reduction.
const FRAC_PI_2_HI: f64 = 1.570_796_326_734_125_6;
const FRAC_PI_2_MID: f64 = 6.077_100_506_506_192e-11;
const FRAC_PI_2_LO: f64 = 2.022_266_248_795_950_6e-21;

/// High-precision split of `ln(2)` for `exp` range reduction.
const LN2_HI: f64 = 0.693_147_180_369_123_8;
const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;

/// `sqrt(3)` and `tan(pi / 12) = 2 - sqrt(3)` for `atan` reduction.
const SQRT_3: f64 = 1.732_050_807_568_877_2;
const TAN_PI_12: f64 = 0.267_949_192_431_122_7;

/// Trait providing `f64` math operations in `no_std` builds.
pub(crate) trait FloatExt: Sized {
    fn abs(self) -> Self;
    fn floor(self) -> Self;
    fn ceil(self) -> Self;
    fn sqrt(self) -> Self;
    fn hypot(self, other: Self) -> Self;
    fn rem_euclid(self, rhs: Self) -> Self;
    fn sin_cos(self) -> (Self, Self);
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn tan(self) -> Self;
    fn atan(self) -> Self;
    fn atan2(self, other: Self) -> Self;
    fn acos(self) -> Self;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
}

impl FloatExt for f64 {
    #[inline]
    fn abs(self) -> Self {
        abs_f64(self)
    }

    #[inline]
    fn floor(self) -> Self {
        floor_f64(self)
    }

    #[inline]
    fn ceil(self) -> Self {
        ceil_f64(self)
    }

    #[inline]
    fn sqrt(self) -> Self {
        sqrt_f64(self)
    }

    #[inline]
    fn hypot(self, other: Self) -> Self {
        hypot_f64(self, other)
    }

    #[inline]
    fn rem_euclid(self, rhs: Self) -> Self {
        rem_euclid_f64(self, rhs)
    }

    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        sin_cos_f64(self)
    }

    #[inline]
    fn sin(self) -> Self {
        sin_cos_f64(self).0
    }

    #[inline]
    fn cos(self) -> Self {
        sin_cos_f64(self).1
    }

    #[inline]
    fn tan(self) -> Self {
        let (s, c) = sin_cos_f64(self);
        s / c
    }

    #[inline]
    fn atan(self) -> Self {
        atan_f64(self)
    }

    #[inline]
    fn atan2(self, other: Self) -> Self {
        atan2_f64(self, other)
    }

    #[inline]
    fn acos(self) -> Self {
        acos_f64(self)
    }

    #[inline]
    fn exp(self) -> Self {
        exp_f64(self)
    }

    #[inline]
    fn ln(self) -> Self {
        ln_f64(self)
    }
}

#[inline]
pub(crate) fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7FFF_FFFF_FFFF_FFFF)
}

#[inline]
fn trunc_f64(x: f64) -> f64 {
    if !x.is_finite() || abs_f64(x) >= 4_503_599_627_370_496.0 {
        return x;
    }
    let t = (x as i64) as f64;
    if t == 0.0 && x.is_sign_negative() {
        -0.0
    } else {
        t
    }
}

#[inline]
pub(crate) fn floor_f64(x: f64) -> f64 {
    let t = trunc_f64(x);
    if x < t {
        t - 1.0
    } else {
        t
    }
}

#[inline]
pub(crate) fn ceil_f64(x: f64) -> f64 {
    let t = trunc_f64(x);
    if x > t {
        t + 1.0
    } else {
        t
    }
}

#[inline]
pub(crate) fn rem_euclid_f64(x: f64, rhs: f64) -> f64 {
    let r = x % rhs;
    if r < 0.0 {
        r + abs_f64(rhs)
    } else {
        r
    }
}

/// Scales `x` by `2^exp` for moderate integer `exp`.
#[inline]
fn ldexp_f64(mut x: f64, mut exp: i32) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    while exp > 1023 {
        x *= f64::from_bits(0x7FE0_0000_0000_0000); // 2^1023
        exp -= 1023;
    }
    while exp < -1022 {
        x *= f64::from_bits(0x0010_0000_0000_0000); // 2^-1022
        exp += 1022;
    }
    let scale = f64::from_bits(((exp + 1023) as u64) << 52);
    x * scale
}

pub(crate) fn sqrt_f64(mut x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 || x.is_infinite() {
        return x;
    }
    let mut subnormal_shift = 0i32;
    if x < f64::MIN_POSITIVE {
        x *= 18_014_398_509_481_984.0; // 2^54
        subnormal_shift = -27;
    }
    let bits = x.to_bits();
    let mut exp = ((bits >> 52) as i32) - 1023;
    let mut mant = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | (1023u64 << 52));
    if (exp & 1) != 0 {
        mant *= 2.0;
        exp -= 1;
    }
    // Initial linear estimate for mant in [1, 4), refined with 5 Newton-Raphson steps.
    let mut y = 0.59016 + 0.41731 * mant;
    y = 0.5 * (y + mant / y);
    y = 0.5 * (y + mant / y);
    y = 0.5 * (y + mant / y);
    y = 0.5 * (y + mant / y);
    y = 0.5 * (y + mant / y);
    ldexp_f64(y, (exp >> 1) + subnormal_shift)
}

pub(crate) fn hypot_f64(x: f64, y: f64) -> f64 {
    if x.is_infinite() || y.is_infinite() {
        return f64::INFINITY;
    }
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    let ax = abs_f64(x);
    let ay = abs_f64(y);
    let (hi, lo) = if ax >= ay { (ax, ay) } else { (ay, ax) };
    if hi == 0.0 {
        return 0.0;
    }
    let r = lo / hi;
    hi * sqrt_f64(1.0 + r * r)
}

/// Evaluates `c[0] + x * (c[1] + x * (c[2] + ...))` via Horner's method.
#[inline]
fn eval_poly(x: f64, coeffs: &[f64]) -> f64 {
    let mut acc = 0.0;
    let mut i = coeffs.len();
    while i > 0 {
        i -= 1;
        acc = acc * x + coeffs[i];
    }
    acc
}

pub(crate) fn sin_cos_f64(x: f64) -> (f64, f64) {
    const SIN_COEFFS: [f64; 9] = [
        1.0,
        -1.0 / 6.0,
        1.0 / 120.0,
        -1.0 / 5_040.0,
        1.0 / 362_880.0,
        -1.0 / 39_916_800.0,
        1.0 / 6_227_020_800.0,
        -1.0 / 1_307_674_368_000.0,
        1.0 / 355_687_428_096_000.0,
    ];
    const COS_COEFFS: [f64; 9] = [
        1.0,
        -0.5,
        1.0 / 24.0,
        -1.0 / 720.0,
        1.0 / 40_320.0,
        -1.0 / 3_628_800.0,
        1.0 / 479_001_600.0,
        -1.0 / 87_178_291_200.0,
        1.0 / 20_922_789_888_000.0,
    ];

    if !x.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    if x == 0.0 {
        return (x, 1.0);
    }
    // Keep very large angles within i64 quadrant range by reducing modulo 2*pi first.
    let x_red = if abs_f64(x) > 1e12 { x % (2.0 * PI) } else { x };
    let kf = floor_f64(x_red * FRAC_2_PI + 0.5);
    let k = kf as i64;
    let r = ((x_red - kf * FRAC_PI_2_HI) - kf * FRAC_PI_2_MID) - kf * FRAC_PI_2_LO;
    let r2 = r * r;

    // Degree-17/16 Taylor polynomials on [-pi/4, pi/4]: error < 1e-16.
    let s = r * eval_poly(r2, &SIN_COEFFS);
    let c = eval_poly(r2, &COS_COEFFS);

    match k.rem_euclid(4) {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// Evaluates `atan(t)` for `|t| <= tan(pi / 12) ≈ 0.26795` to full `f64` precision.
fn atan_small(t: f64) -> f64 {
    const ATAN_COEFFS: [f64; 13] = [
        1.0,
        -1.0 / 3.0,
        1.0 / 5.0,
        -1.0 / 7.0,
        1.0 / 9.0,
        -1.0 / 11.0,
        1.0 / 13.0,
        -1.0 / 15.0,
        1.0 / 17.0,
        -1.0 / 19.0,
        1.0 / 21.0,
        -1.0 / 23.0,
        1.0 / 25.0,
    ];
    t * eval_poly(t * t, &ATAN_COEFFS)
}

pub(crate) fn atan_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let neg = x.is_sign_negative();
    let ax = abs_f64(x);
    if ax.is_infinite() {
        return if neg { -FRAC_PI_2 } else { FRAC_PI_2 };
    }
    let res = if ax > 1.0 {
        let inv = 1.0 / ax;
        let inner = if inv > TAN_PI_12 {
            let t = (inv * SQRT_3 - 1.0) / (inv + SQRT_3);
            FRAC_PI_6 + atan_small(t)
        } else {
            atan_small(inv)
        };
        FRAC_PI_2 - inner
    } else if ax > TAN_PI_12 {
        let t = (ax * SQRT_3 - 1.0) / (ax + SQRT_3);
        FRAC_PI_6 + atan_small(t)
    } else {
        atan_small(ax)
    };
    if neg {
        -res
    } else {
        res
    }
}

pub(crate) fn atan2_f64(y: f64, x: f64) -> f64 {
    if y.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if x > 0.0 {
        if y.is_infinite() {
            return if y.is_sign_negative() {
                -FRAC_PI_2
            } else {
                FRAC_PI_2
            };
        }
        return atan_f64(y / x);
    }
    if x < 0.0 {
        if y.is_infinite() && x.is_infinite() {
            return if y.is_sign_negative() {
                -3.0 * FRAC_PI_4
            } else {
                3.0 * FRAC_PI_4
            };
        }
        let base = atan_f64(y / x);
        return if y.is_sign_negative() {
            base - PI
        } else {
            base + PI
        };
    }
    // x == 0.0 (positive or negative zero)
    if y > 0.0 {
        FRAC_PI_2
    } else if y < 0.0 {
        -FRAC_PI_2
    } else if x.is_sign_negative() {
        if y.is_sign_negative() {
            -PI
        } else {
            PI
        }
    } else {
        y // preserves +0.0 / -0.0
    }
}

pub(crate) fn acos_f64(x: f64) -> f64 {
    if x.is_nan() || !(-1.0..=1.0).contains(&x) {
        return f64::NAN;
    }
    2.0 * atan2_f64(sqrt_f64((1.0 - x).max(0.0)), sqrt_f64((1.0 + x).max(0.0)))
}

pub(crate) fn exp_f64(x: f64) -> f64 {
    const EXP_COEFFS: [f64; 15] = [
        1.0,
        1.0,
        0.5,
        1.0 / 6.0,
        1.0 / 24.0,
        1.0 / 120.0,
        1.0 / 720.0,
        1.0 / 5_040.0,
        1.0 / 40_320.0,
        1.0 / 362_880.0,
        1.0 / 3_628_800.0,
        1.0 / 39_916_800.0,
        1.0 / 479_001_600.0,
        1.0 / 6_227_020_800.0,
        1.0 / 87_178_291_200.0,
    ];

    if x.is_nan() {
        return f64::NAN;
    }
    if x > 709.782_712_893_384 {
        return f64::INFINITY;
    }
    if x < -745.133_219_101_941_2 {
        return 0.0;
    }
    let kf = floor_f64(x * LOG2_E + 0.5);
    let k = kf as i32;
    let r = (x - kf * LN2_HI) - kf * LN2_LO;

    // 15-term Taylor polynomial on |r| <= ln(2)/2: error < 1e-19.
    let poly = eval_poly(r, &EXP_COEFFS);
    ldexp_f64(poly, k)
}

pub(crate) fn ln_f64(mut x: f64) -> f64 {
    const LN_COEFFS: [f64; 10] = [
        1.0,
        1.0 / 3.0,
        1.0 / 5.0,
        1.0 / 7.0,
        1.0 / 9.0,
        1.0 / 11.0,
        1.0 / 13.0,
        1.0 / 15.0,
        1.0 / 17.0,
        1.0 / 19.0,
    ];

    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    let mut subnormal_shift = 0i32;
    if x < f64::MIN_POSITIVE {
        x *= 18_014_398_509_481_984.0; // 2^54
        subnormal_shift = -54;
    }
    let bits = x.to_bits();
    let mut exp = ((bits >> 52) as i32) - 1023 + subnormal_shift;
    let mut mant = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | (1023u64 << 52));
    if mant >= SQRT_2 {
        mant *= 0.5;
        exp += 1;
    }
    let z = (mant - 1.0) / (mant + 1.0);
    let ln_m = 2.0 * z * eval_poly(z * z, &LN_COEFFS);
    (exp as f64) * LN_2 + ln_m
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    #[test]
    fn nostd_math_matches_std_across_ranges() {
        let samples = [
            -100.0, -10.5, -PI, -1.5, -0.5, -1e-6, -0.0, 0.0, 1e-6, 0.25, 0.5, 0.999999, 1.0, 1.5,
            PI, 10.5, 100.0,
        ];
        for &x in &samples {
            assert_eq!(abs_f64(x), x.abs());
            assert_eq!(floor_f64(x), x.floor());
            assert_eq!(ceil_f64(x), x.ceil());
            let (s, c) = sin_cos_f64(x);
            assert!((s - x.sin()).abs() < 1e-14, "sin({x}): {s} vs {}", x.sin());
            assert!((c - x.cos()).abs() < 1e-14, "cos({x}): {c} vs {}", x.cos());
            assert!(
                (atan_f64(x) - x.atan()).abs() < 1e-14,
                "atan({x}): {} vs {}",
                atan_f64(x),
                x.atan()
            );
            if x >= 0.0 {
                assert!((sqrt_f64(x) - x.sqrt()).abs() <= 1e-14 * x.sqrt().max(1.0));
            }
            if x > 0.0 {
                assert!((ln_f64(x) - x.ln()).abs() < 1e-14);
            }
            if x.abs() <= 50.0 {
                let e_ref = x.exp();
                assert!((exp_f64(x) - e_ref).abs() <= 1e-14 * e_ref.max(1e-300));
            }
            if (-1.0..=1.0).contains(&x) {
                assert!((acos_f64(x) - x.acos()).abs() < 1e-14);
            }
        }
        // Test atan2 across all 4 quadrants + axes.
        let coords = [-3.0, -1.0, -0.0, 0.0, 1.0, 3.0];
        for &y in &coords {
            for &x in &coords {
                let got = atan2_f64(y, x);
                let refv = y.atan2(x);
                assert!(
                    (got - refv).abs() < 1e-14,
                    "atan2({y}, {x}): {got} vs {refv}"
                );
            }
        }
        // Test hypot and rem_euclid.
        assert!((hypot_f64(3e150, 4e150) - 5e150).abs() < 1e136);
        assert!((rem_euclid_f64(-0.5, 2.0 * PI) - (-0.5_f64).rem_euclid(2.0 * PI)).abs() < 1e-15);
    }
}
