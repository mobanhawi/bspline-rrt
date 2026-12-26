//! 5-point turning segment curvature evaluation and reachable-cone boundary solver
//! (Section II-D, Equations 5 & 6, and Section III-A `New_Node`).
//!
//! # Curvature Bound Modes
//!
//! - [`CurvatureBoundMode::PaperEq6`]: Evaluates Equation (6) of Elbanhawi, Simic & Jazar (2015)
//!   (with the proof parenthesis erratum fixed), which is the exact curvature of a *both-ends-clamped*
//!   5-point cubic B-spline with knot vector `[0, 0, 0, 0, 0.5, 1, 1, 1, 1]`.
//! - [`CurvatureBoundMode::StrictGlobal`] (default): Evaluates the exact worst-case curvature over
//!   all knot configurations a 5-point turning segment can take inside a *single global clamped
//!   uniform cubic B-spline* (uniform interior, left-clamped start, right-clamped end, and
//!   both-ends-clamped). This guarantees that the final global `C^2` curve strictly satisfies
//!   `|k(u)| <= k_max` at every `u in [0, 1]`.

use core::f64::consts::PI;

#[cfg(all(not(feature = "std"), not(test)))]
use crate::math::FloatExt;

use crate::geometry::{interior_angle, Vec2};

/// Selects how local 5-point segment peak curvature is bounded during planning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CurvatureBoundMode {
    /// Strict worst-case bound over all uniform and boundary knot spans of a single global
    /// clamped cubic B-spline. Guarantees `spline.max_curvature() <= k_max` everywhere.
    #[default]
    StrictGlobal,
    /// Exact Equation (6) from Elbanhawi et al. (2015) for a standalone clamped 5-point cubic
    /// B-spline segment.
    PaperEq6,
}

/// Evaluates `a^2 + b^2 - 2 a b cos(alpha)` in the algebraically identical, non-negative,
/// cancellation-free sum-of-squares form `((a - b) + 2 b sin^2(alpha / 2))^2 + (b sin(alpha))^2`.
#[inline]
fn law_of_cosines_sq(a: f64, b: f64, sin_a: f64, sin_half_sq: f64) -> f64 {
    let dx = (a - b) + 2.0 * b * sin_half_sq;
    let dy = b * sin_a;
    dx * dx + dy * dy
}

/// Returns the unique positive root of `5 * a * x^2 + 2 * b * x - c = 0` for `a > 0, c > 0`,
/// using Citardauq's formula when `b > 0` to avoid catastrophic cancellation.
#[inline]
fn positive_peak_quadratic_root(a: f64, b: f64, c: f64) -> f64 {
    if a <= 1e-30 {
        return f64::INFINITY;
    }
    let disc = (b * b + 5.0 * a * c).sqrt();
    if b <= 0.0 {
        (-b + disc) / (5.0 * a)
    } else {
        c / (b + disc)
    }
}

/// Evaluates Equation (6) of Elbanhawi et al. (2015) at parameter `u in [0, 1]` for a clamped
/// 5-point turning segment with leg length `l`, adjacent leg ratio `r = l_other / l`, and
/// interior angle `alpha in (0, pi]`.
///
/// Note on proof erratum: In the IEEE proof of TITS2477355, `- 4u + 1` was accidentally printed
/// inside `- 2u^2(r cos(alpha) - 3 ...)`. The mathematically exact denominator polynomial is:
/// `u^4 (r^2 - 2 r cos(alpha) + 1) + 4 u^3 (r cos(alpha) - 1) - 2 u^2 (r cos(alpha) - 3) - 4 u + 1`
/// which factors identically into the non-negative sum of squares
/// `((1 - u)^2 - r u^2 cos(alpha))^2 + (r u^2 sin(alpha))^2` (avoiding cancellation near small
/// `alpha` and extreme `r`).
#[inline]
#[must_use]
pub fn curvature_eq6(l: f64, r: f64, alpha: f64, u: f64) -> f64 {
    if l <= 1e-12 || r <= 1e-12 {
        return f64::INFINITY;
    }
    let sin_a = alpha.sin();
    if sin_a.abs() <= 1e-15 || u == 0.0 || u == 1.0 {
        return 0.0;
    }
    let sin_half = (0.5 * alpha).sin();
    let one_minus_u = 1.0 - u;
    let a = one_minus_u * one_minus_u;
    let b = r * u * u;
    let denom_inner = law_of_cosines_sq(a, b, sin_a, sin_half * sin_half);
    if denom_inner <= 1e-30 {
        return f64::INFINITY;
    }

    let numer = (2.0 * r * u * (u - 1.0) * sin_a).abs();
    numer / (3.0 * l * denom_inner * denom_inner.sqrt())
}

/// Exact closed-form curvature on the first span (`t in [0, 1]`) of an interior uniform
/// cubic B-spline 5-point turning segment with knots `[0, 1, 2, 3, 4, 5, 6, 7, 8]`.
///
/// On span 1, active control points are `P0 = (-L, 0)`, `P1 = (-L/2, 0)`, `P2 = (0, 0)`,
/// `P3 = (-rL/2 cos(alpha), rL/2 sin(alpha))`. By symmetry, span 2 is identical with
/// `(l, r, t) -> (r * l, 1.0 / r, 1.0 - t)`.
#[inline]
#[must_use]
pub fn curvature_uniform_span1(l: f64, r: f64, alpha: f64, t: f64) -> f64 {
    if l <= 1e-12 || r <= 1e-12 {
        return f64::INFINITY;
    }
    let sin_a = alpha.sin();
    if sin_a.abs() <= 1e-15 || t == 0.0 {
        return 0.0;
    }
    let sin_half = (0.5 * alpha).sin();
    let t2 = t * t;
    let a = 2.0 - t2;
    let b = r * t2;
    let denom_inner = law_of_cosines_sq(a, b, sin_a, sin_half * sin_half);
    if denom_inner <= 1e-30 {
        return f64::INFINITY;
    }
    (16.0 * r * t * sin_a.abs()) / (l * denom_inner * denom_inner.sqrt())
}

/// Exact analytical peak curvature on span 1 (`t in [0, 1]`) of an interior uniform 5-point
/// turning segment.
///
/// Substituting `x = t^2`, `k(t)^2` is proportional to `x / (A x^2 + B x + C)^3`, whose unique
/// positive critical point satisfies `5 A x^2 + 2 B x - C = 0`.
#[inline]
fn peak_uniform_span1(l: f64, r: f64, alpha: f64) -> f64 {
    let cos_a = alpha.cos();
    let cos_half = (0.5 * alpha).cos();
    let diff = 1.0 - r;
    let a = diff * diff + 4.0 * r * cos_half * cos_half;
    let b = -4.0 * (1.0 + r * cos_a);
    let c = 4.0;
    let x_star = positive_peak_quadratic_root(a, b, c);
    let t_star = if x_star >= 1.0 {
        1.0
    } else {
        x_star.max(0.0).sqrt()
    };
    curvature_uniform_span1(l, r, alpha, t_star)
}

/// Exact closed-form curvature on span 0 (`u in [0, 1]`) of a left-clamped 5-point segment
/// with knots `[0, 0, 0, 0, 1, 2, 3, 4, 5]` (the first turning segment of a global clamped
/// spline with `K >= 4` waypoints).
#[inline]
fn curvature_left_clamped_span0(l: f64, r: f64, alpha: f64, u: f64) -> f64 {
    let sin_a = alpha.sin();
    if sin_a.abs() <= 1e-15 || u == 0.0 {
        return 0.0;
    }
    let sin_half = (0.5 * alpha).sin();
    let two_minus_u = 2.0 - u;
    let a = 3.0 * two_minus_u * two_minus_u;
    let b = 2.0 * r * u * u;
    let denom_inner = law_of_cosines_sq(a, b, sin_a, sin_half * sin_half);
    if denom_inner <= 1e-30 {
        return f64::INFINITY;
    }
    (192.0 * r * u * two_minus_u * sin_a.abs()) / (l * denom_inner * denom_inner.sqrt())
}

/// Exact closed-form curvature on span 1 (`s = 2 - u in [0, 1]`) of a left-clamped 5-point
/// segment with knots `[0, 0, 0, 0, 1, 2, 3, 4, 5]`.
#[inline]
fn curvature_left_clamped_span1(l: f64, r: f64, alpha: f64, s: f64) -> f64 {
    let sin_a = alpha.sin();
    if sin_a.abs() <= 1e-15 || s == 0.0 {
        return 0.0;
    }
    let sin_half = (0.5 * alpha).sin();
    let s2 = s * s;
    let a = 3.0 * s2;
    let b = 2.0 * r * (2.0 - s2);
    let denom_inner = law_of_cosines_sq(a, b, sin_a, sin_half * sin_half);
    if denom_inner <= 1e-30 {
        return f64::INFINITY;
    }
    (192.0 * r * s * sin_a.abs()) / (l * denom_inner * denom_inner.sqrt())
}

/// Exact analytical peak curvature on span 1 (`u in [1, 2]`) of a left-clamped 5-point segment.
///
/// In `x = (2 - u)^2 in [0, 1]`, `k^2` is proportional to `x / (A x^2 + B x + C)^3`, giving a
/// unique positive critical point solving `5 A x^2 + 2 B x - C = 0`.
#[inline]
fn peak_left_clamped_span1(l: f64, r: f64, alpha: f64) -> f64 {
    let cos_a = alpha.cos();
    let cos_half = (0.5 * alpha).cos();
    let diff = 3.0 - 2.0 * r;
    let a = diff * diff + 24.0 * r * cos_half * cos_half;
    let b = -16.0 * r * r - 24.0 * r * cos_a;
    let c = 16.0 * r * r;
    let x_star = positive_peak_quadratic_root(a, b, c);
    let s_star = if x_star >= 1.0 {
        1.0
    } else {
        x_star.max(0.0).sqrt()
    };
    curvature_left_clamped_span1(l, r, alpha, s_star)
}

/// Maximizes a unimodal 1D function `f(x)` on `[a, b]` using a uniform grid augmented with
/// log-spaced samples around an analytical near-peak `hint`, followed by golden-section
/// refinement around the best bracket.
#[inline]
fn maximize_unimodal_with_hint<F: Fn(f64) -> f64>(f: F, a: f64, b: f64, hint: f64) -> f64 {
    const GRID: usize = 24;
    const OFFSETS: [f64; 7] = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7];

    let mut xs = [0.0f64; GRID + 1 + 1 + 2 * OFFSETS.len()];
    let mut len = 0usize;
    let span = b - a;
    let inv = span / GRID as f64;
    for i in 0..=GRID {
        xs[len] = a + i as f64 * inv;
        len += 1;
    }

    let h = hint.clamp(a, b);
    xs[len] = h;
    len += 1;
    for &rel in &OFFSETS {
        let d = span * rel;
        if h - d > a {
            xs[len] = h - d;
            len += 1;
        }
        if h + d < b {
            xs[len] = h + d;
            len += 1;
        }
    }

    let slice = &mut xs[..len];
    slice.sort_by(f64::total_cmp);

    let mut best_idx = 0usize;
    let mut best_val = f(slice[0]);
    for (i, &x) in slice.iter().enumerate().skip(1) {
        let v = f(x);
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }

    let mut lo = if best_idx == 0 {
        slice[0]
    } else {
        slice[best_idx - 1]
    };
    let mut hi = if best_idx + 1 == len {
        slice[len - 1]
    } else {
        slice[best_idx + 1]
    };

    const INV_PHI: f64 = 0.618_033_988_749_894_9;
    let mut c = hi - (hi - lo) * INV_PHI;
    let mut d = lo + (hi - lo) * INV_PHI;
    let mut fc = f(c);
    let mut fd = f(d);

    for _ in 0..48 {
        if fc > fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - (hi - lo) * INV_PHI;
            fc = f(c);
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + (hi - lo) * INV_PHI;
            fd = f(d);
        }
    }
    best_val.max(fc).max(fd).max(f(0.5 * (lo + hi)))
}

/// Computes the peak curvature `k_peak(L, r, alpha)` of a 5-point turning segment under the
/// selected [`CurvatureBoundMode`].
///
/// - `l`: length of the incoming leg `||q_near - q_parent||` (meters, `> 0`)
/// - `r`: length ratio `l_out / l` (`> 0`)
/// - `alpha`: interior turn angle in `[0, pi]` (`pi` = straight ahead, `0` = U-turn reversal)
#[must_use]
pub fn peak_curvature(l: f64, r: f64, alpha: f64, mode: CurvatureBoundMode) -> f64 {
    if l <= 1e-12 || r <= 1e-12 {
        return f64::INFINITY;
    }
    let alpha = alpha.clamp(0.0, PI);
    if (PI - alpha) <= 1e-12 {
        return 0.0;
    }
    if alpha <= 1e-7 {
        return f64::INFINITY;
    }

    // Near-peak hint where (1 - u)^2 = r * u^2 minimizes ||c'(u)||^2 in Eq. (6).
    let hint_eq6 = 1.0 / (1.0 + r.sqrt());
    let k_eq6 = maximize_unimodal_with_hint(|u| curvature_eq6(l, r, alpha, u), 0.0, 1.0, hint_eq6);
    match mode {
        CurvatureBoundMode::PaperEq6 => k_eq6,
        CurvatureBoundMode::StrictGlobal => {
            let l2 = r * l;
            let inv_r = 1.0 / r;
            let k_u1 = peak_uniform_span1(l, r, alpha);
            let k_u2 = peak_uniform_span1(l2, inv_r, alpha);

            let hint_lcl0 = 2.0 / (1.0 + ((2.0 / 3.0) * r).sqrt());
            let k_lcl0 = maximize_unimodal_with_hint(
                |u| curvature_left_clamped_span0(l, r, alpha, u),
                0.0,
                1.0,
                hint_lcl0,
            );
            let k_lcl1 = peak_left_clamped_span1(l, r, alpha);

            let hint_rcl0 = 2.0 / (1.0 + ((2.0 / 3.0) * inv_r).sqrt());
            let k_rcl0 = maximize_unimodal_with_hint(
                |u| curvature_left_clamped_span0(l2, inv_r, alpha, u),
                0.0,
                1.0,
                hint_rcl0,
            );
            let k_rcl1 = peak_left_clamped_span1(l2, inv_r, alpha);

            k_eq6
                .max(k_u1)
                .max(k_u2)
                .max(k_lcl0)
                .max(k_lcl1)
                .max(k_rcl0)
                .max(k_rcl1)
        }
    }
}

/// Computes the peak curvature for three consecutive waypoints `(prev, corner, next)`.
#[must_use]
pub fn segment_peak_curvature(
    prev: Vec2,
    corner: Vec2,
    next: Vec2,
    mode: CurvatureBoundMode,
) -> f64 {
    let u = prev - corner;
    let v = next - corner;
    let l_in = u.norm();
    let l_out = v.norm();
    if l_in <= 1e-12 || l_out <= 1e-12 {
        return f64::INFINITY;
    }
    let alpha = interior_angle(u, v);
    peak_curvature(l_in, l_out / l_in, alpha, mode)
}

/// Solves `k_peak(L, r, alpha_min) = k_max` for the minimum feasible interior angle
/// `alpha_min in (0, pi]` (Section III-A `New_Node`, Fig. 7).
///
/// Any interior angle `alpha >= alpha_min` is guaranteed to satisfy
/// `peak_curvature(l, r, alpha, mode) <= k_max`.
#[must_use]
pub fn solve_min_interior_angle(l: f64, r: f64, k_max: f64, mode: CurvatureBoundMode) -> f64 {
    debug_assert!(k_max > 0.0);
    if !k_max.is_finite() || k_max <= 0.0 || l <= 1e-12 || r <= 1e-12 {
        return PI;
    }

    let mut lo = 1e-5f64;
    let mut hi = PI;

    if peak_curvature(l, r, lo, mode) <= k_max {
        return lo;
    }

    // Bisection: peak_curvature is strictly decreasing in alpha on (0, pi].
    // Returning `hi` guarantees the returned angle is conservatively feasible.
    for _ in 0..42 {
        let mid = 0.5 * (lo + hi);
        if peak_curvature(l, r, mid, mode) > k_max {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;
    use core::f64::consts::PI;

    use crate::plan::bspline::CubicBSpline;

    use super::*;

    #[test]
    fn straight_and_near_zero_angles_and_degenerate_lengths() {
        for mode in [
            CurvatureBoundMode::PaperEq6,
            CurvatureBoundMode::StrictGlobal,
        ] {
            // Straight line alpha = pi -> zero curvature.
            assert_eq!(peak_curvature(4.0, 1.0, PI, mode), 0.0);
            assert_eq!(peak_curvature(4.0, 0.1, PI, mode), 0.0);
            assert_eq!(peak_curvature(4.0, 10.0, PI, mode), 0.0);
            assert_eq!(curvature_eq6(4.0, 1.0, PI, 0.5), 0.0);
            assert_eq!(curvature_uniform_span1(4.0, 1.0, PI, 0.5), 0.0);

            // Near-zero alpha -> diverges to infinity or becomes very large.
            assert!(peak_curvature(4.0, 1.0, 0.0, mode).is_infinite());
            assert!(peak_curvature(4.0, 1.0, 1e-8, mode).is_infinite());
            assert!(peak_curvature(4.0, 1.0, 1e-3, mode) > 100.0);

            // Degenerate zero or negative leg lengths -> infinity.
            assert!(peak_curvature(0.0, 1.0, 1.5, mode).is_infinite());
            assert!(peak_curvature(4.0, 0.0, 1.5, mode).is_infinite());
            assert!(segment_peak_curvature(
                Vec2::new(0.0, 0.0),
                Vec2::new(0.0, 0.0),
                Vec2::new(5.0, 0.0),
                mode
            )
            .is_infinite());

            // Invalid k_max or lengths in solve_min_interior_angle return PI.
            assert_eq!(solve_min_interior_angle(0.0, 1.0, 0.4, mode), PI);
            assert_eq!(solve_min_interior_angle(4.0, 0.0, 0.4, mode), PI);
        }
    }

    #[test]
    fn symmetry_under_leg_reversal_including_extreme_ratios() {
        let modes = [
            CurvatureBoundMode::PaperEq6,
            CurvatureBoundMode::StrictGlobal,
        ];
        let ratios = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0];
        let angles_deg = [30.0f64, 60.0, 90.0, 120.0, 150.0, 170.0];
        let l = 4.0;

        for mode in modes {
            for &r in &ratios {
                for &deg in &angles_deg {
                    let alpha = deg.to_radians();
                    let k_fwd = peak_curvature(l, r, alpha, mode);
                    let k_rev = peak_curvature(r * l, 1.0 / r, alpha, mode);
                    assert!(k_fwd.is_finite() && k_fwd > 0.0);
                    let rel_err = (k_fwd - k_rev).abs() / k_fwd.max(1e-12);
                    assert!(
                        rel_err < 1e-4,
                        "Symmetry violated for mode={mode:?}, r={r}, deg={deg}: k_fwd={k_fwd}, k_rev={k_rev}, rel_err={rel_err}"
                    );
                }
            }
        }
    }

    #[test]
    fn extreme_ratios_match_actual_bspline_curvature() {
        for &r in &[0.1, 10.0] {
            let l = 5.0;
            let alpha = 120.0f64.to_radians();
            let p_next = Vec2::new(-r * l * alpha.cos(), r * l * alpha.sin());
            let spline =
                CubicBSpline::from_waypoints(&[Vec2::new(-l, 0.0), Vec2::new(0.0, 0.0), p_next]);
            let measured = spline.max_curvature(2000);
            let k_eq6 = peak_curvature(l, r, alpha, CurvatureBoundMode::PaperEq6);
            let k_strict = peak_curvature(l, r, alpha, CurvatureBoundMode::StrictGlobal);

            assert!(
                (k_eq6 - measured).abs() / measured.max(1e-9) < 1e-3,
                "Extreme ratio r={r}: k_eq6={k_eq6} vs measured={measured}"
            );
            assert!(
                k_strict >= measured - 1e-4,
                "StrictGlobal must upper-bound spline: r={r}, k_strict={k_strict} < measured={measured}"
            );
        }
    }

    #[test]
    fn monotonicity_in_alpha_and_scale_invariance() {
        let angles: Vec<f64> = (10..=180)
            .step_by(10)
            .map(|d| (d as f64).to_radians())
            .collect();
        for mode in [
            CurvatureBoundMode::PaperEq6,
            CurvatureBoundMode::StrictGlobal,
        ] {
            for &r in &[0.1, 0.5, 1.0, 2.5, 10.0] {
                let mut prev_k = f64::INFINITY;
                for &alpha in &angles {
                    let k = peak_curvature(4.0, r, alpha, mode);
                    assert!(
                        k < prev_k + 1e-9,
                        "Non-monotonic in alpha: mode={mode:?}, r={r}, alpha={alpha}, k={k}, prev={prev_k}"
                    );
                    prev_k = k;
                }
            }

            // Scaling lengths by 2x halves peak curvature.
            let k1 = peak_curvature(3.0, 1.5, 100.0f64.to_radians(), mode);
            let k2 = peak_curvature(6.0, 1.5, 100.0f64.to_radians(), mode);
            assert!((k1 - 2.0 * k2).abs() / k1 < 1e-5);
        }
    }

    #[test]
    fn strict_global_always_bounds_paper_eq6() {
        for &r in &[0.1, 0.4, 1.0, 2.5, 10.0] {
            for &deg in &[45.0f64, 90.0, 135.0, 165.0] {
                let alpha = deg.to_radians();
                let k_eq6 = peak_curvature(4.0, r, alpha, CurvatureBoundMode::PaperEq6);
                let k_strict = peak_curvature(4.0, r, alpha, CurvatureBoundMode::StrictGlobal);
                assert!(k_strict >= k_eq6 - 1e-12);
            }
        }
    }

    #[test]
    fn extreme_r_and_small_alpha_peak_accuracy_and_symmetry() {
        // Regression test: r = 0.001, alpha = 1e-4 previously suffered catastrophic cancellation
        // in Eq. (6) and ~7.4% peak underestimation in maximize_1d.
        let l = 4.0;
        for &r in &[1e-3, 1e-2, 0.05, 20.0, 1e2, 1e3] {
            for &alpha in &[1e-4, 1e-3, 0.05, 1.2, PI - 1e-3] {
                let k_eq6 = peak_curvature(l, r, alpha, CurvatureBoundMode::PaperEq6);
                let u_hint = 1.0 / (1.0 + r.sqrt());
                // Dense local verification around the analytical near-peak hint.
                let mut ref_eq6 = 0.0f64;
                for i in -100..=100 {
                    for &scale in &[1e-3, 1e-5, 1e-7] {
                        let u = (u_hint + i as f64 * scale).clamp(0.0, 1.0);
                        ref_eq6 = ref_eq6.max(curvature_eq6(l, r, alpha, u));
                    }
                }
                assert!(
                    k_eq6 >= ref_eq6 * (1.0 - 1e-10),
                    "Eq6 peak underestimated at r={r}, alpha={alpha}: k_eq6={k_eq6} < ref={ref_eq6}"
                );

                // Reversal symmetry must hold to tight relative precision even at r = 1000.
                let k_strict_fwd = peak_curvature(l, r, alpha, CurvatureBoundMode::StrictGlobal);
                let k_strict_rev =
                    peak_curvature(r * l, 1.0 / r, alpha, CurvatureBoundMode::StrictGlobal);
                let rel_sym = (k_strict_fwd - k_strict_rev).abs() / k_strict_fwd.max(1e-12);
                assert!(
                    rel_sym < 1e-10,
                    "StrictGlobal symmetry error at r={r}, alpha={alpha}: rel={rel_sym}"
                );
            }
        }
    }

    #[test]
    fn closed_form_left_clamped_matches_global_k4_spline() {
        let l = 5.0;
        let r = 1.8;
        let alpha = 105.0f64.to_radians();
        let p2 = Vec2::new(-r * l * alpha.cos(), r * l * alpha.sin());
        let p3 = p2 + (p2 - Vec2::new(0.0, 0.0)) * 0.9;
        // K = 4 waypoints -> n = 7 control points -> 4 spans [0, 1/4, 2/4, 3/4, 1].
        // Spans 0 and 1 ([0, 1/4] and [1/4, 2/4]) belong to the left-clamped first corner.
        let spline =
            CubicBSpline::from_waypoints(&[Vec2::new(-l, 0.0), Vec2::new(0.0, 0.0), p2, p3]);
        for step in 1..20 {
            let t = step as f64 / 20.0;
            let k0_spline = spline.curvature(t / 4.0).abs();
            let k0_cf = curvature_left_clamped_span0(l, r, alpha, t);
            assert!(
                (k0_spline - k0_cf).abs() / k0_spline.max(1e-12) < 1e-11,
                "Left-clamped span0 mismatch at t={t}: spline={k0_spline}, cf={k0_cf}"
            );

            let k1_spline = spline.curvature((1.0 + t) / 4.0).abs();
            let k1_cf = curvature_left_clamped_span1(l, r, alpha, 1.0 - t);
            assert!(
                (k1_spline - k1_cf).abs() / k1_spline.max(1e-12) < 1e-11,
                "Left-clamped span1 mismatch at t={t}: spline={k1_spline}, cf={k1_cf}"
            );
        }
    }
}
