//! Cubic `C^2` B-spline construction, midpoint insertion, and De Boor evaluation
//! (Section II-B and II-C of Elbanhawi, Simic & Jazar, 2015).

use alloc::vec;
use alloc::vec::Vec;

#[cfg(all(not(feature = "std"), not(test)))]
use crate::math::FloatExt;

use crate::geometry::Vec2;

/// A single evaluated sample along a [`CubicBSpline`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplineSample {
    /// Curve parameter `u` in `[0.0, 1.0]`.
    pub u: f64,
    /// Cumulative arc length `s` from the start of the curve (meters).
    pub s: f64,
    /// Position `c(u)`.
    pub position: Vec2,
    /// First parametric derivative `c'(u)`.
    pub velocity: Vec2,
    /// Second parametric derivative `c''(u)`.
    pub acceleration: Vec2,
    /// Tangent heading `atan2(y'(u), x'(u))` (radians).
    pub heading: f64,
    /// Signed geometric curvature `k(u) = (x'y'' - y'x'') / (x'^2 + y'^2)^(3/2)` (1/m).
    pub curvature: f64,
}

/// Computes signed geometric curvature from first and second parametric derivatives.
#[inline]
fn signed_curvature(velocity: Vec2, acceleration: Vec2) -> f64 {
    let speed_sq = velocity.norm_sq();
    if speed_sq <= 1e-18 {
        0.0
    } else {
        velocity.cross(acceleration) / (speed_sq * speed_sq.sqrt())
    }
}

/// Inserts a midpoint between every consecutive pair of waypoints as in Section II-C & Fig. 5.
///
/// For `K >= 3` waypoints, this produces `n = 2*K - 1` control points, yielding
/// `(n - 3) / 2 = K - 2` overlapping 5-point turning segments.
/// For `K == 2` (a straight line), intermediate points are inserted at `1/4, 1/2, 3/4`
/// so the resulting cubic B-spline has at least 4 control points.
#[must_use]
pub fn insert_midpoints(waypoints: &[Vec2]) -> Vec<Vec2> {
    match waypoints.len() {
        0 => Vec::new(),
        1 => vec![waypoints[0]],
        2 => {
            let a = waypoints[0];
            let b = waypoints[1];
            vec![a, a.lerp(b, 0.25), a.midpoint(b), a.lerp(b, 0.75), b]
        }
        k => {
            let mut pts = Vec::with_capacity(2 * k - 1);
            pts.push(waypoints[0]);
            for pair in waypoints.windows(2) {
                pts.push(pair[0].midpoint(pair[1]));
                pts.push(pair[1]);
            }
            pts
        }
    }
}

/// Constructs a clamped uniform knot vector in `[0.0, 1.0]` of length `n + degree + 1`.
///
/// # Panics
/// Panics if `num_control_points <= degree`.
#[must_use]
pub fn clamped_uniform_knots(num_control_points: usize, degree: usize) -> Vec<f64> {
    assert!(
        num_control_points > degree,
        "B-spline of degree {degree} requires at least {} control points, got {num_control_points}",
        degree + 1
    );
    let num_spans = num_control_points - degree;
    let mut knots = Vec::with_capacity(num_control_points + degree + 1);
    knots.extend(core::iter::repeat_n(0.0, degree + 1));
    for i in 1..num_spans {
        knots.push(i as f64 / num_spans as f64);
    }
    knots.extend(core::iter::repeat_n(1.0, degree + 1));
    knots
}

/// Evaluates a B-spline of given `degree` at parameter `u` using De Boor's algorithm
/// with zero heap allocations (supports `degree <= 5`).
pub(crate) fn de_boor_eval(control_points: &[Vec2], knots: &[f64], degree: usize, u: f64) -> Vec2 {
    debug_assert!(degree <= 5);
    let n = control_points.len();
    debug_assert_eq!(knots.len(), n + degree + 1);

    let u_min = knots[degree];
    let u_max = knots[n];
    let u = u.clamp(u_min, u_max);

    let k = find_knot_span(n, degree, u, knots);

    let mut d = [Vec2::new(0.0, 0.0); 6];
    for j in 0..=degree {
        d[j] = control_points[k - degree + j];
    }

    for r in 1..=degree {
        for j in (r..=degree).rev() {
            let i = k - degree + j;
            let denom = knots[i + degree + 1 - r] - knots[i];
            let alpha = if denom.abs() > 1e-15 {
                (u - knots[i]) / denom
            } else {
                0.0
            };
            d[j] = d[j - 1] * (1.0 - alpha) + d[j] * alpha;
        }
    }
    d[degree]
}

/// Finds knot span index `k` such that `knots[k] <= u < knots[k + 1]`
/// (with `k = n - 1` when `u == knots[n]`).
#[inline]
fn find_knot_span(n: usize, degree: usize, u: f64, knots: &[f64]) -> usize {
    if u >= knots[n] {
        return n - 1;
    }
    if u <= knots[degree] {
        return degree;
    }
    let mut low = degree;
    let mut high = n;
    let mut mid = (low + high) / 2;
    while u < knots[mid] || u >= knots[mid + 1] {
        if u < knots[mid] {
            high = mid;
        } else {
            low = mid;
        }
        mid = (low + high) / 2;
    }
    mid
}

/// Computes the control points and trimmed knot vector of the first derivative of a B-spline.
fn derivative_bspline(
    control_points: &[Vec2],
    knots: &[f64],
    degree: usize,
) -> (Vec<Vec2>, Vec<f64>) {
    let n = control_points.len();
    let mut deriv_pts = Vec::with_capacity(n.saturating_sub(1));
    let deg_f = degree as f64;
    for i in 0..n - 1 {
        let denom = knots[i + degree + 1] - knots[i + 1];
        if denom.abs() > 1e-15 {
            deriv_pts.push((control_points[i + 1] - control_points[i]) * (deg_f / denom));
        } else {
            deriv_pts.push(Vec2::new(0.0, 0.0));
        }
    }
    let deriv_knots = knots[1..knots.len() - 1].to_vec();
    (deriv_pts, deriv_knots)
}

/// A single global clamped cubic (`p = 3`) `C^2`-continuous B-spline trajectory.
#[derive(Debug, Clone)]
pub struct CubicBSpline {
    control_points: Vec<Vec2>,
    knots: Vec<f64>,
    d1_points: Vec<Vec2>,
    d1_knots: Vec<f64>,
    d2_points: Vec<Vec2>,
    d2_knots: Vec<f64>,
    d3_points: Vec<Vec2>,
    d3_knots: Vec<f64>,
}

impl CubicBSpline {
    /// Degree of a cubic B-spline (`p = 3`).
    pub const DEGREE: usize = 3;

    /// Builds a clamped cubic B-spline directly from control points (`len >= 4`).
    ///
    /// # Panics
    /// Panics if `control_points.len() < 4`.
    #[must_use]
    pub fn from_control_points(control_points: Vec<Vec2>) -> Self {
        assert!(
            control_points.len() > Self::DEGREE,
            "CubicBSpline requires at least 4 control points, got {}",
            control_points.len()
        );
        let knots = clamped_uniform_knots(control_points.len(), Self::DEGREE);
        let (d1_points, d1_knots) = derivative_bspline(&control_points, &knots, Self::DEGREE);
        let (d2_points, d2_knots) = derivative_bspline(&d1_points, &d1_knots, Self::DEGREE - 1);
        let (d3_points, d3_knots) = derivative_bspline(&d2_points, &d2_knots, Self::DEGREE - 2);
        Self {
            control_points,
            knots,
            d1_points,
            d1_knots,
            d2_points,
            d2_knots,
            d3_points,
            d3_knots,
        }
    }

    /// Builds a clamped cubic B-spline from RRT waypoints using midpoint insertion (Section II-C).
    ///
    /// # Panics
    /// Panics if `waypoints.len() < 2`.
    #[must_use]
    pub fn from_waypoints(waypoints: &[Vec2]) -> Self {
        assert!(
            waypoints.len() >= 2,
            "At least 2 waypoints are required to build a CubicBSpline"
        );
        let control_points = insert_midpoints(waypoints);
        Self::from_control_points(control_points)
    }

    /// Returns the spline control points (including inserted midpoints).
    #[inline]
    #[must_use]
    pub fn control_points(&self) -> &[Vec2] {
        &self.control_points
    }

    /// Returns the clamped uniform knot vector.
    #[inline]
    #[must_use]
    pub fn knots(&self) -> &[f64] {
        &self.knots
    }

    /// Evaluates position `c(u)` for `u` in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn position(&self, u: f64) -> Vec2 {
        de_boor_eval(&self.control_points, &self.knots, 3, u)
    }

    /// Evaluates first parametric derivative `c'(u)` for `u` in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn velocity(&self, u: f64) -> Vec2 {
        de_boor_eval(&self.d1_points, &self.d1_knots, 2, u)
    }

    /// Evaluates second parametric derivative `c''(u)` for `u` in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn acceleration(&self, u: f64) -> Vec2 {
        de_boor_eval(&self.d2_points, &self.d2_knots, 1, u)
    }

    /// Evaluates tangent heading `atan2(y'(u), x'(u))`.
    #[inline]
    #[must_use]
    pub fn heading(&self, u: f64) -> f64 {
        self.velocity(u).angle()
    }

    /// Evaluates signed geometric curvature `k(u)` in `1/m`.
    #[inline]
    #[must_use]
    pub fn curvature(&self, u: f64) -> f64 {
        signed_curvature(self.velocity(u), self.acceleration(u))
    }

    /// Evaluates the exact analytical worst-case curvature derivative magnitude `|dk/ds|` (1/m^2)
    /// at parameter `u in [0.0, 1.0]`.
    ///
    /// Because a cubic B-spline is `C^2`, its third parametric derivative `c'''(u)` is piecewise
    /// constant and jumps at interior knots. Whenever `u` lies on an interior knot (within
    /// `1e-12`), this returns `max(|dk/ds(u^-)|, |dk/ds(u^+)|)` across both adjacent knot spans.
    #[must_use]
    pub fn max_abs_curvature_rate_ds(&self, u: f64) -> f64 {
        let u = u.clamp(0.0, 1.0);
        let vel = self.velocity(u);
        let speed_sq = vel.norm_sq();
        if speed_sq <= 1e-18 {
            return 0.0;
        }
        let acc = self.acceleration(u);
        let cross_va = vel.cross(acc);
        let dot_va = vel.dot(acc);
        let sp6 = speed_sq * speed_sq * speed_sq;

        let eval_span = |span_idx: usize| -> f64 {
            let jerk = self.d3_points[span_idx];
            let dk_ds = (vel.cross(jerk) * speed_sq - 3.0 * cross_va * dot_va) / sp6;
            dk_ds.abs()
        };

        let n_spans = self.d3_points.len();
        let span = find_knot_span(n_spans, 0, u, &self.d3_knots);
        let mut max_rate = eval_span(span);
        if span > 0 && (u - self.d3_knots[span]).abs() <= 1e-12 {
            max_rate = max_rate.max(eval_span(span - 1));
        }
        if span + 1 < n_spans && (self.d3_knots[span + 1] - u).abs() <= 1e-12 {
            max_rate = max_rate.max(eval_span(span + 1));
        }
        max_rate
    }

    /// Returns the strictly interior knot parameters (where `c'''(u)` may jump).
    #[inline]
    pub(crate) fn interior_knots(&self) -> &[f64] {
        if self.d3_knots.len() > 2 {
            &self.d3_knots[1..self.d3_knots.len() - 1]
        } else {
            &[]
        }
    }

    /// Evaluates position, derivatives, heading, and signed curvature at `u`.
    #[must_use]
    pub fn eval(&self, u: f64, cumulative_s: f64) -> SplineSample {
        let position = self.position(u);
        self.eval_with_position(u, cumulative_s, position)
    }

    fn eval_with_position(&self, u: f64, cumulative_s: f64, position: Vec2) -> SplineSample {
        let velocity = self.velocity(u);
        let acceleration = self.acceleration(u);
        SplineSample {
            u,
            s: cumulative_s,
            position,
            velocity,
            acceleration,
            heading: velocity.angle(),
            curvature: signed_curvature(velocity, acceleration),
        }
    }

    /// Samples the spline uniformly in `u in [0, 1]` with `num_samples >= 2` points,
    /// computing cumulative chordal arc length `s`.
    #[must_use]
    pub fn sample(&self, num_samples: usize) -> Vec<SplineSample> {
        let n = num_samples.max(2);
        let mut out = Vec::with_capacity(n);
        let mut s = 0.0;
        let mut prev_pos = self.position(0.0);
        for i in 0..n {
            let u = i as f64 / (n - 1) as f64;
            let pos = if i == 0 { prev_pos } else { self.position(u) };
            if i > 0 {
                s += prev_pos.distance(pos);
            }
            prev_pos = pos;
            out.push(self.eval_with_position(u, s, pos));
        }
        out
    }

    /// Approximates total arc length (meters) using `num_samples` evaluations.
    #[must_use]
    pub fn arc_length(&self, num_samples: usize) -> f64 {
        let n = num_samples.max(2);
        let mut length = 0.0;
        let mut prev = self.position(0.0);
        for i in 1..n {
            let u = i as f64 / (n - 1) as f64;
            let curr = self.position(u);
            length += prev.distance(curr);
            prev = curr;
        }
        length
    }

    /// Computes maximum absolute curvature `max |k(u)|` across `num_samples` points.
    #[must_use]
    pub fn max_curvature(&self, num_samples: usize) -> f64 {
        let n = num_samples.max(2);
        let mut max_k = 0.0f64;
        for i in 0..n {
            let u = i as f64 / (n - 1) as f64;
            max_k = max_k.max(self.curvature(u).abs());
        }
        max_k
    }

    /// Approximates integrated squared curvature energy `integral k(s)^2 ds` (1/m)
    /// with zero heap allocations.
    #[must_use]
    pub fn curvature_energy(&self, num_samples: usize) -> f64 {
        let n = num_samples.max(2);
        let mut energy = 0.0;
        let mut prev_pos = self.position(0.0);
        let mut prev_k = self.curvature(0.0);
        for i in 1..n {
            let u = i as f64 / (n - 1) as f64;
            let pos = self.position(u);
            let k = self.curvature(u);
            let ds = prev_pos.distance(pos);
            energy += 0.5 * (prev_k * prev_k + k * k) * ds;
            prev_pos = pos;
            prev_k = k;
        }
        energy
    }
}

/// Inserts subdivision control points along each waypoint leg suitable for a clamped quintic
/// (`p = 5`, `C^4`) B-spline with exact terminal headings, zero terminal curvature, and zero
/// terminal curvature derivative (`dk/ds = 0`).
///
/// For `K >= 3` waypoints, inserts 3 interior points on the first and last legs (ensuring 4
/// collinear boundary control points on each end so `k(0) = k'(0) = k(1) = k'(1) = 0`) and 2
/// interior points (`1/3`, `2/3`) on all middle legs.
#[must_use]
pub fn insert_quintic_subdivisions(waypoints: &[Vec2]) -> Vec<Vec2> {
    match waypoints.len() {
        0 => Vec::new(),
        1 => vec![waypoints[0]],
        2 => {
            let a = waypoints[0];
            let b = waypoints[1];
            (0..=5).map(|i| a.lerp(b, i as f64 / 5.0)).collect()
        }
        k => {
            let mut pts = Vec::with_capacity(3 * k + 2);
            pts.push(waypoints[0]);
            for (seg_idx, pair) in waypoints.windows(2).enumerate() {
                let a = pair[0];
                let b = pair[1];
                if seg_idx == 0 || seg_idx + 2 == k {
                    pts.push(a.lerp(b, 0.25));
                    pts.push(a.lerp(b, 0.50));
                    pts.push(a.lerp(b, 0.75));
                } else {
                    pts.push(a.lerp(b, 1.0 / 3.0));
                    pts.push(a.lerp(b, 2.0 / 3.0));
                }
                pts.push(b);
            }
            pts
        }
    }
}

/// A single global clamped quintic (`p = 5`) `C^4`-continuous B-spline trajectory.
///
/// Unlike [`CubicBSpline`] (which is `C^2` with piecewise-constant jumps in `c'''(u)` and `dk/ds`
/// at interior knots), a clamped quintic B-spline guarantees **analytically continuous curvature
/// derivative `dk/ds` (smooth steering velocity) and finite steering jerk** across every knot.
#[derive(Debug, Clone)]
pub struct QuinticBSpline {
    control_points: Vec<Vec2>,
    knots: Vec<f64>,
    d1_points: Vec<Vec2>,
    d1_knots: Vec<f64>,
    d2_points: Vec<Vec2>,
    d2_knots: Vec<f64>,
    d3_points: Vec<Vec2>,
    d3_knots: Vec<f64>,
}

impl QuinticBSpline {
    /// Degree of a quintic B-spline (`p = 5`).
    pub const DEGREE: usize = 5;

    /// Builds a clamped quintic B-spline directly from control points (`len >= 6`).
    ///
    /// # Panics
    /// Panics if `control_points.len() < 6`.
    #[must_use]
    pub fn from_control_points(control_points: Vec<Vec2>) -> Self {
        assert!(
            control_points.len() > Self::DEGREE,
            "QuinticBSpline requires at least 6 control points, got {}",
            control_points.len()
        );
        let knots = clamped_uniform_knots(control_points.len(), Self::DEGREE);
        let (d1_points, d1_knots) = derivative_bspline(&control_points, &knots, Self::DEGREE);
        let (d2_points, d2_knots) = derivative_bspline(&d1_points, &d1_knots, Self::DEGREE - 1);
        let (d3_points, d3_knots) = derivative_bspline(&d2_points, &d2_knots, Self::DEGREE - 2);
        Self {
            control_points,
            knots,
            d1_points,
            d1_knots,
            d2_points,
            d2_knots,
            d3_points,
            d3_knots,
        }
    }

    /// Builds a clamped quintic (`C^4`) B-spline from waypoints using [`insert_quintic_subdivisions`].
    ///
    /// # Panics
    /// Panics if `waypoints.len() < 2`.
    #[must_use]
    pub fn from_waypoints(waypoints: &[Vec2]) -> Self {
        assert!(
            waypoints.len() >= 2,
            "At least 2 waypoints are required to build a QuinticBSpline"
        );
        Self::from_control_points(insert_quintic_subdivisions(waypoints))
    }

    /// Returns the spline control points.
    #[inline]
    #[must_use]
    pub fn control_points(&self) -> &[Vec2] {
        &self.control_points
    }

    /// Returns the clamped uniform knot vector.
    #[inline]
    #[must_use]
    pub fn knots(&self) -> &[f64] {
        &self.knots
    }

    /// Returns the strictly interior knots in `(0, 1)`.
    #[inline]
    #[must_use]
    pub fn interior_knots(&self) -> &[f64] {
        let end = self.knots.len().saturating_sub(Self::DEGREE + 1);
        &self.knots[Self::DEGREE + 1..end]
    }

    /// Evaluates position `c(u)` for `u` in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn position(&self, u: f64) -> Vec2 {
        de_boor_eval(&self.control_points, &self.knots, 5, u)
    }

    /// Evaluates first parametric derivative `c'(u)` for `u` in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn velocity(&self, u: f64) -> Vec2 {
        de_boor_eval(&self.d1_points, &self.d1_knots, 4, u)
    }

    /// Evaluates second parametric derivative `c''(u)` for `u` in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn acceleration(&self, u: f64) -> Vec2 {
        de_boor_eval(&self.d2_points, &self.d2_knots, 3, u)
    }

    /// Evaluates third parametric derivative (jerk) `c'''(u)` for `u` in `[0.0, 1.0]`.
    /// Because a quintic B-spline is `C^4`, `c'''(u)` is continuous across every interior knot.
    #[inline]
    #[must_use]
    pub fn jerk(&self, u: f64) -> Vec2 {
        de_boor_eval(&self.d3_points, &self.d3_knots, 2, u)
    }

    /// Evaluates tangent heading `atan2(y'(u), x'(u))`.
    #[inline]
    #[must_use]
    pub fn heading(&self, u: f64) -> f64 {
        self.velocity(u).angle()
    }

    /// Evaluates signed geometric curvature `k(u)` in `1/m`.
    #[inline]
    #[must_use]
    pub fn curvature(&self, u: f64) -> f64 {
        signed_curvature(self.velocity(u), self.acceleration(u))
    }

    /// Evaluates the exact continuous curvature derivative with respect to arc length `dk/ds`
    /// (in `1/m^2`) at parameter `u in [0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn curvature_rate_ds(&self, u: f64) -> f64 {
        let v = self.velocity(u);
        let speed_sq = v.norm_sq();
        if speed_sq <= 1e-18 {
            return 0.0;
        }
        let a = self.acceleration(u);
        let j = self.jerk(u);
        let speed6 = speed_sq * speed_sq * speed_sq;
        (v.cross(j) * speed_sq - 3.0 * v.cross(a) * v.dot(a)) / speed6
    }

    /// Evaluates position, derivatives, heading, and signed curvature at `u`.
    #[must_use]
    pub fn eval(&self, u: f64, cumulative_s: f64) -> SplineSample {
        let pos = self.position(u);
        let velocity = self.velocity(u);
        let acceleration = self.acceleration(u);
        SplineSample {
            u,
            s: cumulative_s,
            position: pos,
            velocity,
            acceleration,
            heading: velocity.angle(),
            curvature: signed_curvature(velocity, acceleration),
        }
    }

    /// Samples the spline uniformly in `u in [0, 1]` with `num_samples >= 2` points,
    /// computing cumulative chordal arc length `s`.
    #[must_use]
    pub fn sample(&self, num_samples: usize) -> Vec<SplineSample> {
        let n = num_samples.max(2);
        let mut out = Vec::with_capacity(n);
        let mut s = 0.0;
        let mut prev_pos = self.position(0.0);
        for i in 0..n {
            let u = i as f64 / (n - 1) as f64;
            let pos = if i == 0 { prev_pos } else { self.position(u) };
            if i > 0 {
                s += prev_pos.distance(pos);
            }
            prev_pos = pos;
            let velocity = self.velocity(u);
            let acceleration = self.acceleration(u);
            out.push(SplineSample {
                u,
                s,
                position: pos,
                velocity,
                acceleration,
                heading: velocity.angle(),
                curvature: signed_curvature(velocity, acceleration),
            });
        }
        out
    }

    /// Approximates total arc length (meters) using `num_samples` evaluations.
    #[must_use]
    pub fn arc_length(&self, num_samples: usize) -> f64 {
        let n = num_samples.max(2);
        let mut length = 0.0;
        let mut prev = self.position(0.0);
        for i in 1..n {
            let u = i as f64 / (n - 1) as f64;
            let curr = self.position(u);
            length += prev.distance(curr);
            prev = curr;
        }
        length
    }

    /// Computes maximum absolute curvature `max |k(u)|` across `num_samples` points.
    #[must_use]
    pub fn max_curvature(&self, num_samples: usize) -> f64 {
        let n = num_samples.max(2);
        let mut max_k = 0.0f64;
        for i in 0..n {
            let u = i as f64 / (n - 1) as f64;
            max_k = max_k.max(self.curvature(u).abs());
        }
        max_k
    }

    /// Approximates integrated squared curvature energy `integral k(s)^2 ds` (1/m)
    /// with zero heap allocations.
    #[must_use]
    pub fn curvature_energy(&self, num_samples: usize) -> f64 {
        let n = num_samples.max(2);
        let mut energy = 0.0;
        let mut prev_pos = self.position(0.0);
        let mut prev_k = self.curvature(0.0);
        for i in 1..n {
            let u = i as f64 / (n - 1) as f64;
            let pos = self.position(u);
            let k = self.curvature(u);
            let ds = prev_pos.distance(pos);
            energy += 0.5 * (prev_k * prev_k + k * k) * ds;
            prev_pos = pos;
            prev_k = k;
        }
        energy
    }
}

/// Knot-clamping configuration of a 5-point turning segment inside a global clamped cubic B-spline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TurnArcClamping {
    /// Interior uniform turning segment (`[0, 1, 2, 3, 4, 5, 6, 7, 8]`, spanning `m1` to `m2`).
    #[default]
    Uniform,
    /// First turning segment of a `K >= 4` clamped spline (`[0, 0, 0, 0, 1, 2, 3, 4, 5]`, `prev` to `m2`).
    StartClamped,
    /// Last turning segment of a `K >= 4` clamped spline (`[0, 1, 2, 3, 4, 5, 5, 5, 5]`, `m1` to `next`).
    EndClamped,
    /// Standalone `K = 3` both-ends-clamped spline (`[0, 0, 0, 0, 0.5, 1, 1, 1, 1]`, `prev` to `next`).
    BothClamped,
}

impl TurnArcClamping {
    /// Constructs a [`TurnArcClamping`] variant from start/end boundary flags.
    #[inline]
    #[must_use]
    pub const fn from_flags(clamp_start: bool, clamp_end: bool) -> Self {
        match (clamp_start, clamp_end) {
            (false, false) => Self::Uniform,
            (true, false) => Self::StartClamped,
            (false, true) => Self::EndClamped,
            (true, true) => Self::BothClamped,
        }
    }
}

/// Evaluates points along the local uniform interior cubic B-spline corner arc for a
/// 3-waypoint turn `(prev, corner, next)` with midpoint insertion `[prev, m1, corner, m2, next]`.
///
/// The uniform interior spans cover the exact curved region from `m1` past `corner` to `m2`,
/// which is guaranteed to lie inside the triangle `(m1, corner, m2)` by the convex-hull property.
/// Note that first/last clamped boundary turns of a global spline deviate further inward toward
/// the corner; use [`sample_clamped_turn_arc`] when exact boundary-clamped geometry is required.
#[must_use]
pub fn sample_local_turn_arc(
    prev: Vec2,
    corner: Vec2,
    next: Vec2,
    samples_per_span: usize,
) -> Vec<Vec2> {
    sample_clamped_turn_arc(
        prev,
        corner,
        next,
        TurnArcClamping::Uniform,
        samples_per_span,
    )
}

/// Streams points along the exact 5-point cubic B-spline turning arc for `(prev, corner, next)`
/// under the specified [`TurnArcClamping`] configuration with **zero heap allocations**.
///
/// Invokes `f(point)` for each evaluated sample in order and short-circuits immediately, returning
/// `false`, if `f` returns `false`. Returns `true` if all samples pass.
#[must_use]
pub fn try_for_each_clamped_turn_arc_point<F>(
    prev: Vec2,
    corner: Vec2,
    next: Vec2,
    clamping: TurnArcClamping,
    samples_per_span: usize,
    mut f: F,
) -> bool
where
    F: FnMut(Vec2) -> bool,
{
    let m1 = prev.midpoint(corner);
    let m2 = corner.midpoint(next);
    let pts = [prev, m1, corner, m2, next];
    let (knots, u_start, u_end) = match clamping {
        TurnArcClamping::Uniform => ([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], 3.0, 5.0),
        TurnArcClamping::StartClamped => ([0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0], 0.0, 2.0),
        TurnArcClamping::EndClamped => ([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 5.0, 5.0], 3.0, 5.0),
        TurnArcClamping::BothClamped => ([0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0], 0.0, 1.0),
    };
    let steps = samples_per_span.max(2);
    let total = 2 * steps;
    let u_span = u_end - u_start;
    for i in 0..=total {
        let u = u_start + u_span * (i as f64 / total as f64);
        if !f(de_boor_eval(&pts, &knots, 3, u)) {
            return false;
        }
    }
    true
}

/// Streams `(position, heading)` poses along the exact 5-point cubic B-spline turning arc
/// for `(prev, corner, next)` under the specified [`TurnArcClamping`] configuration with
/// **zero heap allocations**.
///
/// Heading is computed from the exact analytical first derivative `c'(u)` on the stack,
/// enabling oriented multi-circle and OBB vehicle footprint checks along curved turns.
#[must_use]
pub fn try_for_each_clamped_turn_arc_pose<F>(
    prev: Vec2,
    corner: Vec2,
    next: Vec2,
    clamping: TurnArcClamping,
    samples_per_span: usize,
    mut f: F,
) -> bool
where
    F: FnMut(crate::geometry::Pose2D) -> bool,
{
    let m1 = prev.midpoint(corner);
    let m2 = corner.midpoint(next);
    let pts = [prev, m1, corner, m2, next];
    let (knots, u_start, u_end) = match clamping {
        TurnArcClamping::Uniform => ([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], 3.0, 5.0),
        TurnArcClamping::StartClamped => ([0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0], 0.0, 2.0),
        TurnArcClamping::EndClamped => ([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 5.0, 5.0], 3.0, 5.0),
        TurnArcClamping::BothClamped => ([0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0], 0.0, 1.0),
    };
    let mut d1_pts = [Vec2::new(0.0, 0.0); 4];
    for i in 0..4 {
        let denom: f64 = knots[i + 4] - knots[i + 1];
        if denom.abs() > 1e-15 {
            d1_pts[i] = (pts[i + 1] - pts[i]) * (3.0 / denom);
        }
    }
    let d1_knots = &knots[1..8];
    let steps = samples_per_span.max(2);
    let total = 2 * steps;
    let u_span = u_end - u_start;
    let fallback_heading = (next - prev).angle();
    for i in 0..=total {
        let u = u_start + u_span * (i as f64 / total as f64);
        let pos = de_boor_eval(&pts, &knots, 3, u);
        let vel = de_boor_eval(&d1_pts, d1_knots, 2, u);
        let theta = if vel.norm_sq() > 1e-18 {
            vel.angle()
        } else {
            fallback_heading
        };
        if !f(crate::geometry::Pose2D::new(pos.x, pos.y, theta)) {
            return false;
        }
    }
    true
}

/// Visits every point along the exact 5-point cubic B-spline turning arc for `(prev, corner, next)`
/// under the specified [`TurnArcClamping`] configuration with **zero heap allocations**.
pub fn for_each_clamped_turn_arc_point<F>(
    prev: Vec2,
    corner: Vec2,
    next: Vec2,
    clamping: TurnArcClamping,
    samples_per_span: usize,
    mut f: F,
) where
    F: FnMut(Vec2),
{
    let _ =
        try_for_each_clamped_turn_arc_point(prev, corner, next, clamping, samples_per_span, |pt| {
            f(pt);
            true
        });
}

/// Evaluates points along the exact 5-point cubic B-spline turning arc for `(prev, corner, next)`
/// under the specified [`TurnArcClamping`] configuration.
#[must_use]
pub fn sample_clamped_turn_arc(
    prev: Vec2,
    corner: Vec2,
    next: Vec2,
    clamping: TurnArcClamping,
    samples_per_span: usize,
) -> Vec<Vec2> {
    let steps = samples_per_span.max(2);
    let mut out = Vec::with_capacity(2 * steps + 1);
    for_each_clamped_turn_arc_point(prev, corner, next, clamping, samples_per_span, |pt| {
        out.push(pt);
    });
    out
}

#[cfg(test)]
mod tests {
    use core::f64::consts::FRAC_PI_2;

    use crate::geometry::angle_diff;

    use super::*;

    #[test]
    fn insert_midpoints_length_formula_and_edge_cases() {
        assert!(insert_midpoints(&[]).is_empty());

        let one = [Vec2::new(1.0, 2.0)];
        assert_eq!(insert_midpoints(&one), vec![Vec2::new(1.0, 2.0)]);

        let two = [Vec2::new(0.0, 0.0), Vec2::new(4.0, 8.0)];
        let pts2 = insert_midpoints(&two);
        assert_eq!(pts2.len(), 5);
        assert_eq!(pts2[0], Vec2::new(0.0, 0.0));
        assert_eq!(pts2[1], Vec2::new(1.0, 2.0));
        assert_eq!(pts2[2], Vec2::new(2.0, 4.0));
        assert_eq!(pts2[3], Vec2::new(3.0, 6.0));
        assert_eq!(pts2[4], Vec2::new(4.0, 8.0));

        // For K >= 3, length is strictly 2*K - 1.
        for k in 3..=10 {
            let wps: Vec<Vec2> = (0..k)
                .map(|i| Vec2::new(i as f64 * 2.0, i as f64))
                .collect();
            let cp = insert_midpoints(&wps);
            assert_eq!(cp.len(), 2 * k - 1);
            for (idx, wp) in wps.iter().enumerate() {
                assert_eq!(cp[2 * idx], *wp);
            }
            for idx in 0..(k - 1) {
                assert_eq!(cp[2 * idx + 1], wps[idx].midpoint(wps[idx + 1]));
            }
        }
    }

    #[test]
    fn two_waypoint_straight_line_zero_curvature_and_exact_length() {
        let a = Vec2::new(1.0, 2.0);
        let b = Vec2::new(9.0, 8.0); // distance = 10.0
        let spline = CubicBSpline::from_waypoints(&[a, b]);

        assert!(spline.position(0.0).distance(a) < 1e-12);
        assert!(spline.position(1.0).distance(b) < 1e-12);
        assert!((spline.arc_length(100) - 10.0).abs() < 1e-10);
        assert!(spline.max_curvature(200) < 1e-12);
        assert!(spline.curvature_energy(200).abs() < 1e-12);

        let expected_heading = (b - a).angle();
        for s in spline.sample(50) {
            assert!(angle_diff(s.heading, expected_heading).abs() < 1e-10);
            assert!(s.curvature.abs() < 1e-12);
        }
    }

    #[test]
    fn boundary_heading_and_zero_curvature_on_collinear_legs() {
        // Multi-waypoint curved path with explicit start and end legs.
        let waypoints = [
            Vec2::new(0.0, 0.0),
            Vec2::new(5.0, 0.0),
            Vec2::new(10.0, 5.0),
            Vec2::new(10.0, 12.0),
            Vec2::new(4.0, 16.0),
        ];
        let spline = CubicBSpline::from_waypoints(&waypoints);

        // Start and end positions interpolated exactly.
        assert!(spline.position(0.0).distance(waypoints[0]) < 1e-12);
        assert!(spline.position(1.0).distance(*waypoints.last().unwrap()) < 1e-12);

        // Start and end tangents align with first and last legs.
        let start_leg_angle = (waypoints[1] - waypoints[0]).angle();
        let end_leg_angle =
            (waypoints[waypoints.len() - 1] - waypoints[waypoints.len() - 2]).angle();
        assert!(angle_diff(spline.heading(0.0), start_leg_angle).abs() < 1e-10);
        assert!(angle_diff(spline.heading(1.0), end_leg_angle).abs() < 1e-10);

        // Collinear first 3 and last 3 control points force zero curvature at both ends.
        assert!(spline.curvature(0.0).abs() < 1e-10);
        assert!(spline.curvature(1.0).abs() < 1e-10);
    }

    #[test]
    fn curvature_energy_non_negative_and_positive_on_curves() {
        let curved = CubicBSpline::from_waypoints(&[
            Vec2::new(0.0, 0.0),
            Vec2::new(4.0, 0.0),
            Vec2::new(4.0, 4.0),
            Vec2::new(8.0, 4.0),
        ]);
        let energy = curved.curvature_energy(200);
        assert!(energy.is_finite() && energy > 0.0);

        // Tighter turn produces higher curvature energy.
        let gentle = CubicBSpline::from_waypoints(&[
            Vec2::new(0.0, 0.0),
            Vec2::new(8.0, 0.0),
            Vec2::new(16.0, 2.0),
        ]);
        let sharp = CubicBSpline::from_waypoints(&[
            Vec2::new(0.0, 0.0),
            Vec2::new(4.0, 0.0),
            Vec2::new(4.0, 4.0),
        ]);
        assert!(sharp.curvature_energy(200) > gentle.curvature_energy(200));
    }

    #[test]
    fn clamped_knots_and_local_turn_arc_convex_hull() {
        let knots = clamped_uniform_knots(6, 3);
        assert_eq!(knots.len(), 10);
        assert_eq!(&knots[..4], &[0.0, 0.0, 0.0, 0.0]);
        assert_eq!(&knots[6..], &[1.0, 1.0, 1.0, 1.0]);
        for w in knots.windows(2) {
            assert!(w[1] >= w[0]);
        }

        // Turn arc must stay within the bounding box of triangle (m1, corner, m2).
        let prev = Vec2::new(0.0, 0.0);
        let corner = Vec2::new(4.0, 0.0);
        let next = Vec2::new(4.0, 4.0);
        let m1 = prev.midpoint(corner); // (2, 0)
        let m2 = corner.midpoint(next); // (4, 2)
        let arc = sample_local_turn_arc(prev, corner, next, 8);
        assert_eq!(arc.len(), 17);
        assert!(arc.first().unwrap().distance(m1) < 1e-10);
        assert!(arc.last().unwrap().distance(m2) < 1e-10);
        for p in &arc {
            assert!(p.x >= 2.0 - 1e-9 && p.x <= 4.0 + 1e-9);
            assert!(p.y >= -1e-9 && p.y <= 2.0 + 1e-9);
        }

        // Heading evaluation at clamped ends matches eval().
        let spline = CubicBSpline::from_waypoints(&[prev, corner, next]);
        let s0 = spline.eval(0.0, 0.0);
        let s1 = spline.eval(1.0, spline.arc_length(50));
        assert!(angle_diff(s0.heading, 0.0).abs() < 1e-10);
        assert!(angle_diff(s1.heading, FRAC_PI_2).abs() < 1e-10);
        // Clamping out-of-range u.
        assert_eq!(spline.position(-0.5), spline.position(0.0));
        assert_eq!(spline.position(1.5), spline.position(1.0));
    }

    #[test]
    #[should_panic(expected = "At least 2 waypoints")]
    fn from_waypoints_rejects_single_waypoint() {
        let _ = CubicBSpline::from_waypoints(&[Vec2::new(0.0, 0.0)]);
    }

    #[test]
    #[should_panic(expected = "at least 4 control points")]
    fn from_control_points_rejects_too_few() {
        let _ = CubicBSpline::from_control_points(vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(2.0, 0.0),
        ]);
    }

    #[test]
    fn analytical_curvature_rate_matches_finite_differences_and_knot_limits() {
        let spline = CubicBSpline::from_waypoints(&[
            Vec2::new(0.0, 0.0),
            Vec2::new(5.0, 0.0),
            Vec2::new(9.0, 4.0),
            Vec2::new(9.0, 10.0),
            Vec2::new(15.0, 12.0),
        ]);

        // Inside smooth spans, analytical |dk/ds| matches tiny centered finite differences.
        let eps = 1e-6;
        for &u in &[0.08, 0.25, 0.42, 0.58, 0.75, 0.91] {
            let exact = spline.max_abs_curvature_rate_ds(u);
            let p_l = spline.position(u - eps);
            let p_r = spline.position(u + eps);
            let ds = p_l.distance(p_r);
            let fd = (spline.curvature(u + eps) - spline.curvature(u - eps)).abs() / ds;
            assert!(
                (exact - fd).abs() / exact.max(1e-9) < 1e-5,
                "Analytical |dk/ds| mismatch at u={u}: exact={exact}, fd={fd}"
            );
        }

        // At every interior knot, max_abs_curvature_rate_ds equals max of one-sided limits.
        for &u_k in spline.interior_knots() {
            let at_knot = spline.max_abs_curvature_rate_ds(u_k);
            let left = spline.max_abs_curvature_rate_ds(u_k - 1e-9);
            let right = spline.max_abs_curvature_rate_ds(u_k + 1e-9);
            let expected = left.max(right);
            assert!(
                (at_knot - expected).abs() / expected.max(1e-9) < 1e-6,
                "Knot limit mismatch at u={u_k}: at_knot={at_knot}, expected={expected}"
            );
        }
    }

    #[test]
    fn sample_clamped_turn_arc_matches_global_boundary_and_interior_spans() {
        let wps = [
            Vec2::new(0.0, 0.0),
            Vec2::new(4.0, 0.0),
            Vec2::new(4.0, 4.0),
            Vec2::new(8.0, 4.0),
            Vec2::new(8.0, 8.0),
        ];
        let global = CubicBSpline::from_waypoints(&wps);
        // 5 waypoints -> 9 control points -> 6 uniform spans in [0, 1].
        // Corner 1 (left-clamped): spans [0, 2/6].
        let first_arc =
            sample_clamped_turn_arc(wps[0], wps[1], wps[2], TurnArcClamping::StartClamped, 8);
        for (i, &p) in first_arc.iter().enumerate() {
            let u = (2.0 / 6.0) * (i as f64 / (first_arc.len() - 1) as f64);
            assert!(p.distance(global.position(u)) < 1e-12);
        }
        // Corner 2 (uniform interior): spans [2/6, 4/6].
        let mid_arc = sample_clamped_turn_arc(wps[1], wps[2], wps[3], TurnArcClamping::Uniform, 8);
        for (i, &p) in mid_arc.iter().enumerate() {
            let u = (2.0 / 6.0) + (2.0 / 6.0) * (i as f64 / (mid_arc.len() - 1) as f64);
            assert!(p.distance(global.position(u)) < 1e-12);
        }
        // Corner 3 (right-clamped): spans [4/6, 1].
        let last_arc =
            sample_clamped_turn_arc(wps[2], wps[3], wps[4], TurnArcClamping::EndClamped, 8);
        for (i, &p) in last_arc.iter().enumerate() {
            let u = (4.0 / 6.0) + (2.0 / 6.0) * (i as f64 / (last_arc.len() - 1) as f64);
            assert!(p.distance(global.position(u)) < 1e-12);
        }
        // Standalone K=3 (both-clamped): spans [0, 1].
        let k3 = CubicBSpline::from_waypoints(&wps[0..3]);
        let both_arc =
            sample_clamped_turn_arc(wps[0], wps[1], wps[2], TurnArcClamping::BothClamped, 8);
        for (i, &p) in both_arc.iter().enumerate() {
            let u = i as f64 / (both_arc.len() - 1) as f64;
            assert!(p.distance(k3.position(u)) < 1e-12);
        }
    }
}
