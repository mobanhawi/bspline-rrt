//! Core 2D geometry primitives: vectors, poses, bounding boxes, and angle helpers.

use core::f64::consts::PI;
use core::ops::{Add, Div, Mul, Neg, Sub};

#[cfg(all(not(feature = "std"), not(test)))]
use crate::math::FloatExt;

/// A 2D point or vector in meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vec2 {
    /// X coordinate (meters).
    pub x: f64,
    /// Y coordinate (meters).
    pub y: f64,
}

impl Vec2 {
    /// Creates a new 2D vector.
    #[inline]
    #[must_use]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    /// Creates a unit vector pointing in direction `theta` (radians).
    #[inline]
    #[must_use]
    pub fn from_angle(theta: f64) -> Self {
        let (y, x) = theta.sin_cos();
        Self { x, y }
    }

    /// Squared Euclidean norm.
    #[inline]
    #[must_use]
    pub fn norm_sq(self) -> f64 {
        self.x * self.x + self.y * self.y
    }

    /// Euclidean norm.
    #[inline]
    #[must_use]
    pub fn norm(self) -> f64 {
        self.x.hypot(self.y)
    }

    /// Squared Euclidean distance to `other`.
    #[inline]
    #[must_use]
    pub fn distance_sq(self, other: Self) -> f64 {
        (self - other).norm_sq()
    }

    /// Euclidean distance to `other`.
    #[inline]
    #[must_use]
    pub fn distance(self, other: Self) -> f64 {
        (self - other).norm()
    }

    /// Dot product.
    #[inline]
    #[must_use]
    pub fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y
    }

    /// 2D scalar cross product (`self.x * other.y - self.y * other.x`).
    #[inline]
    #[must_use]
    pub fn cross(self, other: Self) -> f64 {
        self.x * other.y - self.y * other.x
    }

    /// Returns a normalized unit vector, or `None` if norm is below `1e-12`.
    #[inline]
    #[must_use]
    pub fn normalized(self) -> Option<Self> {
        let n = self.norm();
        if n > 1e-12 {
            Some(Self::new(self.x / n, self.y / n))
        } else {
            None
        }
    }

    /// Midpoint between `self` and `other`.
    #[inline]
    #[must_use]
    pub fn midpoint(self, other: Self) -> Self {
        Self::new(0.5 * (self.x + other.x), 0.5 * (self.y + other.y))
    }

    /// Linear interpolation: `(1 - t) * self + t * other`.
    #[inline]
    #[must_use]
    pub fn lerp(self, other: Self, t: f64) -> Self {
        Self::new(
            self.x + (other.x - self.x) * t,
            self.y + (other.y - self.y) * t,
        )
    }

    /// Angle of this vector in `[-pi, pi]`.
    #[inline]
    #[must_use]
    pub fn angle(self) -> f64 {
        self.y.atan2(self.x)
    }

    /// Rotates this vector counter-clockwise by `angle` radians.
    #[inline]
    #[must_use]
    pub fn rotate(self, angle: f64) -> Self {
        let (s, c) = angle.sin_cos();
        Self::new(self.x * c - self.y * s, self.x * s + self.y * c)
    }

    /// Returns `true` if both components are finite (not `NaN` or infinite).
    #[inline]
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }
}

impl Add for Vec2 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y)
    }
}

impl Sub for Vec2 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y)
    }
}

impl Mul<f64> for Vec2 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self::new(self.x * rhs, self.y * rhs)
    }
}

impl Mul<Vec2> for f64 {
    type Output = Vec2;
    #[inline]
    fn mul(self, rhs: Vec2) -> Vec2 {
        Vec2::new(self * rhs.x, self * rhs.y)
    }
}

impl Div<f64> for Vec2 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f64) -> Self {
        Self::new(self.x / rhs, self.y / rhs)
    }
}

impl Neg for Vec2 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y)
    }
}

/// Configuration `q = [x, y, theta]` of a car-like vehicle in the global frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose2D {
    /// X position (meters).
    pub x: f64,
    /// Y position (meters).
    pub y: f64,
    /// Heading angle in radians.
    pub theta: f64,
}

impl Pose2D {
    /// Creates a new pose with heading normalized to `[-pi, pi]`.
    #[inline]
    #[must_use]
    pub fn new(x: f64, y: f64, theta: f64) -> Self {
        Self {
            x,
            y,
            theta: wrap_angle(theta),
        }
    }

    /// Returns the 2D position `(x, y)`.
    #[inline]
    #[must_use]
    pub const fn position(self) -> Vec2 {
        Vec2::new(self.x, self.y)
    }

    /// Returns the unit forward heading vector `(cos(theta), sin(theta))`.
    #[inline]
    #[must_use]
    pub fn heading_vec(self) -> Vec2 {
        Vec2::from_angle(self.theta)
    }

    /// Returns `true` if `x`, `y`, and `theta` are all finite.
    #[inline]
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.theta.is_finite()
    }

    /// Transforms a point expressed in this pose's local frame into the world frame.
    #[inline]
    #[must_use]
    pub fn transform_point(self, local: Vec2) -> Vec2 {
        self.position() + local.rotate(self.theta)
    }

    /// Composes this pose with a `local` pose (e.g., robot world pose + sensor mounting offset).
    #[inline]
    #[must_use]
    pub fn compose(self, local: Pose2D) -> Pose2D {
        let p = self.transform_point(local.position());
        Pose2D::new(p.x, p.y, self.theta + local.theta)
    }
}

/// Axis-aligned 2D bounding box representing planning workspace bounds or box obstacles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bounds2D {
    /// Lower X bound (meters).
    pub min_x: f64,
    /// Lower Y bound (meters).
    pub min_y: f64,
    /// Upper X bound (meters).
    pub max_x: f64,
    /// Upper Y bound (meters).
    pub max_y: f64,
}

impl Bounds2D {
    /// Creates a new axis-aligned bounding box.
    ///
    /// # Panics
    /// Panics if `min_x > max_x` or `min_y > max_y`.
    #[must_use]
    pub fn new(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Self {
        assert!(
            min_x <= max_x && min_y <= max_y,
            "Invalid Bounds2D: min must be <= max"
        );
        Self {
            min_x,
            min_y,
            max_x,
            max_y,
        }
    }

    /// Width along the X axis.
    #[inline]
    #[must_use]
    pub fn width(&self) -> f64 {
        self.max_x - self.min_x
    }

    /// Height along the Y axis.
    #[inline]
    #[must_use]
    pub fn height(&self) -> f64 {
        self.max_y - self.min_y
    }

    /// Returns `true` if `p` lies inside or on the boundary of this box.
    #[inline]
    #[must_use]
    pub fn contains(&self, p: Vec2) -> bool {
        p.x >= self.min_x && p.x <= self.max_x && p.y >= self.min_y && p.y <= self.max_y
    }

    /// Returns a box expanded outward by `margin` on all four sides.
    #[inline]
    #[must_use]
    pub fn expanded(&self, margin: f64) -> Self {
        Self {
            min_x: self.min_x - margin,
            min_y: self.min_y - margin,
            max_x: self.max_x + margin,
            max_y: self.max_y + margin,
        }
    }

    /// Returns a box shrunk inward by `margin` on all four sides, if non-empty.
    #[inline]
    #[must_use]
    pub fn shrunk(&self, margin: f64) -> Option<Self> {
        let min_x = self.min_x + margin;
        let min_y = self.min_y + margin;
        let max_x = self.max_x - margin;
        let max_y = self.max_y - margin;
        if min_x <= max_x && min_y <= max_y {
            Some(Self {
                min_x,
                min_y,
                max_x,
                max_y,
            })
        } else {
            None
        }
    }

    /// Returns the smallest bounding box enclosing both `self` and `other`.
    #[inline]
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        Self {
            min_x: self.min_x.min(other.min_x),
            min_y: self.min_y.min(other.min_y),
            max_x: self.max_x.max(other.max_x),
            max_y: self.max_y.max(other.max_y),
        }
    }

    /// Returns the overlapping region between `self` and `other`, or `None` if disjoint.
    #[inline]
    #[must_use]
    pub fn intersection(self, other: Self) -> Option<Self> {
        let min_x = self.min_x.max(other.min_x);
        let min_y = self.min_y.max(other.min_y);
        let max_x = self.max_x.min(other.max_x);
        let max_y = self.max_y.min(other.max_y);
        if min_x <= max_x && min_y <= max_y {
            Some(Self {
                min_x,
                min_y,
                max_x,
                max_y,
            })
        } else {
            None
        }
    }
}

/// Wraps an angle in radians into `[-pi, pi]`.
#[inline]
#[must_use]
pub fn wrap_angle(mut angle: f64) -> f64 {
    angle = (angle + PI).rem_euclid(2.0 * PI) - PI;
    if angle == -PI {
        PI
    } else {
        angle
    }
}

/// Shortest signed angular difference `a - b` in `[-pi, pi]`.
#[inline]
#[must_use]
pub fn angle_diff(a: f64, b: f64) -> f64 {
    wrap_angle(a - b)
}

/// Interior angle `alpha` in `[0, pi]` between two non-zero vectors `u` and `v`.
///
/// For a turning corner `(prev, curr, next)`, pass `u = prev - curr` and `v = next - curr`:
/// - `alpha = pi` corresponds to going straight ahead (zero curvature).
/// - `alpha = pi / 2` corresponds to a 90-degree turn.
/// - `alpha = 0` corresponds to a hairpin reversal.
#[inline]
#[must_use]
pub fn interior_angle(u: Vec2, v: Vec2) -> f64 {
    let nu = u.norm();
    let nv = v.norm();
    if nu <= 1e-12 || nv <= 1e-12 {
        return PI;
    }
    let cos_a = (u.dot(v) / (nu * nv)).clamp(-1.0, 1.0);
    cos_a.acos()
}

/// Minimum squared distance from point `p` to line segment `a -> b`.
#[inline]
#[must_use]
pub fn point_to_segment_dist_sq(p: Vec2, a: Vec2, b: Vec2) -> f64 {
    let ab = b - a;
    let len_sq = ab.norm_sq();
    if len_sq <= 1e-18 {
        return p.distance_sq(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    let proj = a + ab * t;
    p.distance_sq(proj)
}

/// Returns `true` if closed line segments `a1-a2` and `b1-b2` intersect.
#[must_use]
pub fn segments_intersect(a1: Vec2, a2: Vec2, b1: Vec2, b2: Vec2) -> bool {
    let d1 = (a2 - a1).cross(b1 - a1);
    let d2 = (a2 - a1).cross(b2 - a1);
    let d3 = (b2 - b1).cross(a1 - b1);
    let d4 = (b2 - b1).cross(a2 - b1);

    if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
    {
        return true;
    }

    const EPS: f64 = 1e-12;
    (d1.abs() <= EPS && on_segment(a1, a2, b1))
        || (d2.abs() <= EPS && on_segment(a1, a2, b2))
        || (d3.abs() <= EPS && on_segment(b1, b2, a1))
        || (d4.abs() <= EPS && on_segment(b1, b2, a2))
}

#[inline]
fn on_segment(a: Vec2, b: Vec2, p: Vec2) -> bool {
    p.x >= a.x.min(b.x) - 1e-12
        && p.x <= a.x.max(b.x) + 1e-12
        && p.y >= a.y.min(b.y) - 1e-12
        && p.y <= a.y.max(b.y) + 1e-12
}

/// Minimum squared distance between two line segments `a1-a2` and `b1-b2`.
#[must_use]
pub fn segment_to_segment_dist_sq(a1: Vec2, a2: Vec2, b1: Vec2, b2: Vec2) -> f64 {
    if segments_intersect(a1, a2, b1, b2) {
        return 0.0;
    }
    point_to_segment_dist_sq(a1, b1, b2)
        .min(point_to_segment_dist_sq(a2, b1, b2))
        .min(point_to_segment_dist_sq(b1, a1, a2))
        .min(point_to_segment_dist_sq(b2, a1, a2))
}

#[cfg(test)]
mod tests {
    use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

    use super::*;

    #[test]
    fn vec2_arithmetic_and_methods() {
        let a = Vec2::new(3.0, 4.0);
        let b = Vec2::new(1.0, -2.0);
        assert!((a.norm_sq() - 25.0).abs() < 1e-12);
        assert!((a.norm() - 5.0).abs() < 1e-12);
        assert_eq!(a + b, Vec2::new(4.0, 2.0));
        assert_eq!(a - b, Vec2::new(2.0, 6.0));
        assert_eq!(a * 2.0, Vec2::new(6.0, 8.0));
        assert_eq!(2.0 * a, Vec2::new(6.0, 8.0));
        assert_eq!(a / 2.0, Vec2::new(1.5, 2.0));
        assert_eq!(-a, Vec2::new(-3.0, -4.0));
        assert!((a.dot(b) - (-5.0)).abs() < 1e-12);
        assert!((a.cross(b) - (-10.0)).abs() < 1e-12);
        assert_eq!(a.midpoint(b), Vec2::new(2.0, 1.0));
        assert_eq!(a.lerp(b, 0.0), a);
        assert_eq!(a.lerp(b, 1.0), b);
        assert_eq!(a.lerp(b, 0.5), a.midpoint(b));

        let unit = a.normalized().unwrap();
        assert!((unit.norm() - 1.0).abs() < 1e-12);
        assert!(Vec2::new(0.0, 0.0).normalized().is_none());
        assert!(Vec2::new(1e-15, -1e-15).normalized().is_none());

        let r = Vec2::new(1.0, 0.0).rotate(FRAC_PI_2);
        assert!(r.distance(Vec2::new(0.0, 1.0)) < 1e-12);
        assert!((Vec2::from_angle(FRAC_PI_4).angle() - FRAC_PI_4).abs() < 1e-12);
    }

    #[test]
    fn pose2d_wraps_heading() {
        let p = Pose2D::new(1.0, 2.0, 3.0 * PI);
        assert_eq!(p.position(), Vec2::new(1.0, 2.0));
        assert!((p.theta - PI).abs() < 1e-12);
        assert!(p.heading_vec().distance(Vec2::new(-1.0, 0.0)) < 1e-12);
    }

    #[test]
    fn wrap_angle_boundaries_and_multiples() {
        assert!((wrap_angle(0.0) - 0.0).abs() < 1e-12);
        assert!((wrap_angle(PI) - PI).abs() < 1e-12);
        assert!((wrap_angle(-PI) - PI).abs() < 1e-12);
        assert!((wrap_angle(3.0 * PI) - PI).abs() < 1e-12);
        assert!((wrap_angle(-3.0 * PI) - PI).abs() < 1e-12);
        assert!((wrap_angle(2.0 * PI) - 0.0).abs() < 1e-12);
        assert!((wrap_angle(-2.0 * PI) - 0.0).abs() < 1e-12);
        assert!((wrap_angle(5.0 * PI) - PI).abs() < 1e-12);
        assert!((wrap_angle(-5.0 * PI) - PI).abs() < 1e-12);

        // Just past +/-pi wraps across the branch cut.
        assert!((wrap_angle(PI + 0.1) - (-PI + 0.1)).abs() < 1e-12);
        assert!((wrap_angle(-PI - 0.1) - (PI - 0.1)).abs() < 1e-12);
    }

    #[test]
    fn angle_diff_across_branch_cut() {
        let a = PI - 0.1;
        let b = -PI + 0.1;
        assert!((angle_diff(a, b) - (-0.2)).abs() < 1e-12);
        assert!((angle_diff(b, a) - 0.2).abs() < 1e-12);
        assert!((angle_diff(PI, -PI)).abs() < 1e-12);
        assert!((angle_diff(0.0, PI) - PI).abs() < 1e-12);
        assert!((angle_diff(0.5, 0.5)).abs() < 1e-12);
    }

    #[test]
    fn interior_angle_special_cases() {
        let right = Vec2::new(1.0, 0.0);
        let left = Vec2::new(-1.0, 0.0);
        let up = Vec2::new(0.0, 1.0);

        assert!((interior_angle(left, right) - PI).abs() < 1e-12);
        assert!((interior_angle(right, up) - FRAC_PI_2).abs() < 1e-12);
        assert!(interior_angle(right, right).abs() < 1e-12);
        // Zero-length vector defaults to straight (PI).
        assert!((interior_angle(Vec2::new(0.0, 0.0), right) - PI).abs() < 1e-12);
        assert!((interior_angle(right, Vec2::new(0.0, 0.0)) - PI).abs() < 1e-12);
    }

    #[test]
    fn bounds2d_operations_and_shrunk_none() {
        let b = Bounds2D::new(0.0, 2.0, 10.0, 6.0);
        assert!((b.width() - 10.0).abs() < 1e-12);
        assert!((b.height() - 4.0).abs() < 1e-12);
        assert!(b.contains(Vec2::new(0.0, 2.0)));
        assert!(b.contains(Vec2::new(10.0, 6.0)));
        assert!(!b.contains(Vec2::new(-0.01, 3.0)));

        let exp = b.expanded(1.0);
        assert_eq!(exp, Bounds2D::new(-1.0, 1.0, 11.0, 7.0));

        // Exact collapse along height (4.0 / 2.0 = 2.0) is still valid.
        let collapsed = b.shrunk(2.0).expect("exact collapse should yield Some");
        assert_eq!(collapsed, Bounds2D::new(2.0, 4.0, 8.0, 4.0));

        // Over-shrunk returns None.
        assert!(b.shrunk(2.01).is_none());
        assert!(b.shrunk(10.0).is_none());
    }

    #[test]
    #[should_panic(expected = "Invalid Bounds2D")]
    fn bounds2d_rejects_inverted_extents() {
        let _ = Bounds2D::new(5.0, 0.0, 4.0, 10.0);
    }

    #[test]
    fn segments_intersect_crossing_collinear_and_degenerate() {
        let p = Vec2::new;

        // Proper crossing.
        assert!(segments_intersect(
            p(0.0, 0.0),
            p(2.0, 2.0),
            p(0.0, 2.0),
            p(2.0, 0.0)
        ));

        // Disjoint parallel.
        assert!(!segments_intersect(
            p(0.0, 0.0),
            p(4.0, 0.0),
            p(0.0, 1.0),
            p(4.0, 1.0)
        ));

        // Collinear overlapping (partial and full containment).
        assert!(segments_intersect(
            p(0.0, 0.0),
            p(5.0, 0.0),
            p(3.0, 0.0),
            p(8.0, 0.0)
        ));
        assert!(segments_intersect(
            p(0.0, 0.0),
            p(10.0, 0.0),
            p(2.0, 0.0),
            p(4.0, 0.0)
        ));

        // Collinear touching at a single endpoint.
        assert!(segments_intersect(
            p(0.0, 0.0),
            p(5.0, 0.0),
            p(5.0, 0.0),
            p(9.0, 0.0)
        ));

        // Collinear disjoint.
        assert!(!segments_intersect(
            p(0.0, 0.0),
            p(4.0, 0.0),
            p(5.0, 0.0),
            p(9.0, 0.0)
        ));

        // T-junction.
        assert!(segments_intersect(
            p(0.0, 0.0),
            p(4.0, 0.0),
            p(2.0, 0.0),
            p(2.0, 3.0)
        ));

        // Degenerate zero-length segments.
        assert!(segments_intersect(
            p(2.0, 0.0),
            p(2.0, 0.0),
            p(0.0, 0.0),
            p(4.0, 0.0)
        ));
        assert!(!segments_intersect(
            p(5.0, 0.0),
            p(5.0, 0.0),
            p(0.0, 0.0),
            p(4.0, 0.0)
        ));
        assert!(!segments_intersect(
            p(2.0, 1.0),
            p(2.0, 1.0),
            p(0.0, 0.0),
            p(4.0, 0.0)
        ));
        assert!(segments_intersect(
            p(1.0, 1.0),
            p(1.0, 1.0),
            p(1.0, 1.0),
            p(1.0, 1.0)
        ));
        assert!(!segments_intersect(
            p(1.0, 1.0),
            p(1.0, 1.0),
            p(1.0, 2.0),
            p(1.0, 2.0)
        ));
    }

    #[test]
    fn point_and_segment_distances() {
        let p = Vec2::new;
        // Point projects onto interior, endpoints, and degenerate segment.
        assert!(
            (point_to_segment_dist_sq(p(2.0, 3.0), p(0.0, 0.0), p(4.0, 0.0)) - 9.0).abs() < 1e-12
        );
        assert!(
            (point_to_segment_dist_sq(p(-3.0, 4.0), p(0.0, 0.0), p(4.0, 0.0)) - 25.0).abs() < 1e-12
        );
        assert!(
            (point_to_segment_dist_sq(p(3.0, 4.0), p(0.0, 0.0), p(0.0, 0.0)) - 25.0).abs() < 1e-12
        );

        // Segment-to-segment distance.
        assert_eq!(
            segment_to_segment_dist_sq(p(0.0, 0.0), p(2.0, 2.0), p(0.0, 2.0), p(2.0, 0.0)),
            0.0
        );
        assert!(
            (segment_to_segment_dist_sq(p(0.0, 0.0), p(4.0, 0.0), p(0.0, 2.0), p(4.0, 2.0)) - 4.0)
                .abs()
                < 1e-12
        );
        assert!(
            (segment_to_segment_dist_sq(p(0.0, 0.0), p(0.0, 0.0), p(3.0, 4.0), p(3.0, 4.0)) - 25.0)
                .abs()
                < 1e-12
        );
    }
}
