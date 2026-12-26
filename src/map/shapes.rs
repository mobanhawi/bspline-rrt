//! Geometric obstacle primitives ([`Box2D`], [`Circle2D`], [`Polygon2D`]) and [`ObstacleSet`].

use alloc::vec::Vec;

use crate::geometry::{point_to_segment_dist_sq, segment_to_segment_dist_sq, Bounds2D, Vec2};

use super::CollisionMap;

/// Returns `true` if the axis-aligned bounding box of segment `a -> b` overlaps `bounds`.
#[inline]
fn segment_aabb_overlaps(bounds: Bounds2D, a: Vec2, b: Vec2) -> bool {
    let seg_min_x = a.x.min(b.x);
    let seg_max_x = a.x.max(b.x);
    let seg_min_y = a.y.min(b.y);
    let seg_max_y = a.y.max(b.y);
    seg_max_x >= bounds.min_x
        && seg_min_x <= bounds.max_x
        && seg_max_y >= bounds.min_y
        && seg_min_y <= bounds.max_y
}

/// Axis-aligned rectangular obstacle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Box2D {
    /// Axis-aligned bounding coordinates of the obstacle.
    pub bounds: Bounds2D,
}

impl Box2D {
    /// Creates an axis-aligned box obstacle from `(min_x, min_y)` to `(max_x, max_y)`.
    ///
    /// # Panics
    /// Panics if `min_x > max_x` or `min_y > max_y`.
    #[must_use]
    pub fn new(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Self {
        Self {
            bounds: Bounds2D::new(min_x, min_y, max_x, max_y),
        }
    }

    /// Returns the 4 corners of the box in counter-clockwise order.
    #[must_use]
    pub fn corners(&self) -> [Vec2; 4] {
        [
            Vec2::new(self.bounds.min_x, self.bounds.min_y),
            Vec2::new(self.bounds.max_x, self.bounds.min_y),
            Vec2::new(self.bounds.max_x, self.bounds.max_y),
            Vec2::new(self.bounds.min_x, self.bounds.max_y),
        ]
    }

    /// Squared Euclidean distance from point `p` to this box (`0.0` if inside).
    #[inline]
    #[must_use]
    pub fn distance_sq_to_point(&self, p: Vec2) -> f64 {
        let dx = if p.x < self.bounds.min_x {
            self.bounds.min_x - p.x
        } else if p.x > self.bounds.max_x {
            p.x - self.bounds.max_x
        } else {
            0.0
        };
        let dy = if p.y < self.bounds.min_y {
            self.bounds.min_y - p.y
        } else if p.y > self.bounds.max_y {
            p.y - self.bounds.max_y
        } else {
            0.0
        };
        dx * dx + dy * dy
    }

    /// Returns `true` if a disk of radius `r` at `p` collides with this box.
    #[inline]
    #[must_use]
    pub fn collides_point(&self, p: Vec2, r: f64) -> bool {
        self.distance_sq_to_point(p) <= r * r
    }

    /// Returns `true` if a swept capsule of radius `r` along `a -> b` collides with this box.
    #[must_use]
    pub fn collides_segment(&self, a: Vec2, b: Vec2, r: f64) -> bool {
        // Fast AABB rejection against inflated box.
        if !segment_aabb_overlaps(self.bounds.expanded(r), a, b) {
            return false;
        }
        // Check endpoints inside box or within radius.
        if self.collides_point(a, r) || self.collides_point(b, r) {
            return true;
        }
        // Exact segment-to-box-boundary distance check.
        let c = self.corners();
        let r_sq = r * r;
        for i in 0..4 {
            let e0 = c[i];
            let e1 = c[(i + 1) % 4];
            if segment_to_segment_dist_sq(a, b, e0, e1) <= r_sq {
                return true;
            }
        }
        false
    }
}

/// Circular obstacle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Circle2D {
    /// Center position of the circle (meters).
    pub center: Vec2,
    /// Circle radius (meters, non-negative).
    pub radius: f64,
}

impl Circle2D {
    /// Creates a new circular obstacle.
    ///
    /// # Panics
    /// Panics if `radius < 0.0` or `radius` is not finite.
    #[must_use]
    pub fn new(center: Vec2, radius: f64) -> Self {
        assert!(
            radius.is_finite() && radius >= 0.0,
            "circle radius must be finite and non-negative"
        );
        Self { center, radius }
    }

    /// Returns `true` if disk `(p, r)` collides with this circle.
    #[inline]
    #[must_use]
    pub fn collides_point(&self, p: Vec2, r: f64) -> bool {
        let sum = self.radius + r;
        self.center.distance_sq(p) <= sum * sum
    }

    /// Returns `true` if capsule `(a -> b, r)` collides with this circle.
    #[inline]
    #[must_use]
    pub fn collides_segment(&self, a: Vec2, b: Vec2, r: f64) -> bool {
        let sum = self.radius + r;
        point_to_segment_dist_sq(self.center, a, b) <= sum * sum
    }
}

/// Arbitrary simple (convex or non-convex) 2D polygon obstacle.
#[derive(Debug, Clone, PartialEq)]
pub struct Polygon2D {
    vertices: Vec<Vec2>,
    aabb: Bounds2D,
}

impl Polygon2D {
    /// Creates a polygon from at least 3 vertices (ordered clockwise or counter-clockwise).
    ///
    /// # Panics
    /// Panics if `vertices.len() < 3`.
    #[must_use]
    pub fn new(vertices: Vec<Vec2>) -> Self {
        assert!(
            vertices.len() >= 3,
            "Polygon2D requires at least 3 vertices"
        );
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for v in &vertices {
            min_x = min_x.min(v.x);
            min_y = min_y.min(v.y);
            max_x = max_x.max(v.x);
            max_y = max_y.max(v.y);
        }
        Self {
            vertices,
            aabb: Bounds2D::new(min_x, min_y, max_x, max_y),
        }
    }

    /// Returns the polygon's vertices.
    #[inline]
    #[must_use]
    pub fn vertices(&self) -> &[Vec2] {
        &self.vertices
    }

    /// Returns the polygon's axis-aligned bounding box.
    #[inline]
    #[must_use]
    pub fn aabb(&self) -> Bounds2D {
        self.aabb
    }

    /// Standard even-odd ray-casting point-in-polygon test.
    #[must_use]
    pub fn contains_point(&self, p: Vec2) -> bool {
        if !self.aabb.contains(p) {
            return false;
        }
        let n = self.vertices.len();
        let mut inside = false;
        let mut j = n - 1;
        for i in 0..n {
            let vi = self.vertices[i];
            let vj = self.vertices[j];
            let intersects = ((vi.y > p.y) != (vj.y > p.y))
                && (p.x < (vj.x - vi.x) * (p.y - vi.y) / (vj.y - vi.y) + vi.x);
            if intersects {
                inside = !inside;
            }
            j = i;
        }
        inside
    }

    /// Returns `true` if a disk `(p, r)` collides with this polygon.
    #[must_use]
    pub fn collides_point(&self, p: Vec2, r: f64) -> bool {
        if !self.aabb.expanded(r).contains(p) {
            return false;
        }
        if self.contains_point(p) {
            return true;
        }
        let r_sq = r * r;
        let n = self.vertices.len();
        for i in 0..n {
            let e0 = self.vertices[i];
            let e1 = self.vertices[(i + 1) % n];
            if point_to_segment_dist_sq(p, e0, e1) <= r_sq {
                return true;
            }
        }
        false
    }

    /// Returns `true` if a swept capsule `(a -> b, r)` collides with this polygon.
    #[must_use]
    pub fn collides_segment(&self, a: Vec2, b: Vec2, r: f64) -> bool {
        if !segment_aabb_overlaps(self.aabb.expanded(r), a, b) {
            return false;
        }
        if self.contains_point(a) || self.contains_point(b) {
            return true;
        }
        let r_sq = r * r;
        let n = self.vertices.len();
        for i in 0..n {
            let e0 = self.vertices[i];
            let e1 = self.vertices[(i + 1) % n];
            if segment_to_segment_dist_sq(a, b, e0, e1) <= r_sq {
                return true;
            }
        }
        false
    }
}

/// Geometric obstacle union supporting boxes, circles, polygons, and optional workspace bounds.
#[derive(Debug, Clone, Default)]
pub struct ObstacleSet {
    /// Optional outer workspace bounds; the vehicle disk must remain strictly inside.
    pub workspace_bounds: Option<Bounds2D>,
    /// Axis-aligned rectangular obstacles.
    pub boxes: Vec<Box2D>,
    /// Circular obstacles.
    pub circles: Vec<Circle2D>,
    /// Simple polygonal obstacles.
    pub polygons: Vec<Polygon2D>,
}

impl ObstacleSet {
    /// Creates an empty obstacle set with no outer boundary restriction.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets outer workspace bounds; the vehicle disk must remain strictly inside these bounds.
    #[must_use]
    pub fn with_bounds(mut self, bounds: Bounds2D) -> Self {
        self.workspace_bounds = Some(bounds);
        self
    }

    /// Adds a rectangular box obstacle.
    pub fn add_box(&mut self, obstacle: Box2D) -> &mut Self {
        self.boxes.push(obstacle);
        self
    }

    /// Adds a circular obstacle.
    pub fn add_circle(&mut self, obstacle: Circle2D) -> &mut Self {
        self.circles.push(obstacle);
        self
    }

    /// Adds a polygon obstacle.
    pub fn add_polygon(&mut self, obstacle: Polygon2D) -> &mut Self {
        self.polygons.push(obstacle);
        self
    }

    #[inline]
    fn inside_workspace(&self, p: Vec2, radius: f64) -> bool {
        match self.workspace_bounds {
            Some(b) => b.shrunk(radius).is_some_and(|inner| inner.contains(p)),
            None => true,
        }
    }
}

impl CollisionMap for ObstacleSet {
    fn is_point_free(&self, p: Vec2, radius: f64) -> bool {
        if !p.is_finite() || !radius.is_finite() || radius < 0.0 {
            return false;
        }
        self.inside_workspace(p, radius)
            && !self.boxes.iter().any(|b| b.collides_point(p, radius))
            && !self.circles.iter().any(|c| c.collides_point(p, radius))
            && !self
                .polygons
                .iter()
                .any(|poly| poly.collides_point(p, radius))
    }

    fn is_segment_free(&self, a: Vec2, b: Vec2, radius: f64) -> bool {
        if !a.is_finite() || !b.is_finite() || !radius.is_finite() || radius < 0.0 {
            return false;
        }
        self.inside_workspace(a, radius)
            && self.inside_workspace(b, radius)
            && !self
                .boxes
                .iter()
                .any(|bx| bx.collides_segment(a, b, radius))
            && !self
                .circles
                .iter()
                .any(|c| c.collides_segment(a, b, radius))
            && !self
                .polygons
                .iter()
                .any(|poly| poly.collides_segment(a, b, radius))
    }

    fn bounds(&self) -> Option<Bounds2D> {
        self.workspace_bounds
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    #[test]
    fn box2d_grazing_and_boundary_cases() {
        let bx = Box2D::new(10.0, 10.0, 20.0, 20.0);

        // Exact boundary grazing (r = 0 and r > 0) counts as colliding.
        assert!(bx.collides_point(Vec2::new(10.0, 15.0), 0.0));
        assert!(bx.collides_point(Vec2::new(20.0, 20.0), 0.0));
        assert!(bx.collides_point(Vec2::new(9.0, 15.0), 1.0));
        assert!(!bx.collides_point(Vec2::new(9.0 - 1e-6, 15.0), 1.0));

        // Corner grazing at exact distance r = 1.0 along 45-deg diagonal.
        let diag = core::f64::consts::FRAC_1_SQRT_2;
        assert!(bx.collides_point(Vec2::new(10.0 - diag + 1e-12, 10.0 - diag + 1e-12), 1.0));
        assert!(!bx.collides_point(Vec2::new(10.0 - diag - 1e-5, 10.0 - diag - 1e-5), 1.0));

        // Segment grazing an edge at distance r = 1.0 vs just outside.
        assert!(bx.collides_segment(Vec2::new(5.0, 9.0), Vec2::new(25.0, 9.0), 1.0));
        assert!(!bx.collides_segment(Vec2::new(5.0, 9.0 - 1e-5), Vec2::new(25.0, 9.0 - 1e-5), 1.0));

        // Segment strictly inside box.
        assert!(bx.collides_segment(Vec2::new(12.0, 12.0), Vec2::new(18.0, 18.0), 0.0));
    }

    #[test]
    fn circle2d_grazing_and_boundary_cases() {
        let c = Circle2D::new(Vec2::new(10.0, 10.0), 3.0);

        // Exact tangency at distance r_obs + r_veh = 4.0.
        assert!(c.collides_point(Vec2::new(14.0, 10.0), 1.0));
        assert!(!c.collides_point(Vec2::new(14.0 + 1e-6, 10.0), 1.0));
        assert!(c.collides_point(Vec2::new(13.0, 10.0), 0.0));
        assert!(!c.collides_point(Vec2::new(13.0 + 1e-6, 10.0), 0.0));

        // Tangent segment at y = 14.0 with r = 1.0 vs slightly higher.
        assert!(c.collides_segment(Vec2::new(0.0, 14.0), Vec2::new(20.0, 14.0), 1.0));
        assert!(!c.collides_segment(
            Vec2::new(0.0, 14.0 + 1e-6),
            Vec2::new(20.0, 14.0 + 1e-6),
            1.0
        ));
    }

    #[test]
    fn polygon2d_grazing_vertices_edges_and_concave_notch() {
        let poly = Polygon2D::new(vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(10.0, 0.0),
            Vec2::new(10.0, 4.0),
            Vec2::new(4.0, 4.0),
            Vec2::new(4.0, 10.0),
            Vec2::new(0.0, 10.0),
        ]);
        assert_eq!(poly.vertices().len(), 6);
        assert_eq!(poly.aabb(), Bounds2D::new(0.0, 0.0, 10.0, 10.0));

        // On vertex and on edge with r = 0.0 -> colliding.
        assert!(poly.collides_point(Vec2::new(0.0, 0.0), 0.0));
        assert!(poly.collides_point(Vec2::new(5.0, 0.0), 0.0));
        assert!(poly.collides_point(Vec2::new(4.0, 4.0), 0.0));

        // Grazing inside the concave notch at exact clearance 1.0 from both inner edges.
        assert!(poly.collides_point(Vec2::new(5.0, 5.0), 1.0));
        assert!(!poly.collides_point(Vec2::new(5.0 + 1e-5, 5.0 + 1e-5), 1.0));

        // Segment strictly inside polygon.
        assert!(poly.collides_segment(Vec2::new(1.0, 1.0), Vec2::new(2.0, 8.0), 0.0));
        // Segment grazing outer edge at distance 1.0 vs slightly outside.
        assert!(poly.collides_segment(Vec2::new(-2.0, -1.0), Vec2::new(12.0, -1.0), 1.0));
        assert!(!poly.collides_segment(
            Vec2::new(-2.0, -1.0 - 1e-5),
            Vec2::new(12.0, -1.0 - 1e-5),
            1.0
        ));
    }

    #[test]
    fn obstacle_set_workspace_bounds_polyline_and_nan_safety() {
        let bounds = Bounds2D::new(0.0, 0.0, 10.0, 10.0);
        let mut obs = ObstacleSet::new().with_bounds(bounds);
        obs.add_circle(Circle2D::new(Vec2::new(5.0, 5.0), 1.0));
        assert_eq!(obs.bounds(), Some(bounds));

        // Shrunk bounds keep disk inside [1, 9] x [1, 9] for r = 1.0.
        assert!(obs.is_point_free(Vec2::new(1.0, 1.0), 1.0));
        assert!(!obs.is_point_free(Vec2::new(0.99, 1.0), 1.0));
        // Radius larger than half-width makes workspace empty.
        assert!(!obs.is_point_free(Vec2::new(5.0, 5.0), 6.0));
        // Non-finite inputs fail safely as colliding.
        assert!(!obs.is_point_free(Vec2::new(f64::NAN, 1.0), 1.0));
        assert!(!obs.is_segment_free(Vec2::new(1.0, 1.0), Vec2::new(f64::INFINITY, 1.0), 1.0));

        // Polyline helper cases.
        assert!(obs.is_polyline_free(&[], 1.0));
        assert!(obs.is_polyline_free(&[Vec2::new(1.5, 1.5)], 1.0));
        assert!(!obs.is_polyline_free(&[Vec2::new(5.0, 5.0)], 1.0));
        assert!(obs.is_polyline_free(
            &[
                Vec2::new(1.5, 1.5),
                Vec2::new(8.5, 1.5),
                Vec2::new(8.5, 8.5)
            ],
            1.0
        ));
        assert!(!obs.is_polyline_free(&[Vec2::new(1.5, 5.0), Vec2::new(8.5, 5.0)], 1.0));
    }

    #[test]
    #[should_panic(expected = "at least 3 vertices")]
    fn polygon2d_rejects_fewer_than_three_vertices() {
        let _ = Polygon2D::new(vec![Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0)]);
    }

    #[test]
    #[should_panic(expected = "circle radius")]
    fn circle2d_rejects_negative_radius() {
        let _ = Circle2D::new(Vec2::new(0.0, 0.0), -0.5);
    }
}
