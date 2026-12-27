//! Sensor-agnostic map ingestion pipelines:
//! - [`MapInput`]: Uniform trait for feeding any perception source (2D LIDAR, radar, depth
//!   cameras, ultrasonic rings, V2X obstacle feeds) into map backends.
//! - [`LidarScan2DRef`] & [`LidarScan2D`]: Borrowed (zero-copy DMA/ring-buffer friendly) and
//!   owned 2D polar laser scans with ray-traced free-space clearing and NaN/Inf hardening.
//! - [`PointCloud2D`]: Sensor-agnostic 2D obstacle point cloud.
//! - [`PointObstacleMap`]: Grid-free [`CollisionMap`] backed directly by a balanced [`KdTree2D`].

use alloc::vec::Vec;

use crate::geometry::{Bounds2D, Pose2D, Vec2};
use crate::kdtree::KdTree2D;

use super::grid::OccupancyGrid2D;
use super::CollisionMap;

/// Generic sensor observation abstraction for feeding obstacle data into map backends.
///
/// Implement this trait for any perception sensor or external obstacle stream (LIDAR, radar,
/// stereo/RGB-D depth slice, ultrasonic array, V2X object detections) so it can uniformly
/// populate an [`OccupancyGrid2D`], [`PointCloud2D`], or [`PointObstacleMap`].
pub trait MapInput {
    /// Invokes `f` for every valid world-space obstacle hit point in this observation.
    ///
    /// Implementations must ignore malformed/non-finite readings and never panic on untrusted
    /// sensor data.
    fn for_each_obstacle_point(&self, f: &mut dyn FnMut(Vec2));

    /// Applies this observation to an [`OccupancyGrid2D`].
    ///
    /// The default implementation marks each obstacle point from
    /// [`Self::for_each_obstacle_point`] as occupied. Range sensors that also observe free space
    /// along rays (such as [`LidarScan2D`] and [`LidarScan2DRef`]) override this method to perform
    /// free-space ray clearing in addition to hit marking.
    fn apply_to_grid(&self, grid: &mut OccupancyGrid2D) {
        self.for_each_obstacle_point(&mut |pt| {
            let _ = grid.set_world_point(pt, true);
        });
    }
}

/// Zero-copy borrowed 2D polar LIDAR scan suitable for embedded DMA or ring-buffer slices.
///
/// Beam `i` has sensor-frame angle `angle_min + i * angle_increment` and world-frame angle
/// `sensor_pose.theta + angle_min + i * angle_increment`.
///
/// # Untrusted Sensor Input Handling
/// - Non-finite pose/config parameters or empty `ranges` slices are ignored safely without panic.
/// - `NaN`, negative, or `< range_min` ranges are treated as invalid dropouts and skipped.
/// - Finite ranges in `[range_min, range_max]` are valid obstacle hits (and clear free space
///   along the ray when `clear_free_rays` is `true`).
/// - Ranges `> range_max` (including `+inf`, the standard ROS `LaserScan` no-return sentinel)
///   do not emit obstacle hits, and when `clear_free_rays` is `true` clear free space along the
///   beam up to `range_max`.
#[derive(Debug, Clone, Copy)]
pub struct LidarScan2DRef<'a> {
    /// Sensor mounting pose in the world frame `(x, y, theta)`.
    pub sensor_pose: Pose2D,
    /// Angle of the first beam (`ranges[0]`) in the sensor frame (radians).
    pub angle_min: f64,
    /// Angular increment between consecutive beams (radians).
    pub angle_increment: f64,
    /// Minimum valid measurement range (meters, `>= 0`).
    pub range_min: f64,
    /// Maximum valid measurement range (meters, `>= range_min`).
    pub range_max: f64,
    /// Borrowed slice of polar range measurements (meters).
    pub ranges: &'a [f64],
    /// If `true`, [`MapInput::apply_to_grid`] clears free-space cells along each valid ray.
    pub clear_free_rays: bool,
}

impl<'a> LidarScan2DRef<'a> {
    /// Creates a borrowed 2D LIDAR scan view with `clear_free_rays` enabled by default.
    #[must_use]
    pub const fn new(
        sensor_pose: Pose2D,
        angle_min: f64,
        angle_increment: f64,
        range_min: f64,
        range_max: f64,
        ranges: &'a [f64],
    ) -> Self {
        Self {
            sensor_pose,
            angle_min,
            angle_increment,
            range_min,
            range_max,
            ranges,
            clear_free_rays: true,
        }
    }

    /// Configures whether [`MapInput::apply_to_grid`] clears free-space cells along each ray.
    #[must_use]
    pub const fn with_clear_free_rays(mut self, clear: bool) -> Self {
        self.clear_free_rays = clear;
        self
    }

    /// Returns `true` if scan metadata is finite and ranges bounds are well-formed.
    #[inline]
    fn metadata_valid(&self) -> bool {
        self.sensor_pose.is_finite()
            && self.angle_min.is_finite()
            && self.angle_increment.is_finite()
            && self.range_min.is_finite()
            && self.range_max.is_finite()
            && self.range_min >= 0.0
            && self.range_max >= self.range_min
    }

    /// Projects all valid obstacle hit points into a [`PointCloud2D`] in the world frame.
    #[must_use]
    pub fn to_point_cloud(&self) -> PointCloud2D {
        PointCloud2D::from_input(self)
    }
}

impl MapInput for LidarScan2DRef<'_> {
    fn for_each_obstacle_point(&self, f: &mut dyn FnMut(Vec2)) {
        if !self.metadata_valid() || self.ranges.is_empty() {
            return;
        }
        let origin = self.sensor_pose.position();
        let base_angle = self.sensor_pose.theta + self.angle_min;

        for (i, &r) in self.ranges.iter().enumerate() {
            if r.is_finite() && r >= self.range_min && r <= self.range_max {
                let angle = base_angle + (i as f64) * self.angle_increment;
                let pt = origin + Vec2::from_angle(angle) * r;
                if pt.is_finite() {
                    f(pt);
                }
            }
        }
    }

    fn apply_to_grid(&self, grid: &mut OccupancyGrid2D) {
        if !self.metadata_valid() || self.ranges.is_empty() {
            return;
        }
        let origin = self.sensor_pose.position();
        let base_angle = self.sensor_pose.theta + self.angle_min;

        for (i, &r) in self.ranges.iter().enumerate() {
            if r.is_nan() || r < 0.0 || r < self.range_min {
                continue;
            }
            let angle = base_angle + (i as f64) * self.angle_increment;
            if r.is_finite() && r <= self.range_max {
                let hit = origin + Vec2::from_angle(angle) * r;
                grid.raytrace_ray(origin, hit, true, self.clear_free_rays);
            } else if self.clear_free_rays {
                // Range > range_max (including +inf): clear free space along ray up to range_max.
                let end = origin + Vec2::from_angle(angle) * self.range_max;
                grid.raytrace_ray(origin, end, false, true);
            }
        }
    }
}

/// Owned 2D polar LIDAR scan.
///
/// Wraps owned range storage and delegates all projection and ray-tracing logic to
/// [`LidarScan2DRef`] via [`Self::as_ref`].
#[derive(Debug, Clone)]
pub struct LidarScan2D {
    /// Sensor mounting pose in the world frame `(x, y, theta)`.
    pub sensor_pose: Pose2D,
    /// Angle of the first beam (`ranges[0]`) in the sensor frame (radians).
    pub angle_min: f64,
    /// Angular increment between consecutive beams (radians).
    pub angle_increment: f64,
    /// Minimum valid measurement range (meters, `>= 0`).
    pub range_min: f64,
    /// Maximum valid measurement range (meters, `>= range_min`).
    pub range_max: f64,
    /// Owned polar range measurements (meters).
    pub ranges: Vec<f64>,
    /// If `true`, [`MapInput::apply_to_grid`] clears free-space cells along each valid ray.
    pub clear_free_rays: bool,
}

impl LidarScan2D {
    /// Creates an owned 2D LIDAR scan with `clear_free_rays` enabled by default.
    #[must_use]
    pub fn new(
        sensor_pose: Pose2D,
        angle_min: f64,
        angle_increment: f64,
        range_min: f64,
        range_max: f64,
        ranges: Vec<f64>,
    ) -> Self {
        Self {
            sensor_pose,
            angle_min,
            angle_increment,
            range_min,
            range_max,
            ranges,
            clear_free_rays: true,
        }
    }

    /// Creates an owned 2D LIDAR scan from single-precision `f32` hardware/ROS range readings.
    #[must_use]
    pub fn from_f32_ranges(
        sensor_pose: Pose2D,
        angle_min: f64,
        angle_increment: f64,
        range_min: f64,
        range_max: f64,
        ranges: &[f32],
    ) -> Self {
        Self::new(
            sensor_pose,
            angle_min,
            angle_increment,
            range_min,
            range_max,
            ranges.iter().map(|&r| f64::from(r)).collect(),
        )
    }

    /// Configures whether [`MapInput::apply_to_grid`] clears free-space cells along each ray.
    #[must_use]
    pub fn with_clear_free_rays(mut self, clear: bool) -> Self {
        self.clear_free_rays = clear;
        self
    }

    /// Returns a zero-copy [`LidarScan2DRef`] view of this scan.
    #[inline]
    #[must_use]
    pub fn as_ref(&self) -> LidarScan2DRef<'_> {
        LidarScan2DRef {
            sensor_pose: self.sensor_pose,
            angle_min: self.angle_min,
            angle_increment: self.angle_increment,
            range_min: self.range_min,
            range_max: self.range_max,
            ranges: &self.ranges,
            clear_free_rays: self.clear_free_rays,
        }
    }

    /// Projects all valid obstacle hit points into a [`PointCloud2D`] in the world frame.
    #[must_use]
    pub fn to_point_cloud(&self) -> PointCloud2D {
        self.as_ref().to_point_cloud()
    }
}

impl MapInput for LidarScan2D {
    fn for_each_obstacle_point(&self, f: &mut dyn FnMut(Vec2)) {
        self.as_ref().for_each_obstacle_point(f);
    }

    fn apply_to_grid(&self, grid: &mut OccupancyGrid2D) {
        self.as_ref().apply_to_grid(grid);
    }
}

/// Sensor-agnostic 2D obstacle point cloud (from LIDAR, radar, depth cameras, or custom perception).
///
/// Automatically filters out non-finite coordinates so downstream maps never see `NaN`/`Inf`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PointCloud2D {
    points: Vec<Vec2>,
}

impl PointCloud2D {
    /// Creates an empty point cloud.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty point cloud with pre-allocated capacity.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            points: Vec::with_capacity(capacity),
        }
    }

    /// Creates a point cloud from a vector of points, discarding any non-finite coordinates.
    #[must_use]
    pub fn from_points(mut points: Vec<Vec2>) -> Self {
        points.retain(|p| p.is_finite());
        Self { points }
    }

    /// Collects all valid world-space obstacle points from any [`MapInput`].
    #[must_use]
    pub fn from_input<I: MapInput + ?Sized>(input: &I) -> Self {
        let mut cloud = Self::new();
        cloud.extend_from_input(input);
        cloud
    }

    /// Appends all valid obstacle points from `input` into this cloud.
    pub fn extend_from_input<I: MapInput + ?Sized>(&mut self, input: &I) {
        input.for_each_obstacle_point(&mut |pt| self.push(pt));
    }

    /// Appends a single point if both coordinates are finite.
    #[inline]
    pub fn push(&mut self, p: Vec2) {
        if p.is_finite() {
            self.points.push(p);
        }
    }

    /// Removes all points while retaining allocated capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.points.clear();
    }

    /// Returns the finite 2D points stored in this cloud.
    #[inline]
    #[must_use]
    pub fn points(&self) -> &[Vec2] {
        &self.points
    }

    /// Number of points in the cloud.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Returns `true` if the cloud contains no points.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Axis-aligned bounding box enclosing all points, or `None` if empty.
    #[must_use]
    pub fn bounds(&self) -> Option<Bounds2D> {
        let first = *self.points.first()?;
        let mut min_x = first.x;
        let mut min_y = first.y;
        let mut max_x = first.x;
        let mut max_y = first.y;
        for &p in &self.points[1..] {
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        }
        Some(Bounds2D::new(min_x, min_y, max_x, max_y))
    }

    /// Transforms all points from `pose`'s local sensor frame into the world frame.
    ///
    /// Returns an empty cloud if `pose` is not finite.
    #[must_use]
    pub fn transform(&self, pose: Pose2D) -> Self {
        if !pose.is_finite() {
            return Self::new();
        }
        let mut out = Vec::with_capacity(self.points.len());
        for &p in &self.points {
            let world = pose.transform_point(p);
            if world.is_finite() {
                out.push(world);
            }
        }
        Self { points: out }
    }
}

impl MapInput for PointCloud2D {
    fn for_each_obstacle_point(&self, f: &mut dyn FnMut(Vec2)) {
        for &p in &self.points {
            if p.is_finite() {
                f(p);
            }
        }
    }
}

/// Grid-free [`CollisionMap`] backed directly by a balanced 2D [`KdTree2D`].
///
/// Each indexed obstacle point represents a circular obstacle of radius `point_radius`.
/// Collision queries (`is_point_free` and `is_segment_free`) execute in `O(log N)` average time
/// with **zero heap allocations**, enabling direct planning on raw LIDAR, radar, or depth-camera
/// point clouds without rasterizing an occupancy grid.
#[derive(Debug, Clone)]
pub struct PointObstacleMap {
    tree: KdTree2D,
    point_radius: f64,
    workspace_bounds: Option<Bounds2D>,
}

impl PointObstacleMap {
    /// Builds a balanced [`PointObstacleMap`] from raw 2D obstacle points.
    ///
    /// Non-finite points are discarded safely.
    ///
    /// # Panics
    /// Panics if `point_radius < 0.0` or `!point_radius.is_finite()`.
    #[must_use]
    pub fn from_points(points: &[Vec2], point_radius: f64) -> Self {
        assert!(
            point_radius.is_finite() && point_radius >= 0.0,
            "point_radius must be finite and non-negative"
        );
        Self {
            tree: KdTree2D::from_points(points),
            point_radius,
            workspace_bounds: None,
        }
    }

    /// Builds a [`PointObstacleMap`] from a [`PointCloud2D`].
    ///
    /// # Panics
    /// Panics if `point_radius < 0.0` or `!point_radius.is_finite()`.
    #[must_use]
    pub fn from_point_cloud(cloud: &PointCloud2D, point_radius: f64) -> Self {
        Self::from_points(cloud.points(), point_radius)
    }

    /// Builds a [`PointObstacleMap`] directly from any [`MapInput`] sensor observation.
    ///
    /// # Panics
    /// Panics if `point_radius < 0.0` or `!point_radius.is_finite()`.
    #[must_use]
    pub fn from_input<I: MapInput + ?Sized>(input: &I, point_radius: f64) -> Self {
        let cloud = PointCloud2D::from_input(input);
        Self::from_point_cloud(&cloud, point_radius)
    }

    /// Sets outer workspace bounds; the vehicle disk must remain strictly inside these bounds.
    #[must_use]
    pub fn with_bounds(mut self, bounds: Bounds2D) -> Self {
        self.workspace_bounds = Some(bounds);
        self
    }

    /// Number of indexed obstacle points.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.tree.len()
    }

    /// Returns `true` if no obstacle points are indexed.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tree.is_empty()
    }

    /// Inflation radius assigned to each obstacle point (meters).
    #[inline]
    #[must_use]
    pub fn point_radius(&self) -> f64 {
        self.point_radius
    }

    #[inline]
    fn inside_workspace(&self, p: Vec2, radius: f64) -> bool {
        match self.workspace_bounds {
            Some(b) => b.shrunk(radius).is_some_and(|inner| inner.contains(p)),
            None => true,
        }
    }
}

impl CollisionMap for PointObstacleMap {
    fn is_point_free(&self, p: Vec2, radius: f64) -> bool {
        if !p.is_finite() || !radius.is_finite() || radius < 0.0 {
            return false;
        }
        self.inside_workspace(p, radius)
            && !self.tree.any_within_radius(p, self.point_radius + radius)
    }

    fn is_segment_free(&self, a: Vec2, b: Vec2, radius: f64) -> bool {
        if !a.is_finite() || !b.is_finite() || !radius.is_finite() || radius < 0.0 {
            return false;
        }
        self.inside_workspace(a, radius)
            && self.inside_workspace(b, radius)
            && !self
                .tree
                .any_within_segment(a, b, self.point_radius + radius)
    }

    fn bounds(&self) -> Option<Bounds2D> {
        self.workspace_bounds
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use core::f64::consts::FRAC_PI_2;

    use super::*;

    #[test]
    fn lidar_scan_projection_with_sensor_pose_and_f32_conversion() {
        // Sensor at (10, 5) facing +Y (theta = pi/2).
        // Beam 0 at angle_min = -pi/2 -> world angle 0 (+X), range 4.0 -> (14, 5).
        // Beam 1 at angle 0 -> world angle pi/2 (+Y), range 3.0 -> (10, 8).
        let pose = Pose2D::new(10.0, 5.0, FRAC_PI_2);
        let scan =
            LidarScan2D::from_f32_ranges(pose, -FRAC_PI_2, FRAC_PI_2, 0.2, 20.0, &[4.0, 3.0]);
        let cloud = scan.to_point_cloud();
        assert_eq!(cloud.len(), 2);
        assert!(cloud.points()[0].distance(Vec2::new(14.0, 5.0)) < 1e-6);
        assert!(cloud.points()[1].distance(Vec2::new(10.0, 8.0)) < 1e-6);
    }

    #[test]
    fn lidar_scan_ref_handles_untrusted_nan_inf_negative_and_empty_inputs_safely() {
        let mut grid = OccupancyGrid2D::new_empty(Vec2::new(0.0, 0.0), 1.0, 20, 20);

        // Empty slice.
        let empty = LidarScan2DRef::new(Pose2D::new(10.0, 10.0, 0.0), 0.0, 0.1, 0.5, 10.0, &[]);
        grid.apply_input(&empty);
        assert!(empty.to_point_cloud().is_empty());

        // Malformed metadata (NaN pose, inverted min/max).
        let bad_pose = LidarScan2DRef::new(
            Pose2D::new(f64::NAN, 10.0, 0.0),
            0.0,
            0.1,
            0.5,
            10.0,
            &[3.0],
        );
        grid.apply_input(&bad_pose);
        assert!(bad_pose.to_point_cloud().is_empty());

        let inverted_range =
            LidarScan2DRef::new(Pose2D::new(10.0, 10.0, 0.0), 0.0, 0.1, 10.0, 2.0, &[5.0]);
        grid.apply_input(&inverted_range);
        assert!(inverted_range.to_point_cloud().is_empty());

        // Mixed untrusted readings: NaN, -inf, negative, below range_min, valid hit, +inf, > range_max.
        let ranges = [
            f64::NAN,
            f64::NEG_INFINITY,
            -2.0,
            0.1, // < range_min (0.5)
            5.0, // valid hit at angle = 4 * 0.25 = 1.0 rad
            f64::INFINITY,
            50.0, // > range_max (10.0)
        ];
        let scan = LidarScan2DRef::new(Pose2D::new(10.0, 10.0, 0.0), 0.0, 0.25, 0.5, 10.0, &ranges);
        let cloud = scan.to_point_cloud();
        assert_eq!(cloud.len(), 1);
        let expected = Vec2::new(10.0, 10.0) + Vec2::from_angle(1.0) * 5.0;
        assert!(cloud.points()[0].distance(expected) < 1e-12);

        grid.apply_input(&scan);
        let (hc, hr) = grid.world_to_cell(expected).unwrap();
        assert!(grid.is_cell_occupied(hc, hr));
    }

    #[test]
    fn lidar_ray_clearing_updates_dynamic_obstacles_in_occupancy_grid() {
        let mut grid = OccupancyGrid2D::new_empty(Vec2::new(0.0, 0.0), 1.0, 20, 10);
        let pose = Pose2D::new(1.5, 5.5, 0.0);

        // Frame 1: obstacle detected at range 6.0 -> cell (7, 5).
        let frame1 = LidarScan2DRef::new(pose, 0.0, 0.1, 0.5, 15.0, &[6.0]);
        grid.apply_input(&frame1);
        assert!(grid.is_cell_occupied(7, 5));

        // Frame 2: obstacle moved farther away to range 12.0 -> cell (7, 5) cleared, (13, 5) marked.
        let frame2 = LidarScan2DRef::new(pose, 0.0, 0.1, 0.5, 15.0, &[12.0]);
        grid.apply_input(&frame2);
        assert!(!grid.is_cell_occupied(7, 5));
        assert!(grid.is_cell_occupied(13, 5));

        // Frame 3: obstacle vanished (+inf return) -> clears up to range_max (15 m -> col 16).
        let frame3 = LidarScan2DRef::new(pose, 0.0, 0.1, 0.5, 15.0, &[f64::INFINITY]);
        grid.apply_input(&frame3);
        assert!(!grid.is_cell_occupied(13, 5));

        // Hit-only mode (`clear_free_rays = false`) preserves prior cells along ray.
        let hit_near =
            LidarScan2D::new(pose, 0.0, 0.1, 0.5, 15.0, vec![6.0]).with_clear_free_rays(false);
        let hit_far =
            LidarScan2D::new(pose, 0.0, 0.1, 0.5, 15.0, vec![12.0]).with_clear_free_rays(false);
        grid.apply_input(&hit_near);
        grid.apply_input(&hit_far);
        assert!(grid.is_cell_occupied(7, 5));
        assert!(grid.is_cell_occupied(13, 5));
    }

    #[test]
    fn point_cloud_and_point_obstacle_map_collision_queries() {
        let mut cloud = PointCloud2D::with_capacity(4);
        cloud.push(Vec2::new(10.0, 10.0));
        cloud.push(Vec2::new(20.0, 10.0));
        cloud.push(Vec2::new(f64::NAN, 0.0)); // ignored
        assert_eq!(cloud.len(), 2);
        assert_eq!(cloud.bounds(), Some(Bounds2D::new(10.0, 10.0, 20.0, 10.0)));

        // Local-to-world transform.
        let transformed = cloud.transform(Pose2D::new(5.0, 0.0, 0.0));
        assert_eq!(transformed.points()[0], Vec2::new(15.0, 10.0));

        // Grid-free PointObstacleMap with point_radius = 0.5 and workspace bounds.
        let bounds = Bounds2D::new(0.0, 0.0, 30.0, 20.0);
        let map = PointObstacleMap::from_point_cloud(&cloud, 0.5).with_bounds(bounds);
        assert_eq!(map.len(), 2);
        assert!(!map.is_empty());
        assert!((map.point_radius() - 0.5).abs() < 1e-12);
        assert_eq!(map.bounds(), Some(bounds));

        // Total clearance required for vehicle radius 1.0 is 1.5 m from (10, 10).
        assert!(!map.is_point_free(Vec2::new(11.4, 10.0), 1.0));
        assert!(map.is_point_free(Vec2::new(11.6, 10.0), 1.0));
        // Out of workspace margin.
        assert!(!map.is_point_free(Vec2::new(0.5, 10.0), 1.0));
        // Non-finite fails safe.
        assert!(!map.is_point_free(Vec2::new(f64::NAN, 10.0), 1.0));

        // Segment passing close to (10, 10) vs clear segment.
        assert!(!map.is_segment_free(Vec2::new(5.0, 11.4), Vec2::new(15.0, 11.4), 1.0));
        assert!(map.is_segment_free(Vec2::new(5.0, 12.0), Vec2::new(15.0, 12.0), 1.0));
    }

    #[test]
    fn custom_map_input_feeds_both_grid_and_point_map() {
        struct RadarDetections {
            targets: [(f64, f64); 2],
        }

        impl MapInput for RadarDetections {
            fn for_each_obstacle_point(&self, f: &mut dyn FnMut(Vec2)) {
                for &(x, y) in &self.targets {
                    f(Vec2::new(x, y));
                }
            }
        }

        let radar = RadarDetections {
            targets: [(5.5, 4.5), (12.5, 8.5)],
        };

        let mut grid = OccupancyGrid2D::new_empty(Vec2::new(0.0, 0.0), 1.0, 20, 20);
        grid.apply_input(&radar);
        assert!(grid.is_cell_occupied(5, 4));
        assert!(grid.is_cell_occupied(12, 8));

        let pt_map = PointObstacleMap::from_input(&radar, 0.25);
        assert_eq!(pt_map.len(), 2);
        assert!(!pt_map.is_point_free(Vec2::new(5.5, 4.5), 0.5));
        assert!(pt_map.is_point_free(Vec2::new(2.0, 2.0), 0.5));
    }

    #[test]
    fn lidar_all_nan_and_all_inf_scans_behave_safely() {
        let mut grid = OccupancyGrid2D::new_empty(Vec2::new(0.0, 0.0), 1.0, 20, 10);
        grid.set_cell(8, 5, true);
        let pose = Pose2D::new(1.5, 5.5, 0.0);

        // All-NaN scan: emits 0 points and leaves existing occupied cells untouched.
        let nan_ranges = [f64::NAN; 8];
        let all_nan = LidarScan2DRef::new(pose, -0.5, 0.1, 0.2, 12.0, &nan_ranges);
        assert!(all_nan.to_point_cloud().is_empty());
        grid.apply_input(&all_nan);
        assert!(grid.is_cell_occupied(8, 5));

        // All-+Inf scan with clear_free_rays = false: emits 0 points and leaves cell occupied.
        let inf_ranges = [f64::INFINITY; 3];
        let all_inf_no_clear = LidarScan2DRef::new(pose, -0.1, 0.1, 0.2, 12.0, &inf_ranges)
            .with_clear_free_rays(false);
        assert!(all_inf_no_clear.to_point_cloud().is_empty());
        grid.apply_input(&all_inf_no_clear);
        assert!(grid.is_cell_occupied(8, 5));

        // All-+Inf scan with clear_free_rays = true: emits 0 points and clears along beam (i=1 -> angle 0).
        let all_inf_clear = LidarScan2DRef::new(pose, -0.1, 0.1, 0.2, 12.0, &inf_ranges);
        assert!(all_inf_clear.to_point_cloud().is_empty());
        grid.apply_input(&all_inf_clear);
        assert!(!grid.is_cell_occupied(8, 5));
    }

    #[test]
    fn lidar_sensor_outside_grid_clips_rays_into_and_away_from_grid() {
        let mut grid = OccupancyGrid2D::new_empty(Vec2::new(0.0, 0.0), 1.0, 20, 10);
        // Pre-occupy cell (3, 5) which lies between the external sensor and the hit at x=8.
        grid.set_cell(3, 5, true);

        // Sensor is 5 m to the left of the grid, shooting +X into the grid at range 13.5 -> hit at x=8.5.
        let outside_shooting_in =
            LidarScan2DRef::new(Pose2D::new(-5.0, 5.5, 0.0), 0.0, 0.1, 0.2, 25.0, &[13.5]);
        grid.apply_input(&outside_shooting_in);
        assert!(!grid.is_cell_occupied(3, 5));
        assert!(grid.is_cell_occupied(8, 5));

        // Sensor outside grid shooting away (-X) misses the grid entirely without panic or mutation.
        let outside_shooting_away = LidarScan2DRef::new(
            Pose2D::new(-5.0, 5.5, core::f64::consts::PI),
            0.0,
            0.1,
            0.2,
            25.0,
            &[10.0, f64::INFINITY],
        );
        grid.apply_input(&outside_shooting_away);
        assert!(grid.is_cell_occupied(8, 5));
    }

    #[test]
    fn lidar_from_f32_ranges_handles_nan_inf_and_valid_hits() {
        let mut grid = OccupancyGrid2D::new_empty(Vec2::new(0.0, 0.0), 1.0, 20, 10);
        grid.set_cell(10, 5, true);
        let pose = Pose2D::new(1.5, 5.5, 0.0);
        let raw_f32 = [
            f32::NAN,
            f32::NEG_INFINITY,
            -1.0f32,
            f32::INFINITY, // beam 3: clears along angle 0 (angle_min = -0.9 + 3*0.3 = 0)
            5.0f32,        // beam 4: valid hit at angle +0.3 rad
        ];
        let scan = LidarScan2D::from_f32_ranges(pose, -0.9, 0.3, 0.2, 12.0, &raw_f32);
        let cloud = scan.to_point_cloud();
        assert_eq!(cloud.len(), 1);
        let expected_hit = pose.position() + Vec2::from_angle(0.3) * 5.0;
        assert!(cloud.points()[0].distance(expected_hit) < 1e-6);

        grid.apply_input(&scan);
        // Beam 3 (+inf at angle 0) cleared (10, 5).
        assert!(!grid.is_cell_occupied(10, 5));
        // Beam 4 marked distinct hit cell.
        let (hc, hr) = grid.world_to_cell(expected_hit).unwrap();
        assert_ne!((hc, hr), (10, 5));
        assert!(grid.is_cell_occupied(hc, hr));
    }

    #[test]
    fn empty_point_obstacle_map_and_non_finite_cloud_handling() {
        // Empty map without bounds.
        let empty = PointObstacleMap::from_points(&[], 0.5);
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.bounds(), None);
        assert!(empty.is_point_free(Vec2::new(0.0, 0.0), 1.0));
        assert!(empty.is_segment_free(Vec2::new(-10.0, 0.0), Vec2::new(10.0, 0.0), 1.0));
        // Non-finite query or negative radius still fails safe.
        assert!(!empty.is_point_free(Vec2::new(f64::NAN, 0.0), 1.0));
        assert!(!empty.is_point_free(Vec2::new(0.0, 0.0), -0.1));
        assert!(!empty.is_segment_free(Vec2::new(0.0, 0.0), Vec2::new(f64::INFINITY, 0.0), 1.0));

        // All-non-finite input produces an empty map with bounds respected.
        let bounds = Bounds2D::new(0.0, 0.0, 10.0, 10.0);
        let bad_pts = [Vec2::new(f64::NAN, 1.0), Vec2::new(2.0, f64::INFINITY)];
        let bounded = PointObstacleMap::from_points(&bad_pts, 0.25).with_bounds(bounds);
        assert!(bounded.is_empty());
        assert!(bounded.is_point_free(Vec2::new(5.0, 5.0), 1.0));
        assert!(!bounded.is_point_free(Vec2::new(0.5, 5.0), 1.0));

        // PointCloud2D edge cases: empty bounds, clear, and non-finite transform pose.
        let mut cloud =
            PointCloud2D::from_points(vec![Vec2::new(1.0, 2.0), Vec2::new(f64::NAN, 0.0)]);
        assert_eq!(cloud.len(), 1);
        assert!(cloud.transform(Pose2D::new(f64::NAN, 0.0, 0.0)).is_empty());
        cloud.clear();
        assert!(cloud.is_empty());
        assert_eq!(cloud.bounds(), None);
    }

    #[test]
    #[should_panic(expected = "point_radius")]
    fn point_obstacle_map_rejects_negative_radius() {
        let _ = PointObstacleMap::from_points(&[], -0.1);
    }
}
