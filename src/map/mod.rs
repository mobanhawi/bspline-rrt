//! Environment & sensor-map representations and collision queries.
//!
//! This module is strictly decoupled from motion planning (`crate::plan`): it owns all
//! environment geometry, occupancy grids, composite map fusion, and sensor-to-map ingestion
//! pipelines without depending on B-splines, curvature solvers, or RRT planners.
//!
//! # Core Abstractions
//! - [`CollisionMap`]: Minimal, real-time-friendly collision query interface consumed by planners.
//! - [`ObstacleSet`]: Continuous geometric map supporting [`Box2D`], [`Circle2D`], and
//!   convex/non-convex [`Polygon2D`] obstacles.
//! - [`OccupancyGrid2D`]: Raster 2D occupancy grid supporting live ray-traced updates,
//!   in-place clearing, and reusable-buffer Euclidean disk inflation (`O(1)` point queries).
//! - [`CompositeMap`]: Fuses heterogeneous map layers (e.g., live LIDAR grid + static HD-map zones).
//! - [`sensor`]: Generic [`MapInput`] trait, [`LidarScan2D`] / zero-copy [`LidarScan2DRef`],
//!   [`PointCloud2D`], and grid-free KD-tree-backed [`PointObstacleMap`].

pub mod composite;
pub mod grid;
pub mod sensor;
pub mod shapes;

pub use composite::CompositeMap;
pub use grid::{LogOddsConfig, OccupancyGrid2D};
pub use sensor::{LidarScan2D, LidarScan2DRef, MapInput, PointCloud2D, PointObstacleMap};
pub use shapes::{Box2D, Circle2D, ObstacleSet, Polygon2D};

use crate::geometry::{Bounds2D, Vec2};

/// Abstraction over a 2D environment map supporting collision queries with circular vehicle
/// inflation `radius` (meters).
///
/// Any map source—occupancy grid, geometric obstacle list, KD-tree point cloud, or custom
/// firmware map—implements this trait to plug directly into [`crate::plan::BSplineRrtPlanner`].
pub trait CollisionMap: Send + Sync {
    /// Returns `true` if a disk of radius `radius` centered at `p` is collision-free.
    #[must_use]
    fn is_point_free(&self, p: Vec2, radius: f64) -> bool;

    /// Returns `true` if the swept capsule of radius `radius` along segment `a -> b`
    /// is collision-free.
    #[must_use]
    fn is_segment_free(&self, a: Vec2, b: Vec2, radius: f64) -> bool;

    /// Returns `true` if every consecutive segment in `points` is collision-free.
    #[must_use]
    fn is_polyline_free(&self, points: &[Vec2], radius: f64) -> bool {
        match points {
            [] => true,
            [p] => self.is_point_free(*p, radius),
            _ => points
                .windows(2)
                .all(|w| self.is_segment_free(w[0], w[1], radius)),
        }
    }

    /// Returns the world-space workspace bounds covered by this map, if bounded.
    #[must_use]
    fn bounds(&self) -> Option<Bounds2D> {
        None
    }
}
