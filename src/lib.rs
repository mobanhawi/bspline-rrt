//! # `bspline-rrt`
//!
//! Pure-Rust, zero-dependency implementation of **Randomized Bidirectional B-Spline
//! Parameterization Motion Planning** for car-like nonholonomic vehicles
//! (Elbanhawi, Simic & Jazar, *IEEE Transactions on Intelligent Transportation Systems*, 2015),
//! architected with strict separation between **Maps** ([`map`]) and **Planning** ([`plan`])
//! for embedded and real-time robotics integration.
//!
//! ## Architecture
//! - [`map`]: Environment & sensor-map representations ([`CollisionMap`], [`OccupancyGrid2D`],
//!   [`ObstacleSet`], [`CompositeMap`], [`PointObstacleMap`]) and generic sensor ingestion
//!   ([`MapInput`], [`LidarScan2D`], zero-copy [`LidarScan2DRef`], [`PointCloud2D`]).
//!   Strictly independent of planning and B-spline types.
//! - [`plan`]: Bidirectional B-spline RRT planner ([`BSplineRrtPlanner`]), curvature bounds
//!   ([`CurvatureBoundMode`]), clamped cubic B-splines ([`CubicBSpline`]), longitudinal speed
//!   profiling ([`generate_velocity_profile`]), and zero-allocation spline collision helpers
//!   ([`SplineCollisionExt`]). Consumes maps solely through [`CollisionMap`].
//!
//! ## Quick Start
//!
//! ```rust
//! use bspline_rrt::{
//!     generate_velocity_profile, BSplineRrtPlanner, BicycleModel, Bounds2D, Box2D, ObstacleSet,
//!     PlannerConfig, Pose2D, VelocityProfileConfig,
//! };
//!
//! let bounds = Bounds2D::new(0.0, 0.0, 60.0, 40.0);
//! let mut obstacles = ObstacleSet::new().with_bounds(bounds);
//! obstacles.add_box(Box2D::new(24.0, 10.0, 34.0, 30.0));
//!
//! let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);
//! let config = PlannerConfig::new(vehicle, bounds);
//! let planner = BSplineRrtPlanner::new(config);
//!
//! let start = Pose2D::new(5.0, 20.0, 0.0);
//! let goal = Pose2D::new(55.0, 20.0, 0.0);
//! let result = planner.plan(start, goal, &obstacles).expect("path found");
//!
//! assert!(result.stats.max_curvature <= vehicle.max_curvature() + 1e-3);
//!
//! let trajectory = generate_velocity_profile(
//!     &result.spline,
//!     &vehicle,
//!     &VelocityProfileConfig::default(),
//! );
//! assert!(trajectory.total_time() > 0.0);
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![warn(missing_docs)]

extern crate alloc;

#[cfg(any(not(feature = "std"), test))]
mod math;

pub mod geometry;
#[cfg(feature = "json")]
pub mod json;
pub mod kdtree;
pub mod map;
pub mod plan;
pub mod rng;
#[cfg(feature = "svg")]
pub mod svg;
pub mod vehicle;

pub use geometry::{angle_diff, interior_angle, wrap_angle, Bounds2D, Pose2D, Vec2};
pub use kdtree::KdTree2D;
pub use map::{
    Box2D, Circle2D, CollisionMap, CompositeMap, LidarScan2D, LidarScan2DRef, LogOddsConfig,
    MapInput, ObstacleSet, OccupancyGrid2D, PointCloud2D, PointObstacleMap, Polygon2D,
};
pub use plan::{
    clamped_uniform_knots, curvature_eq6, curvature_uniform_span1, for_each_clamped_turn_arc_point,
    generate_quintic_velocity_profile, generate_velocity_profile, insert_midpoints,
    insert_quintic_subdivisions, peak_curvature, sample_clamped_turn_arc, sample_local_turn_arc,
    segment_peak_curvature, solve_min_interior_angle, try_for_each_clamped_turn_arc_point,
    try_for_each_clamped_turn_arc_pose, BSplineRrtPlanner, CubicBSpline, CurvatureBoundMode,
    CuspPlanner, CuspPlannerConfig, GearSegment, MotionDirection, MultiGearPlan,
    MultiGearTrajectory, MultiGearTrajectoryPoint, PlanError, PlanResult, PlanStats, PlannerConfig,
    QuinticBSpline, ReplanResult, ReplanSession, SplineCollisionExt, SplineSample, Trajectory,
    TrajectoryPoint, TurnArcClamping, VelocityProfileConfig,
};
pub use rng::Rng;
pub use vehicle::{BicycleModel, FootprintCircle, VehicleFootprint, MAX_FOOTPRINT_CIRCLES};

/// Backwards-compatible alias for [`CollisionMap`].
pub use map::CollisionMap as CollisionChecker;
/// Backwards-compatible alias for [`CompositeMap`].
pub use map::CompositeMap as CompositeCollisionChecker;
