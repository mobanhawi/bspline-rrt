//! Motion planning, B-spline parameterization, curvature bounds, and longitudinal
//! trajectory velocity profiling.
//!
//! This module consumes environment representations exclusively through the
//! [`crate::map::CollisionMap`] trait, keeping all planning algorithms cleanly decoupled from
//! how maps are built or updated from sensors.

pub mod bspline;
pub mod curvature;
pub mod cusp;
pub mod rrt;
pub mod trajectory;

pub use bspline::{
    clamped_uniform_knots, for_each_clamped_turn_arc_point, insert_midpoints,
    insert_quintic_subdivisions, sample_clamped_turn_arc, sample_local_turn_arc,
    try_for_each_clamped_turn_arc_point, try_for_each_clamped_turn_arc_pose, CubicBSpline,
    QuinticBSpline, SplineSample, TurnArcClamping,
};
pub use curvature::{
    curvature_eq6, curvature_uniform_span1, peak_curvature, segment_peak_curvature,
    solve_min_interior_angle, CurvatureBoundMode,
};
pub use cusp::{
    CuspPlanner, CuspPlannerConfig, GearSegment, MotionDirection, MultiGearPlan,
    MultiGearTrajectory, MultiGearTrajectoryPoint,
};
pub use rrt::{
    BSplineRrtPlanner, PlanError, PlanResult, PlanStats, PlannerConfig, ReplanResult, ReplanSession,
};
pub use trajectory::{
    generate_quintic_velocity_profile, generate_velocity_profile, Trajectory, TrajectoryPoint,
    VelocityProfileConfig,
};

#[cfg(all(not(feature = "std"), not(test)))]
use crate::math::FloatExt;

use crate::geometry::{Pose2D, Vec2};
use crate::map::CollisionMap;
use crate::vehicle::VehicleFootprint;

/// Extension trait adding cubic B-spline and vehicle-footprint collision verification
/// to any [`CollisionMap`].
///
/// Keeping spline- and vehicle-specific collision queries in `crate::plan` preserves a strict
/// one-way dependency from planning onto maps (`crate::plan -> crate::map`). All methods
/// evaluate geometry on the stack with **zero heap allocations** and short-circuit on the
/// first colliding primitive.
pub trait SplineCollisionExt: CollisionMap {
    /// Returns `true` if `footprint` placed at `pose` is collision-free.
    ///
    /// - [`VehicleFootprint::SingleCircle`]: delegates directly to `is_point_free`.
    /// - [`VehicleFootprint::MultiCircle`]: verifies every transformed body-frame disk.
    /// - [`VehicleFootprint::OrientedBox`]: verifies the exact 4 perimeter edges at radius `0`,
    ///   an inscribed core centerline capsule (guaranteeing zero missed interior obstacles),
    ///   and 4 strictly interior corner-fill disks that never protrude outside the OBB.
    #[must_use]
    fn is_pose_footprint_free(&self, pose: Pose2D, footprint: &VehicleFootprint) -> bool {
        if !pose.is_finite() {
            return false;
        }
        match footprint {
            VehicleFootprint::SingleCircle { radius } => {
                self.is_point_free(pose.position(), *radius)
            }
            VehicleFootprint::MultiCircle { circles, count } => circles[..*count]
                .iter()
                .all(|c| self.is_point_free(c.world_center(pose), c.radius)),
            VehicleFootprint::OrientedBox {
                length,
                width,
                rear_overhang,
            } => {
                let x0 = -rear_overhang;
                let x1 = length - rear_overhang;
                let hy = 0.5 * width;

                // 1. Exact 4 perimeter edges (zero over-approximation outside the box).
                let c0 = pose.transform_point(Vec2::new(x0, -hy));
                let c1 = pose.transform_point(Vec2::new(x1, -hy));
                let c2 = pose.transform_point(Vec2::new(x1, hy));
                let c3 = pose.transform_point(Vec2::new(x0, hy));
                if !self.is_segment_free(c0, c1, 0.0)
                    || !self.is_segment_free(c1, c2, 0.0)
                    || !self.is_segment_free(c2, c3, 0.0)
                    || !self.is_segment_free(c3, c0, 0.0)
                {
                    return false;
                }

                // 2. Inscribed core capsule catching any interior obstacle completely inside OBB.
                if length >= width {
                    let r = hy;
                    let a = pose.transform_point(Vec2::new(x0 + r, 0.0));
                    let b = pose.transform_point(Vec2::new(x1 - r, 0.0));
                    if !self.is_segment_free(a, b, r) {
                        return false;
                    }
                    let rk = 0.25 * width;
                    for &(cx, cy) in &[
                        (x0 + rk, -hy + rk),
                        (x1 - rk, -hy + rk),
                        (x1 - rk, hy - rk),
                        (x0 + rk, hy - rk),
                    ] {
                        if !self.is_point_free(pose.transform_point(Vec2::new(cx, cy)), rk) {
                            return false;
                        }
                    }
                } else {
                    let r = 0.5 * length;
                    let cx = 0.5 * (x0 + x1);
                    let a = pose.transform_point(Vec2::new(cx, -hy + r));
                    let b = pose.transform_point(Vec2::new(cx, hy - r));
                    if !self.is_segment_free(a, b, r) {
                        return false;
                    }
                    let rk = 0.25 * length;
                    for &(px, py) in &[
                        (x0 + rk, -hy + rk),
                        (x1 - rk, -hy + rk),
                        (x1 - rk, hy - rk),
                        (x0 + rk, hy - rk),
                    ] {
                        if !self.is_point_free(pose.transform_point(Vec2::new(px, py)), rk) {
                            return false;
                        }
                    }
                }
                true
            }
        }
    }

    /// Returns `true` if sweeping `footprint` at constant vehicle heading `heading` along the
    /// straight rear-axle segment `a -> b` is collision-free.
    #[must_use]
    fn is_segment_footprint_free(
        &self,
        a: Vec2,
        b: Vec2,
        heading: f64,
        footprint: &VehicleFootprint,
    ) -> bool {
        if !a.is_finite() || !b.is_finite() || !heading.is_finite() {
            return false;
        }
        match footprint {
            VehicleFootprint::SingleCircle { radius } => self.is_segment_free(a, b, *radius),
            VehicleFootprint::MultiCircle { circles, count } => {
                let pose_a = Pose2D::new(a.x, a.y, heading);
                let pose_b = Pose2D::new(b.x, b.y, heading);
                circles[..*count].iter().all(|c| {
                    let wa = c.world_center(pose_a);
                    let wb = c.world_center(pose_b);
                    self.is_segment_free(wa, wb, c.radius)
                })
            }
            VehicleFootprint::OrientedBox { length, width, .. } => {
                let dist = a.distance(b);
                let step = (0.35 * length.min(*width)).max(0.25);
                let n = ((dist / step).ceil() as usize).max(1);
                for i in 0..=n {
                    let t = i as f64 / n as f64;
                    let p = a.lerp(b, t);
                    if !self.is_pose_footprint_free(Pose2D::new(p.x, p.y, heading), footprint) {
                        return false;
                    }
                }
                true
            }
        }
    }

    /// Returns `true` if the local uniform cubic B-spline corner arc for `(prev, corner, next)`
    /// is collision-free (prevents inner-corner cutting into nearby obstacles).
    #[must_use]
    fn is_turn_arc_free(
        &self,
        prev: Vec2,
        corner: Vec2,
        next: Vec2,
        radius: f64,
        samples_per_span: usize,
    ) -> bool {
        self.is_clamped_turn_arc_free(
            prev,
            corner,
            next,
            TurnArcClamping::Uniform,
            radius,
            samples_per_span,
        )
    }

    /// Returns `true` if the exact cubic B-spline turning arc for `(prev, corner, next)` under
    /// the specified [`TurnArcClamping`] configuration is collision-free.
    #[must_use]
    fn is_clamped_turn_arc_free(
        &self,
        prev: Vec2,
        corner: Vec2,
        next: Vec2,
        clamping: TurnArcClamping,
        radius: f64,
        samples_per_span: usize,
    ) -> bool {
        let mut prev_pt: Option<Vec2> = None;
        try_for_each_clamped_turn_arc_point(
            prev,
            corner,
            next,
            clamping,
            samples_per_span,
            |curr| {
                let ok = match prev_pt {
                    None => self.is_point_free(curr, radius),
                    Some(p0) => self.is_segment_free(p0, curr, radius),
                };
                prev_pt = Some(curr);
                ok
            },
        )
    }

    /// Returns `true` if sweeping `footprint` oriented along the exact cubic B-spline tangent
    /// through turning corner `(prev, corner, next)` (in forward travel order) is collision-free.
    #[must_use]
    fn is_clamped_turn_arc_footprint_free(
        &self,
        prev: Vec2,
        corner: Vec2,
        next: Vec2,
        clamping: TurnArcClamping,
        footprint: &VehicleFootprint,
        samples_per_span: usize,
    ) -> bool {
        if let Some(radius) = footprint.is_single_circle() {
            return self.is_clamped_turn_arc_free(
                prev,
                corner,
                next,
                clamping,
                radius,
                samples_per_span,
            );
        }
        let mut prev_pose: Option<Pose2D> = None;
        try_for_each_clamped_turn_arc_pose(prev, corner, next, clamping, samples_per_span, |pose| {
            let ok = match (prev_pose, footprint) {
                (None, _) => self.is_pose_footprint_free(pose, footprint),
                (Some(p0), VehicleFootprint::MultiCircle { circles, count }) => {
                    circles[..*count].iter().all(|c| {
                        self.is_segment_free(c.world_center(p0), c.world_center(pose), c.radius)
                    })
                }
                (Some(_), _) => self.is_pose_footprint_free(pose, footprint),
            };
            prev_pose = Some(pose);
            ok
        })
    }

    /// Returns `true` if a sampled [`CubicBSpline`] trajectory is collision-free for a circular
    /// vehicle of radius `radius` (zero heap allocations).
    #[must_use]
    fn is_spline_free(&self, spline: &CubicBSpline, radius: f64, samples: usize) -> bool {
        let n = samples.max(2);
        let mut prev = spline.position(0.0);
        if !self.is_point_free(prev, radius) {
            return false;
        }
        for i in 1..n {
            let u = i as f64 / (n - 1) as f64;
            let curr = spline.position(u);
            if !self.is_segment_free(prev, curr, radius) {
                return false;
            }
            prev = curr;
        }
        true
    }

    /// Returns `true` if sweeping `footprint` oriented along `spline.heading(u)` over the entire
    /// [`CubicBSpline`] is collision-free (zero heap allocations).
    #[must_use]
    fn is_spline_footprint_free(
        &self,
        spline: &CubicBSpline,
        footprint: &VehicleFootprint,
        samples: usize,
    ) -> bool {
        if let Some(radius) = footprint.is_single_circle() {
            return self.is_spline_free(spline, radius, samples);
        }
        let n = samples.max(2);
        let p0_pos = spline.position(0.0);
        let mut prev_pose = Pose2D::new(p0_pos.x, p0_pos.y, spline.heading(0.0));
        if !self.is_pose_footprint_free(prev_pose, footprint) {
            return false;
        }
        for i in 1..n {
            let u = i as f64 / (n - 1) as f64;
            let pos = spline.position(u);
            let pose = Pose2D::new(pos.x, pos.y, spline.heading(u));
            let ok = match footprint {
                VehicleFootprint::MultiCircle { circles, count } => {
                    circles[..*count].iter().all(|c| {
                        self.is_segment_free(
                            c.world_center(prev_pose),
                            c.world_center(pose),
                            c.radius,
                        )
                    })
                }
                _ => self.is_pose_footprint_free(pose, footprint),
            };
            if !ok {
                return false;
            }
            prev_pose = pose;
        }
        true
    }

    /// Returns `true` if a sampled `C^4` [`QuinticBSpline`] trajectory is collision-free for a
    /// circular vehicle of radius `radius` (zero heap allocations).
    #[must_use]
    fn is_quintic_spline_free(&self, spline: &QuinticBSpline, radius: f64, samples: usize) -> bool {
        let n = samples.max(2);
        let mut prev = spline.position(0.0);
        if !self.is_point_free(prev, radius) {
            return false;
        }
        for i in 1..n {
            let u = i as f64 / (n - 1) as f64;
            let curr = spline.position(u);
            if !self.is_segment_free(prev, curr, radius) {
                return false;
            }
            prev = curr;
        }
        true
    }

    /// Returns `true` if sweeping `footprint` oriented along `spline.heading(u)` over the entire
    /// `C^4` [`QuinticBSpline`] is collision-free (zero heap allocations).
    #[must_use]
    fn is_quintic_spline_footprint_free(
        &self,
        spline: &QuinticBSpline,
        footprint: &VehicleFootprint,
        samples: usize,
    ) -> bool {
        if let Some(radius) = footprint.is_single_circle() {
            return self.is_quintic_spline_free(spline, radius, samples);
        }
        let n = samples.max(2);
        let p0_pos = spline.position(0.0);
        let mut prev_pose = Pose2D::new(p0_pos.x, p0_pos.y, spline.heading(0.0));
        if !self.is_pose_footprint_free(prev_pose, footprint) {
            return false;
        }
        for i in 1..n {
            let u = i as f64 / (n - 1) as f64;
            let pos = spline.position(u);
            let pose = Pose2D::new(pos.x, pos.y, spline.heading(u));
            let ok = match footprint {
                VehicleFootprint::MultiCircle { circles, count } => {
                    circles[..*count].iter().all(|c| {
                        self.is_segment_free(
                            c.world_center(prev_pose),
                            c.world_center(pose),
                            c.radius,
                        )
                    })
                }
                _ => self.is_pose_footprint_free(pose, footprint),
            };
            if !ok {
                return false;
            }
            prev_pose = pose;
        }
        true
    }
}

impl<T: CollisionMap + ?Sized> SplineCollisionExt for T {}

#[cfg(test)]
mod tests {
    use core::f64::consts::FRAC_PI_2;

    use crate::geometry::Bounds2D;
    use crate::map::{Box2D, Circle2D, ObstacleSet};

    use super::*;

    #[test]
    fn zero_alloc_turn_arc_matches_polyline_check_across_all_clamping_modes() {
        let bounds = Bounds2D::new(0.0, 0.0, 20.0, 20.0);
        let mut obs = ObstacleSet::new().with_bounds(bounds);
        obs.add_circle(Circle2D::new(Vec2::new(9.3, 10.7), 0.1));

        let prev = Vec2::new(6.0, 10.0);
        let corner = Vec2::new(10.0, 10.0);
        let next = Vec2::new(10.0, 14.0);
        let radius = 0.25;

        for clamping in [
            TurnArcClamping::Uniform,
            TurnArcClamping::StartClamped,
            TurnArcClamping::EndClamped,
            TurnArcClamping::BothClamped,
        ] {
            let sampled = sample_clamped_turn_arc(prev, corner, next, clamping, 8);
            let poly_free = obs.is_polyline_free(&sampled, radius);
            let stream_free = obs.is_clamped_turn_arc_free(prev, corner, next, clamping, radius, 8);
            assert_eq!(poly_free, stream_free, "Mismatch for clamping={clamping:?}");

            let dyn_map: &dyn CollisionMap = &obs;
            assert_eq!(
                dyn_map.is_clamped_turn_arc_free(prev, corner, next, clamping, radius, 8),
                poly_free
            );
        }
    }

    #[test]
    fn oriented_and_multi_circle_footprints_respect_heading_in_narrow_corridor() {
        let bounds = Bounds2D::new(0.0, 0.0, 30.0, 20.0);
        let mut obs = ObstacleSet::new().with_bounds(bounds);
        obs.add_box(Box2D::new(0.0, 0.0, 30.0, 8.5));
        obs.add_box(Box2D::new(0.0, 11.5, 30.0, 20.0));

        let multi = VehicleFootprint::from_rectangle(4.5, 1.8, 0.9, 3);
        let obb = VehicleFootprint::oriented_box(4.5, 1.8, 0.9);

        let aligned = Pose2D::new(10.0, 10.0, 0.0);
        let sideways = Pose2D::new(10.0, 10.0, FRAC_PI_2);

        assert!(obs.is_pose_footprint_free(aligned, &multi));
        assert!(!obs.is_pose_footprint_free(sideways, &multi));

        assert!(obs.is_pose_footprint_free(aligned, &obb));
        assert!(!obs.is_pose_footprint_free(sideways, &obb));

        let mut obs_dot = ObstacleSet::new().with_bounds(bounds);
        obs_dot.add_circle(Circle2D::new(Vec2::new(12.0, 10.0), 0.05));
        assert!(!obs_dot.is_pose_footprint_free(aligned, &obb));
        assert!(!obs_dot.is_pose_footprint_free(aligned, &multi));
    }
}
