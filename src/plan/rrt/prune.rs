//! Multi-pass `Prune` waypoint shortcutting (Section III-A + windowed multi-node skip).

use alloc::vec::Vec;

use crate::geometry::Vec2;
use crate::plan::bspline::TurnArcClamping;
use crate::plan::curvature::segment_peak_curvature;
use crate::plan::SplineCollisionExt;

use super::PlanContext;

/// Removes redundant intermediate waypoints whenever connecting `w[i]` directly to `w[j]`
/// preserves collision freedom and curvature feasibility at both endpoints `w[i]` and `w[j]`.
pub(super) fn prune_waypoints(
    ctx: &PlanContext<'_>,
    raw: &[Vec2],
    protect_start: bool,
    protect_goal: bool,
) -> Vec<Vec2> {
    let mut pts = raw.to_vec();
    let min_i = usize::from(protect_start);
    let goal_margin = usize::from(protect_goal);

    for _pass in 0..ctx.config.prune_passes {
        if pts.len() <= min_i + 2 + goal_margin {
            break;
        }
        let mut changed = false;
        let mut i = min_i;
        while i + 2 <= pts.len().saturating_sub(1 + goal_margin) {
            let max_j = pts.len() - 1 - goal_margin;
            // Try farthest valid shortcut `i -> j` first (greedy triangle-inequality skip).
            let best_j = ((i + 2)..=max_j)
                .rev()
                .find(|&j| shortcut_valid(ctx, &pts, i, j));
            if let Some(j) = best_j {
                pts.drain((i + 1)..j);
                changed = true;
            } else {
                i += 1;
            }
        }
        if !changed {
            break;
        }
    }
    pts
}

fn shortcut_valid(ctx: &PlanContext<'_>, pts: &[Vec2], i: usize, j: usize) -> bool {
    let a = pts[i];
    let b = pts[j];
    if a.distance(b) < ctx.config.d_min {
        return false;
    }

    // Check corner at `i` if `i > 0`: (pts[i-1], pts[i], pts[j]).
    if i > 0 {
        let k_left = segment_peak_curvature(pts[i - 1], a, b, ctx.config.curvature_mode);
        if k_left > ctx.k_max {
            return false;
        }
    }

    // Check corner at `j` if `j + 1 < pts.len()`: (pts[i], pts[j], pts[j+1]).
    if j + 1 < pts.len() {
        let k_right = segment_peak_curvature(a, b, pts[j + 1], ctx.config.curvature_mode);
        if k_right > ctx.k_max {
            return false;
        }
    }

    // Collision check straight edge and affected corner arcs (pts is in forward travel order).
    let edge_heading = (b - a).angle();
    if !ctx.is_directed_segment_free(a, b, edge_heading) {
        return false;
    }
    if ctx.config.check_spline_arc_collision {
        let samples = ctx.config.spline_arc_samples_per_span;
        if i > 0
            && !ctx.map.is_clamped_turn_arc_footprint_free(
                pts[i - 1],
                a,
                b,
                TurnArcClamping::from_flags(i == 1, j + 1 == pts.len()),
                ctx.footprint,
                samples,
            )
        {
            return false;
        }
        if j + 1 < pts.len()
            && !ctx.map.is_clamped_turn_arc_footprint_free(
                a,
                b,
                pts[j + 1],
                TurnArcClamping::from_flags(i == 0, j + 2 == pts.len()),
                ctx.footprint,
                samples,
            )
        {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use crate::geometry::Bounds2D;
    use crate::map::{Box2D, CollisionMap, ObstacleSet};
    use crate::plan::rrt::PlannerConfig;
    use crate::vehicle::BicycleModel;

    use super::*;

    #[test]
    fn prune_shortcuts_redundant_collinear_waypoints_respecting_protection() {
        let bounds = Bounds2D::new(0.0, 0.0, 40.0, 20.0);
        let obs = ObstacleSet::new().with_bounds(bounds);
        let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);
        let mut cfg = PlannerConfig::new(vehicle, bounds);
        cfg.d_min = 2.0;
        let ctx = PlanContext::new(&cfg, &obs);

        let raw = vec![
            Vec2::new(4.0, 10.0),
            Vec2::new(8.0, 10.0),
            Vec2::new(14.0, 10.0),
            Vec2::new(20.0, 10.0),
            Vec2::new(26.0, 10.0),
            Vec2::new(32.0, 10.0),
        ];

        // Without endpoint protection, all interior points collapse to [start, goal].
        let pruned_unprotected = prune_waypoints(&ctx, &raw, false, false);
        assert_eq!(pruned_unprotected, vec![raw[0], *raw.last().unwrap()]);

        // With both endpoints protected, start anchor (index 1) and goal anchor (len-2) are preserved.
        let pruned_protected = prune_waypoints(&ctx, &raw, true, true);
        assert_eq!(
            pruned_protected,
            vec![raw[0], raw[1], raw[raw.len() - 2], raw[raw.len() - 1]]
        );
    }

    #[test]
    fn prune_never_shortcuts_through_obstacle() {
        let bounds = Bounds2D::new(0.0, 0.0, 40.0, 30.0);
        let mut obs = ObstacleSet::new().with_bounds(bounds);
        obs.add_box(Box2D::new(16.0, 8.0, 24.0, 20.0));
        let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);
        let mut cfg = PlannerConfig::new(vehicle, bounds);
        cfg.d_min = 2.0;
        let ctx = PlanContext::new(&cfg, &obs);

        // Detour path going over the obstacle box.
        let raw = vec![
            Vec2::new(5.0, 14.0),
            Vec2::new(10.0, 18.0),
            Vec2::new(15.0, 24.0),
            Vec2::new(25.0, 24.0),
            Vec2::new(30.0, 18.0),
            Vec2::new(35.0, 14.0),
        ];
        let pruned = prune_waypoints(&ctx, &raw, false, false);
        assert!(pruned.len() >= 3);
        assert!(obs.is_polyline_free(&pruned, vehicle.collision_radius));
    }

    #[test]
    fn prune_detects_clamped_boundary_corner_collision_outside_uniform_arc() {
        use crate::map::Circle2D;
        use crate::plan::bspline::CubicBSpline;

        // 90-degree corner at (10, 10) with legs of length 4:
        // uniform arc midpoint is at (10 - 1/3, 10 + 1/3) (~0.471 m from corner),
        // while both-clamped K=3 spline midpoint is at (9.5, 10.5) (~0.707 m from corner).
        // Place a small obstacle at (9.3, 10.7) with radius 0.1 and vehicle radius 0.25:
        // dist to (9.5, 10.5) = 0.283 <= 0.35 (collides with clamped spline),
        // dist to uniform arc (~0.518) > 0.35 (uniform arc misses it!).
        let bounds = Bounds2D::new(0.0, 0.0, 20.0, 20.0);
        let mut obs = ObstacleSet::new().with_bounds(bounds);
        obs.add_circle(Circle2D::new(Vec2::new(9.3, 10.7), 0.1));

        let vehicle = BicycleModel::from_max_curvature(2.0, 1.0, 0.25);
        let mut cfg = PlannerConfig::new(vehicle, bounds);
        cfg.d_min = 1.0;
        cfg.check_spline_arc_collision = true;
        let ctx = PlanContext::new(&cfg, &obs);

        let raw = vec![
            Vec2::new(6.0, 10.0),
            Vec2::new(10.0, 10.0),
            Vec2::new(10.0, 12.0),
            Vec2::new(10.0, 14.0),
        ];
        // Shortcut i=1 -> j=3 would turn raw into K=3 both-clamped [(6,10), (10,10), (10,14)],
        // whose midpoint (9.5, 10.5) collides with the circle!
        let pruned = prune_waypoints(&ctx, &raw, false, false);
        let pruned_spline = CubicBSpline::from_waypoints(&pruned);
        assert!(
            obs.is_spline_free(&pruned_spline, vehicle.collision_radius, 200),
            "Prune produced a boundary-clamped spline that collides with an inner-corner obstacle"
        );
    }
}
