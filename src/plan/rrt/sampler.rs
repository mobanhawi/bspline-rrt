//! Configuration sampling strategies:
//! - Informed RRT* prolate-ellipse sampling during anytime optimization
//! - Bridge-test narrow-passage sampling
//! - Uniform workspace sampling preserving Voronoi bias

use core::f64::consts::PI;

#[cfg(all(not(feature = "std"), not(test)))]
use crate::math::FloatExt;

use crate::geometry::{Pose2D, Vec2};
use crate::rng::Rng;

use super::PlanContext;

/// Configuration sampler bound to a single planning query `(start, goal)`.
pub(super) struct Sampler<'a> {
    ctx: &'a PlanContext<'a>,
    start: Vec2,
    goal: Vec2,
    c_min: f64,
}

impl<'a> Sampler<'a> {
    /// Creates a sampler for the given planning context and start/goal positions.
    pub(super) fn new(ctx: &'a PlanContext<'a>, start: Vec2, goal: Vec2) -> Self {
        Self {
            ctx,
            start,
            goal,
            c_min: start.distance(goal),
        }
    }

    /// Draws a random pose `q_rand` using informed ellipse, bridge-test, or uniform sampling.
    pub(super) fn sample(&self, rng: &mut Rng, best_arc_length: Option<f64>) -> Pose2D {
        if let Some(c_best) = best_arc_length {
            if let Some(pose) = self.sample_informed_ellipse(rng, c_best) {
                return pose;
            }
        }

        if let Some(pose) = self.sample_bridge_test(rng) {
            return pose;
        }

        self.sample_uniform(rng)
    }

    fn sample_informed_ellipse(&self, rng: &mut Rng, c_best: f64) -> Option<Pose2D> {
        if c_best <= self.c_min + 1e-3 || rng.next_f64() >= 0.85 {
            return None;
        }
        let center = self.start.midpoint(self.goal);
        let phi = (self.goal - self.start).angle();
        let r1 = 0.5 * c_best;
        let r2 = 0.5 * (c_best * c_best - self.c_min * self.c_min).max(0.0).sqrt();

        for _ in 0..8 {
            let angle = rng.range_f64(0.0, 2.0 * PI);
            let rad = rng.next_f64().sqrt();
            let local = Vec2::new(rad * r1 * angle.cos(), rad * r2 * angle.sin());
            let world = center + local.rotate(phi);
            if self.ctx.config.bounds.contains(world) {
                let theta = rng.range_f64(-PI, PI);
                return Some(Pose2D::new(world.x, world.y, theta));
            }
        }
        None
    }

    fn sample_bridge_test(&self, rng: &mut Rng) -> Option<Pose2D> {
        let cfg = self.ctx.config;
        if cfg.bridge_test_probability <= 0.0 || rng.next_f64() >= cfg.bridge_test_probability {
            return None;
        }

        for _ in 0..4 {
            let p1 = Vec2::new(
                rng.range_f64(cfg.bounds.min_x, cfg.bounds.max_x),
                rng.range_f64(cfg.bounds.min_y, cfg.bounds.max_y),
            );
            if !self.ctx.map.is_point_free(p1, self.ctx.radius) {
                let p2 = Vec2::new(
                    p1.x + rng.next_normal() * cfg.bridge_test_sigma,
                    p1.y + rng.next_normal() * cfg.bridge_test_sigma,
                );
                if cfg.bounds.contains(p2) && !self.ctx.map.is_point_free(p2, self.ctx.radius) {
                    let mid = p1.midpoint(p2);
                    if self.ctx.map.is_point_free(mid, self.ctx.radius) {
                        let theta = rng.range_f64(-PI, PI);
                        return Some(Pose2D::new(mid.x, mid.y, theta));
                    }
                }
            }
        }
        None
    }

    fn sample_uniform(&self, rng: &mut Rng) -> Pose2D {
        let bounds = self.ctx.config.bounds;
        Pose2D::new(
            rng.range_f64(bounds.min_x, bounds.max_x),
            rng.range_f64(bounds.min_y, bounds.max_y),
            rng.range_f64(-PI, PI),
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::geometry::Bounds2D;
    use crate::map::{Box2D, ObstacleSet};
    use crate::plan::rrt::PlannerConfig;
    use crate::vehicle::BicycleModel;

    use super::*;

    #[test]
    fn sampler_stays_within_bounds_for_uniform_bridge_and_ellipse_modes() {
        let bounds = Bounds2D::new(0.0, 0.0, 40.0, 30.0);
        let mut obs = ObstacleSet::new().with_bounds(bounds);
        obs.add_box(Box2D::new(18.0, 0.0, 22.0, 12.0));
        obs.add_box(Box2D::new(18.0, 18.0, 22.0, 30.0));

        let vehicle = BicycleModel::default();
        let mut cfg = PlannerConfig::new(vehicle, bounds);
        cfg.bridge_test_probability = 0.5;
        let ctx = PlanContext::new(&cfg, &obs);

        let start = Vec2::new(5.0, 15.0);
        let goal = Vec2::new(35.0, 15.0);
        let sampler = Sampler::new(&ctx, start, goal);
        let mut rng = Rng::from_seed(314);

        // Uniform + bridge-test phase.
        for _ in 0..200 {
            let q = sampler.sample(&mut rng, None);
            assert!(bounds.contains(q.position()));
            assert!(q.theta >= -PI && q.theta <= PI);
        }

        // Informed ellipse phase: samples lie within workspace bounds and ellipse (when chosen).
        let c_best = 40.0;
        let mut inside_ellipse = 0usize;
        for _ in 0..300 {
            let q = sampler.sample(&mut rng, Some(c_best));
            assert!(bounds.contains(q.position()));
            if q.position().distance(start) + q.position().distance(goal) <= c_best + 1e-6 {
                inside_ellipse += 1;
            }
        }
        // ~85% of samples should come from inside the informed ellipse.
        assert!(
            inside_ellipse > 200,
            "Expected mostly ellipse samples, got {inside_ellipse}/300"
        );
    }
}
