//! Multi-gear / cusp maneuver planning (Reeds–Shepp style forward & reverse `C^2` B-spline
//! segments connected at zero-velocity gear-switch cusps) for tight parking bays and 3-point turns.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::{FRAC_PI_2, PI};

use crate::geometry::{wrap_angle, Pose2D, Vec2};
use crate::map::CollisionMap;
use crate::plan::bspline::CubicBSpline;
use crate::plan::rrt::{BSplineRrtPlanner, PlanError, PlanResult, PlannerConfig};
use crate::plan::trajectory::{generate_velocity_profile, VelocityProfileConfig};
use crate::plan::SplineCollisionExt;
use crate::rng::Rng;
use crate::vehicle::{BicycleModel, VehicleFootprint};

/// Driving gear direction along a [`GearSegment`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MotionDirection {
    /// Vehicle drives forward along its nose heading (`v >= 0`).
    Forward,
    /// Vehicle drives in reverse opposite its nose heading (`v <= 0`).
    Reverse,
}

impl MotionDirection {
    /// Returns `+1.0` for [`MotionDirection::Forward`] and `-1.0` for [`MotionDirection::Reverse`].
    #[inline]
    #[must_use]
    pub const fn sign(self) -> f64 {
        match self {
            Self::Forward => 1.0,
            Self::Reverse => -1.0,
        }
    }

    /// Returns the opposite driving direction.
    #[inline]
    #[must_use]
    pub const fn opposite(self) -> Self {
        match self {
            Self::Forward => Self::Reverse,
            Self::Reverse => Self::Forward,
        }
    }
}

/// A single constant-gear `C^2` cubic B-spline segment inside a [`MultiGearPlan`].
#[derive(Debug, Clone)]
pub struct GearSegment {
    /// Driving direction (`Forward` or `Reverse`).
    pub direction: MotionDirection,
    /// Pruned waypoints (ordered from segment start to segment end).
    pub waypoints: Vec<Vec2>,
    /// `C^2` cubic B-spline parameterized in travel direction (`u in [0, 1]`).
    pub spline: CubicBSpline,
    /// Segment arc length in meters.
    pub arc_length: f64,
    /// Peak absolute curvature along this segment (1/m).
    pub max_curvature: f64,
}

impl GearSegment {
    /// Evaluates the true vehicle nose pose `(x, y, theta_vehicle)` at parameter `u in [0, 1]`.
    ///
    /// For [`MotionDirection::Reverse`], the vehicle nose points opposite to the spline tangent
    /// (`wrap_angle(spline.heading(u) + PI)`).
    #[must_use]
    pub fn vehicle_pose(&self, u: f64) -> Pose2D {
        let pos = self.spline.position(u);
        let travel_heading = self.spline.heading(u);
        let heading = match self.direction {
            MotionDirection::Forward => travel_heading,
            MotionDirection::Reverse => wrap_angle(travel_heading + PI),
        };
        Pose2D::new(pos.x, pos.y, heading)
    }
}

/// A time-stamped state along a [`MultiGearTrajectory`] with signed speed and active gear.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultiGearTrajectoryPoint {
    /// Timestamp `t` (seconds from start of maneuver).
    pub t: f64,
    /// Cumulative traveled distance `s` (meters, non-decreasing across gears).
    pub s: f64,
    /// Index of the active [`GearSegment`].
    pub segment_index: usize,
    /// Active gear direction.
    pub direction: MotionDirection,
    /// Rear-axle world position `(x, y)` (meters).
    pub position: Vec2,
    /// True vehicle nose heading `theta` (radians).
    pub heading: f64,
    /// Signed geometric path curvature `k` (1/m) relative to travel direction.
    pub curvature: f64,
    /// Bicycle front-wheel steering angle `phi` (radians).
    pub steering_angle: f64,
    /// Signed longitudinal speed (`>= 0` in forward gear, `<= 0` in reverse gear, `0` at cusps).
    pub signed_speed: f64,
    /// Longitudinal acceleration along vehicle travel direction (m/s^2).
    pub lon_accel: f64,
    /// Lateral acceleration `v^2 * k` (m/s^2).
    pub lat_accel: f64,
}

/// Complete time-parameterized multi-gear trajectory with zero-speed cusps between segments.
#[derive(Debug, Clone)]
pub struct MultiGearTrajectory {
    points: Vec<MultiGearTrajectoryPoint>,
    cusp_times: Vec<f64>,
}

impl MultiGearTrajectory {
    /// Returns all trajectory points ordered monotonically in time.
    #[inline]
    #[must_use]
    pub fn points(&self) -> &[MultiGearTrajectoryPoint] {
        &self.points
    }

    /// Timestamps at which the vehicle reaches zero velocity to shift gears.
    #[inline]
    #[must_use]
    pub fn cusp_times(&self) -> &[f64] {
        &self.cusp_times
    }

    /// Total duration of the multi-gear maneuver (seconds).
    #[inline]
    #[must_use]
    pub fn total_time(&self) -> f64 {
        self.points.last().map_or(0.0, |p| p.t)
    }

    /// Total traveled arc length across all gear segments (meters).
    #[inline]
    #[must_use]
    pub fn total_length(&self) -> f64 {
        self.points.last().map_or(0.0, |p| p.s)
    }

    /// Maximum absolute lateral acceleration across all segments (m/s^2).
    #[must_use]
    pub fn max_abs_lat_accel(&self) -> f64 {
        self.points
            .iter()
            .map(|p| p.lat_accel.abs())
            .fold(0.0, f64::max)
    }
}

/// A collision-free, curvature-bounded multi-gear plan composed of one or more [`GearSegment`]s
/// connected at zero-velocity cusp poses.
#[derive(Debug, Clone)]
pub struct MultiGearPlan {
    /// Ordered sequence of forward and/or reverse `C^2` cubic B-spline segments.
    pub segments: Vec<GearSegment>,
    /// Intermediate poses where the vehicle stops (`v = 0`) and switches gears.
    pub cusp_poses: Vec<Pose2D>,
    /// Sum of arc lengths across all segments (meters).
    pub total_arc_length: f64,
    /// Weighted planning cost (including reverse multiplier and cusp penalties).
    pub total_cost: f64,
    /// Number of gear transitions (`segments.len().saturating_sub(1)`).
    pub gear_changes: usize,
}

impl MultiGearPlan {
    /// Verifies that every segment of this multi-gear plan is collision-free for `footprint`
    /// evaluated at the true vehicle nose heading (accounting for reversed orientation in reverse
    /// gear).
    #[must_use]
    pub fn is_collision_free(
        &self,
        map: &dyn CollisionMap,
        footprint: &VehicleFootprint,
        samples_per_segment: usize,
    ) -> bool {
        let rev_fp = footprint.reversed();
        for seg in &self.segments {
            let fp = match seg.direction {
                MotionDirection::Forward => footprint,
                MotionDirection::Reverse => &rev_fp,
            };
            if !map.is_spline_footprint_free(&seg.spline, fp, samples_per_segment) {
                return false;
            }
        }
        true
    }

    /// Maximum absolute curvature across all gear segments (1/m).
    #[must_use]
    pub fn max_curvature(&self) -> f64 {
        self.segments
            .iter()
            .map(|s| s.max_curvature)
            .fold(0.0, f64::max)
    }

    /// Generates a dynamically feasible [`MultiGearTrajectory`] that comes to a complete stop
    /// (`signed_speed == 0.0`) at every cusp between gear segments, optionally inserting a
    /// `cusp_dwell_time` (seconds) pause for gear shifting.
    #[must_use]
    pub fn generate_trajectory(
        &self,
        vehicle: &BicycleModel,
        forward_config: &VelocityProfileConfig,
        reverse_max_speed: f64,
        cusp_dwell_time: f64,
    ) -> MultiGearTrajectory {
        let dwell = cusp_dwell_time.max(0.0);
        let rev_v_max = if reverse_max_speed.is_finite() && reverse_max_speed > 0.0 {
            reverse_max_speed.min(forward_config.max_speed)
        } else {
            forward_config.max_speed * 0.5
        };

        let mut points = Vec::new();
        let mut cusp_times = Vec::new();
        let mut t_offset = 0.0;
        let mut s_offset = 0.0;

        for (seg_idx, seg) in self.segments.iter().enumerate() {
            let mut seg_cfg = *forward_config;
            if seg.direction == MotionDirection::Reverse {
                seg_cfg.max_speed = rev_v_max;
            }
            // Enforce exact zero speed at every internal cusp boundary.
            if seg_idx > 0 {
                seg_cfg.start_speed = 0.0;
            }
            if seg_idx + 1 < self.segments.len() {
                seg_cfg.end_speed = 0.0;
            }

            let traj = generate_velocity_profile(&seg.spline, vehicle, &seg_cfg);
            let dir_sign = seg.direction.sign();

            for pt in traj.points() {
                let heading = match seg.direction {
                    MotionDirection::Forward => pt.heading,
                    MotionDirection::Reverse => wrap_angle(pt.heading + PI),
                };
                // For reverse driving: v = -|v|, theta_dot = v * tan(phi) / W = |v| * k_travel
                // => tan(phi) = -W * k_travel => phi = atan(-W * k_travel).
                let steering_angle = match seg.direction {
                    MotionDirection::Forward => pt.steering_angle,
                    MotionDirection::Reverse => vehicle.steering_angle_for_curvature(-pt.curvature),
                };
                points.push(MultiGearTrajectoryPoint {
                    t: t_offset + pt.t,
                    s: s_offset + pt.s,
                    segment_index: seg_idx,
                    direction: seg.direction,
                    position: pt.position,
                    heading,
                    curvature: pt.curvature,
                    steering_angle,
                    signed_speed: dir_sign * pt.speed,
                    lon_accel: pt.lon_accel,
                    lat_accel: pt.lat_accel,
                });
            }

            t_offset += traj.total_time();
            s_offset += traj.total_length();

            if seg_idx + 1 < self.segments.len() {
                cusp_times.push(t_offset);
                if dwell > 0.0 {
                    if let Some(&last) = points.last() {
                        t_offset += dwell;
                        points.push(MultiGearTrajectoryPoint {
                            t: t_offset,
                            signed_speed: 0.0,
                            lon_accel: 0.0,
                            lat_accel: 0.0,
                            ..last
                        });
                    }
                }
            }
        }

        MultiGearTrajectory { points, cusp_times }
    }
}

/// Configuration for [`CuspPlanner`].
#[derive(Debug, Clone)]
pub struct CuspPlannerConfig {
    /// Underlying single-gear bidirectional B-spline RRT configuration.
    pub base: PlannerConfig,
    /// Maximum number of gear-switch cusps permitted (`0`, `1`, or `2`).
    pub max_cusps: usize,
    /// Whether reverse driving is permitted at all.
    pub allow_reverse: bool,
    /// Equivalent arc-length penalty (meters) added per gear change.
    pub cusp_penalty: f64,
    /// Cost multiplier applied to reverse segment lengths (`>= 1.0` prefers forward driving).
    pub reverse_cost_multiplier: f64,
    /// Number of candidate cusp poses tested per gear-switch stage.
    pub cusp_candidates: usize,
    /// Iteration budget per individual single-gear RRT leg during cusp search.
    pub leg_max_iterations: usize,
    /// If `true`, still searches 1-cusp solutions even if a 0-cusp solution exists (useful to
    /// compare shorter reversing maneuvers against long forward detours).
    pub always_search_cusps: bool,
}

impl CuspPlannerConfig {
    /// Creates a default multi-gear planner configuration allowing up to 2 cusps (3-point turns
    /// and reverse parallel parking).
    #[must_use]
    pub fn new(base: PlannerConfig) -> Self {
        let leg_iters = (base.max_iterations / 3).clamp(300, 2_000);
        Self {
            base,
            max_cusps: 2,
            allow_reverse: true,
            cusp_penalty: 4.0,
            reverse_cost_multiplier: 1.2,
            cusp_candidates: 24,
            leg_max_iterations: leg_iters,
            always_search_cusps: false,
        }
    }
}

/// Multi-gear bidirectional B-spline motion planner supporting forward, reverse, and cusp
/// (gear-change) maneuvers for parking bays, dead-end alleys, and 3-point turns.
#[derive(Debug, Clone)]
pub struct CuspPlanner {
    config: CuspPlannerConfig,
}

impl CuspPlanner {
    /// Creates a new multi-gear cusp planner.
    #[must_use]
    pub fn new(config: CuspPlannerConfig) -> Self {
        Self { config }
    }

    /// Plans a collision-free, curvature-bounded [`MultiGearPlan`] from `start` to `goal`.
    ///
    /// # Errors
    /// Returns [`PlanError`] if configuration is invalid, endpoints collide, or no feasible
    /// forward/reverse/cusp maneuver is found.
    pub fn plan(
        &self,
        start: Pose2D,
        goal: Pose2D,
        map: &dyn CollisionMap,
    ) -> Result<MultiGearPlan, PlanError> {
        self.config.base.validate()?;

        let fp = self.config.base.vehicle.footprint();
        if !self.config.base.bounds.contains(start.position())
            || !map.is_pose_footprint_free(start, fp)
        {
            return Err(PlanError::StartInCollision);
        }
        if !self.config.base.bounds.contains(goal.position())
            || !map.is_pose_footprint_free(goal, fp)
        {
            return Err(PlanError::GoalInCollision);
        }

        let mut best: Option<MultiGearPlan> = None;
        let fast_iters = self.config.leg_max_iterations.min(350);

        // 1. Direct 0-cusp Forward attempt (fast budget first when cusps are allowed so
        // dead-end bays do not burn thousands of iterations before trying reverse parking).
        let direct_iters = if self.config.allow_reverse && self.config.max_cusps > 0 {
            fast_iters
        } else {
            self.config.base.max_iterations
        };
        if let Ok(seg) = self.plan_single_leg(
            start,
            goal,
            MotionDirection::Forward,
            direct_iters,
            self.config.base.seed,
            map,
        ) {
            best = Some(self.assemble_plan(vec![seg], Vec::new()));
        }

        // 2. Direct 0-cusp Reverse attempt.
        if self.config.allow_reverse {
            let rev_iters = if best.is_some() || self.config.max_cusps > 0 {
                fast_iters
            } else {
                self.config.base.max_iterations
            };
            if let Ok(seg) = self.plan_single_leg(
                start,
                goal,
                MotionDirection::Reverse,
                rev_iters,
                self.config.base.seed.wrapping_add(101),
                map,
            ) {
                let candidate = self.assemble_plan(vec![seg], Vec::new());
                if best
                    .as_ref()
                    .is_none_or(|b| candidate.total_cost < b.total_cost)
                {
                    best = Some(candidate);
                }
            }
        }

        if !self.config.always_search_cusps {
            if let Some(plan) = best {
                return Ok(plan);
            }
        }
        if !self.config.allow_reverse || self.config.max_cusps == 0 {
            return best.ok_or(PlanError::MaxIterationsReached {
                iterations: self.config.base.max_iterations,
                start_tree_nodes: 0,
                goal_tree_nodes: 0,
            });
        }

        let mut rng = Rng::from_seed(self.config.base.seed.wrapping_add(7_919));
        let candidates = self.generate_cusp_candidates(start, goal, map, &mut rng);

        // 3. 1-cusp (2-gear) search with progressive budgets: fast pass finds natural staging
        // poses in milliseconds; escalate to full `leg_max_iterations` only if needed.
        let budgets: &[usize] = if fast_iters < self.config.leg_max_iterations {
            &[fast_iters, self.config.leg_max_iterations]
        } else {
            &[self.config.leg_max_iterations]
        };
        let sequences_1 = [
            (MotionDirection::Forward, MotionDirection::Reverse),
            (MotionDirection::Reverse, MotionDirection::Forward),
        ];

        for &budget in budgets {
            for (idx, &cusp) in candidates.iter().enumerate() {
                for (s_i, &(dir1, dir2)) in sequences_1.iter().enumerate() {
                    let seed1 = self
                        .config
                        .base
                        .seed
                        .wrapping_add((idx * 17 + s_i * 3 + 1) as u64);
                    let Ok(seg1) = self.plan_single_leg(start, cusp, dir1, budget, seed1, map)
                    else {
                        continue;
                    };
                    let Ok(seg2) = self.plan_single_leg(
                        cusp,
                        goal,
                        dir2,
                        budget,
                        seed1.wrapping_add(997),
                        map,
                    ) else {
                        continue;
                    };
                    let candidate = self.assemble_plan(vec![seg1, seg2], vec![cusp]);
                    if best
                        .as_ref()
                        .is_none_or(|b| candidate.total_cost < b.total_cost)
                    {
                        best = Some(candidate);
                    }
                }
                if best.is_some() && !self.config.always_search_cusps {
                    break;
                }
            }
            if best.is_some() {
                break;
            }
        }

        // 4. 2-cusp (3-gear / 3-point turn) search if still needed and `max_cusps >= 2`.
        if best.is_none() && self.config.max_cusps >= 2 {
            let max_pairs = candidates.len().min(8);
            'outer: for i in 0..max_pairs {
                let c1 = candidates[i];
                let seed1 = self.config.base.seed.wrapping_add((500 + i * 31) as u64);
                let Ok(seg1) = self.plan_single_leg(
                    start,
                    c1,
                    MotionDirection::Forward,
                    fast_iters,
                    seed1,
                    map,
                ) else {
                    continue;
                };
                for (j, &c2) in candidates.iter().enumerate().take(max_pairs) {
                    if i == j || c1.position().distance(c2.position()) < self.config.base.d_min {
                        continue;
                    }
                    let seed2 = seed1.wrapping_add((j * 13 + 7) as u64);
                    let Ok(seg2) = self.plan_single_leg(
                        c1,
                        c2,
                        MotionDirection::Reverse,
                        fast_iters,
                        seed2,
                        map,
                    ) else {
                        continue;
                    };
                    let Ok(seg3) = self.plan_single_leg(
                        c2,
                        goal,
                        MotionDirection::Forward,
                        fast_iters,
                        seed2.wrapping_add(571),
                        map,
                    ) else {
                        continue;
                    };
                    best = Some(self.assemble_plan(vec![seg1, seg2, seg3], vec![c1, c2]));
                    break 'outer;
                }
            }
        }

        // 5. Final fallback: retry direct 0-cusp Forward with full budget if fast budget missed it.
        if best.is_none() && direct_iters < self.config.base.max_iterations {
            if let Ok(seg) = self.plan_single_leg(
                start,
                goal,
                MotionDirection::Forward,
                self.config.base.max_iterations,
                self.config.base.seed,
                map,
            ) {
                best = Some(self.assemble_plan(vec![seg], Vec::new()));
            }
        }

        best.ok_or(PlanError::MaxIterationsReached {
            iterations: self.config.base.max_iterations,
            start_tree_nodes: 0,
            goal_tree_nodes: 0,
        })
    }

    fn plan_single_leg(
        &self,
        start: Pose2D,
        goal: Pose2D,
        direction: MotionDirection,
        max_iterations: usize,
        seed: u64,
        map: &dyn CollisionMap,
    ) -> Result<GearSegment, PlanError> {
        let mut cfg = self.config.base.clone();
        cfg.max_iterations = max_iterations;
        cfg.anytime_iterations = 0;
        cfg.seed = seed;

        let (eff_start, eff_goal) = match direction {
            MotionDirection::Forward => (start, goal),
            MotionDirection::Reverse => {
                cfg.vehicle = cfg
                    .vehicle
                    .with_footprint(cfg.vehicle.footprint().reversed());
                (
                    Pose2D::new(start.x, start.y, wrap_angle(start.theta + PI)),
                    Pose2D::new(goal.x, goal.y, wrap_angle(goal.theta + PI)),
                )
            }
        };

        let result: PlanResult = BSplineRrtPlanner::new(cfg).plan(eff_start, eff_goal, map)?;
        Ok(GearSegment {
            direction,
            waypoints: result.waypoints,
            spline: result.spline,
            arc_length: result.stats.pruned_arc_length,
            max_curvature: result.stats.max_curvature,
        })
    }

    fn assemble_plan(&self, segments: Vec<GearSegment>, cusp_poses: Vec<Pose2D>) -> MultiGearPlan {
        let total_arc_length: f64 = segments.iter().map(|s| s.arc_length).sum();
        let gear_changes = segments.len().saturating_sub(1);
        let weighted_len: f64 = segments
            .iter()
            .map(|s| match s.direction {
                MotionDirection::Forward => s.arc_length,
                MotionDirection::Reverse => s.arc_length * self.config.reverse_cost_multiplier,
            })
            .sum();
        let total_cost = weighted_len + gear_changes as f64 * self.config.cusp_penalty;
        MultiGearPlan {
            segments,
            cusp_poses,
            total_arc_length,
            total_cost,
            gear_changes,
        }
    }

    /// Generates collision-free staging cusp poses combining deterministic geometric staging
    /// poses (pull-past bay-entry poses along the start lane, straight pull-out poses ahead of
    /// the goal, and angled 3-point-turn poses) with uniform workspace samples.
    fn generate_cusp_candidates(
        &self,
        start: Pose2D,
        goal: Pose2D,
        map: &dyn CollisionMap,
        rng: &mut Rng,
    ) -> Vec<Pose2D> {
        let bounds = self.config.base.bounds;
        let fp = self.config.base.vehicle.footprint();
        let r_turn = self.config.base.vehicle.min_turning_radius();
        let step = (1.5 * self.config.base.d_min).max(r_turn);
        let mut out = Vec::with_capacity(self.config.cusp_candidates);

        let mut push_if_valid = |pose: Pose2D| {
            if bounds.contains(pose.position())
                && map.is_pose_footprint_free(pose, fp)
                && !out
                    .iter()
                    .any(|p: &Pose2D| p.position().distance(pose.position()) < 0.5)
            {
                out.push(pose);
            }
        };

        // 1. Pull-past staging poses along the start heading line past the goal's projection
        // (classic reverse bay & parallel-parking staging poses!).
        let start_fwd = start.heading_vec();
        let proj_goal = (goal.position() - start.position()).dot(start_fwd);
        for &offset in &[3.0 * step, 4.5 * step, 2.0 * step, -2.5 * step] {
            let dist = (proj_goal + offset).max(1.5 * step);
            let p = start.position() + start_fwd * dist;
            push_if_valid(Pose2D::new(p.x, p.y, start.theta));
        }

        // 2. Staging poses projected straight out in front of / behind the goal at short, medium,
        // and long offsets (clears deep parking bays).
        let goal_fwd = goal.heading_vec();
        for &mult in &[6.0, 4.0, 2.5, 1.5, -2.5, -4.0] {
            let p = goal.position() + goal_fwd * (mult * step);
            push_if_valid(Pose2D::new(p.x, p.y, goal.theta));
            push_if_valid(Pose2D::new(p.x, p.y, start.theta));
        }

        // 3. Angled 3-point-turn staging poses around start and midpoint.
        let mid = start.position().midpoint(goal.position());
        let start_left = Vec2::new(-start_fwd.y, start_fwd.x);
        for &lat in &[1.2, -1.2, 2.2, -2.2] {
            for &lon in &[1.2, 2.2, -1.2] {
                let p = start.position() + start_fwd * (lon * step) + start_left * (lat * step);
                let ang = wrap_angle(start.theta + lat.signum() * 0.55 * FRAC_PI_2);
                push_if_valid(Pose2D::new(p.x, p.y, ang));
            }
        }
        for &dtheta in &[0.0, FRAC_PI_2, -FRAC_PI_2, PI] {
            push_if_valid(Pose2D::new(mid.x, mid.y, wrap_angle(start.theta + dtheta)));
        }

        // 4. Additional uniform free-space cusp samples up to `cusp_candidates`.
        let mut attempts = 0usize;
        let max_attempts = self.config.cusp_candidates * 12;
        while out.len() < self.config.cusp_candidates && attempts < max_attempts {
            attempts += 1;
            let p = Pose2D::new(
                rng.range_f64(bounds.min_x, bounds.max_x),
                rng.range_f64(bounds.min_y, bounds.max_y),
                rng.range_f64(-PI, PI),
            );
            if map.is_pose_footprint_free(p, fp) {
                out.push(p);
            }
        }

        out.truncate(self.config.cusp_candidates);
        out
    }
}
