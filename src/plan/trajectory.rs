//! Longitudinal speed profiler converting a geometric `C^2` [`CubicBSpline`] path
//! into a time-parameterized trajectory respecting lateral acceleration, longitudinal
//! acceleration/deceleration, and optional steering-rate limits.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(all(not(feature = "std"), not(test)))]
use crate::math::FloatExt;

use super::bspline::{CubicBSpline, SplineSample};
use crate::geometry::{angle_diff, wrap_angle, Vec2};
use crate::vehicle::BicycleModel;

/// Dynamic limits for longitudinal velocity profiling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VelocityProfileConfig {
    /// Maximum cruise speed `v_max` (m/s, `> 0`).
    pub max_speed: f64,
    /// Maximum longitudinal acceleration `a_accel` (m/s^2, `> 0`).
    pub max_lon_accel: f64,
    /// Maximum longitudinal deceleration magnitude `a_decel` (m/s^2, `> 0`).
    pub max_lon_decel: f64,
    /// Maximum lateral acceleration `a_lat_max` (m/s^2, `> 0`), enforcing `v^2 |k| <= a_lat_max`.
    pub max_lat_accel: f64,
    /// Optional maximum front-wheel steering rate `phi_dot_max` (rad/s, `> 0`).
    pub max_steering_rate: Option<f64>,
    /// Initial speed at `s = 0` (m/s, clamped to `[0, max_speed]`).
    pub start_speed: f64,
    /// Terminal speed at `s = L` (m/s, clamped to `[0, max_speed]`).
    pub end_speed: f64,
    /// Minimum non-zero integration floor speed (m/s) used only when integrating time from rest.
    pub min_integration_speed: f64,
    /// Number of spline samples used to discretize the speed profile.
    pub num_samples: usize,
}

impl Default for VelocityProfileConfig {
    fn default() -> Self {
        Self {
            max_speed: 10.0,
            max_lon_accel: 2.0,
            max_lon_decel: 3.0,
            max_lat_accel: 2.5,
            max_steering_rate: None,
            start_speed: 0.0,
            end_speed: 0.0,
            min_integration_speed: 0.05,
            num_samples: 250,
        }
    }
}

/// A single time-stamped state along a dynamically profiled [`Trajectory`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrajectoryPoint {
    /// Timestamp `t` (seconds from start).
    pub t: f64,
    /// Cumulative arc length `s` (meters).
    pub s: f64,
    /// Position `(x, y)` (meters).
    pub position: Vec2,
    /// Vehicle heading `theta` (radians).
    pub heading: f64,
    /// Signed geometric curvature `k` (1/m).
    pub curvature: f64,
    /// Equivalent bicycle steering angle `phi = atan(W * k)` (radians).
    pub steering_angle: f64,
    /// Longitudinal speed `v` (m/s).
    pub speed: f64,
    /// Longitudinal acceleration `a_lon` (m/s^2).
    pub lon_accel: f64,
    /// Lateral acceleration `a_lat = v^2 * k` (m/s^2).
    pub lat_accel: f64,
}

/// A time-parameterized trajectory produced by [`generate_velocity_profile`].
#[derive(Debug, Clone)]
pub struct Trajectory {
    points: Vec<TrajectoryPoint>,
}

impl Trajectory {
    /// Returns all trajectory points ordered by time.
    #[inline]
    #[must_use]
    pub fn points(&self) -> &[TrajectoryPoint] {
        &self.points
    }

    /// Total trajectory duration in seconds.
    #[inline]
    #[must_use]
    pub fn total_time(&self) -> f64 {
        self.points.last().map_or(0.0, |p| p.t)
    }

    /// Total path arc length in meters.
    #[inline]
    #[must_use]
    pub fn total_length(&self) -> f64 {
        self.points.last().map_or(0.0, |p| p.s)
    }

    /// Maximum longitudinal speed attained (m/s).
    #[must_use]
    pub fn max_speed(&self) -> f64 {
        self.points.iter().map(|p| p.speed).fold(0.0, f64::max)
    }

    /// Maximum absolute lateral acceleration attained (m/s^2).
    #[must_use]
    pub fn max_abs_lat_accel(&self) -> f64 {
        self.points
            .iter()
            .map(|p| p.lat_accel.abs())
            .fold(0.0, f64::max)
    }

    /// Maximum absolute curvature along the trajectory (1/m).
    #[must_use]
    pub fn max_abs_curvature(&self) -> f64 {
        self.points
            .iter()
            .map(|p| p.curvature.abs())
            .fold(0.0, f64::max)
    }

    /// Interpolates the trajectory state at time `t` (clamped to `[0, total_time]`).
    #[must_use]
    pub fn sample_at_time(&self, t: f64) -> Option<TrajectoryPoint> {
        let first = *self.points.first()?;
        if t <= first.t || self.points.len() == 1 {
            return Some(first);
        }
        let last = *self.points.last()?;
        if t >= last.t {
            return Some(last);
        }
        let idx = self
            .points
            .partition_point(|p| p.t < t)
            .saturating_sub(1)
            .min(self.points.len() - 2);
        let a = self.points[idx];
        let b = self.points[idx + 1];
        let dt = (b.t - a.t).max(1e-12);
        let alpha = ((t - a.t) / dt).clamp(0.0, 1.0);
        let heading = wrap_angle(a.heading + alpha * angle_diff(b.heading, a.heading));
        let speed = a.speed + alpha * (b.speed - a.speed);
        let curvature = a.curvature + alpha * (b.curvature - a.curvature);
        Some(TrajectoryPoint {
            t,
            s: a.s + alpha * (b.s - a.s),
            position: a.position.lerp(b.position, alpha),
            heading,
            curvature,
            steering_angle: a.steering_angle + alpha * (b.steering_angle - a.steering_angle),
            speed,
            lon_accel: a.lon_accel + alpha * (b.lon_accel - a.lon_accel),
            lat_accel: speed * speed * curvature,
        })
    }
}

/// Computes the maximum feasible speed for steering-rate limit `phi_dot_max` at parameter `u`.
#[inline]
fn steering_rate_speed_limit(
    spline: &CubicBSpline,
    wheelbase: f64,
    phi_dot_max: f64,
    u: f64,
    curvature: f64,
) -> f64 {
    let dk_ds = spline.max_abs_curvature_rate_ds(u);
    if dk_ds > 1e-9 {
        let wk = wheelbase * curvature;
        phi_dot_max * (1.0 + wk * wk) / (wheelbase * dk_ds)
    } else {
        f64::INFINITY
    }
}

/// Computes piecewise constant longitudinal acceleration `(v_{i+1}^2 - v_i^2) / (2 * ds)`.
fn longitudinal_accel(samples: &[SplineSample], speeds: &[f64], i: usize) -> f64 {
    let n = samples.len();
    let (a, b) = if i + 1 < n {
        (i, i + 1)
    } else if n >= 2 {
        (n - 2, n - 1)
    } else {
        return 0.0;
    };
    let ds = samples[b].s - samples[a].s;
    if ds > 1e-12 {
        (speeds[b] * speeds[b] - speeds[a] * speeds[a]) / (2.0 * ds)
    } else {
        0.0
    }
}

/// Computes a time-optimal forward–backward longitudinal velocity profile along `spline`.
///
/// At every sample `i`:
/// 1. Curvature lateral-acceleration limit: `v_i <= sqrt(a_lat_max / |k_i|)`
/// 2. Optional steering-rate limit: `v_i <= phi_dot_max * (1 + (W * k_i)^2) / (W * |dk/ds|_i)`
/// 3. Forward acceleration pass: `v_{i+1} <= sqrt(v_i^2 + 2 * a_accel * ds_i)`
/// 4. Backward deceleration pass: `v_i <= sqrt(v_{i+1}^2 + 2 * a_decel * ds_i)`
///
/// # Panics
/// Panics if `max_speed`, `max_lon_accel`, `max_lon_decel`, or `max_lat_accel` is not positive.
#[must_use]
pub fn generate_velocity_profile(
    spline: &CubicBSpline,
    vehicle: &BicycleModel,
    config: &VelocityProfileConfig,
) -> Trajectory {
    assert!(
        config.max_speed.is_finite() && config.max_speed > 0.0,
        "max_speed must be positive"
    );
    assert!(
        config.max_lon_accel.is_finite() && config.max_lon_accel > 0.0,
        "max_lon_accel must be positive"
    );
    assert!(
        config.max_lon_decel.is_finite() && config.max_lon_decel > 0.0,
        "max_lon_decel must be positive"
    );
    assert!(
        config.max_lat_accel.is_finite() && config.max_lat_accel > 0.0,
        "max_lat_accel must be positive"
    );

    let samples = spline.sample(config.num_samples.max(4));
    let n = samples.len();
    let half_du = 0.5 / (n - 1) as f64;
    let interior_knots = spline.interior_knots();

    // 1. Compute static speed upper bound from cruise speed, lateral acceleration, and steering rate.
    let mut v = vec![config.max_speed; n];
    for (i, sample) in samples.iter().enumerate() {
        let k = sample.curvature.abs();
        if k > 1e-9 {
            v[i] = v[i].min((config.max_lat_accel / k).sqrt());
        }
        if let Some(phi_dot_max) = config.max_steering_rate {
            if phi_dot_max.is_finite() && phi_dot_max > 0.0 {
                let w = vehicle.wheelbase;
                let v_steer =
                    steering_rate_speed_limit(spline, w, phi_dot_max, sample.u, sample.curvature);
                v[i] = v[i].min(v_steer);
                // Also enforce exact one-sided limits at any interior knot within this sample's
                // half-step neighborhood so piecewise-constant c'''(u) jumps cannot be stepped over.
                for &u_knot in interior_knots {
                    if (u_knot - sample.u).abs() <= half_du {
                        let k_knot = spline.curvature(u_knot);
                        let v_knot =
                            steering_rate_speed_limit(spline, w, phi_dot_max, u_knot, k_knot);
                        v[i] = v[i].min(v_knot);
                    }
                }
            }
        }
    }

    // Apply start and end boundary speeds and run forward-backward passes.
    finalize_velocity_profile(samples, v, vehicle, config)
}

/// Computes a time-optimal forward–backward longitudinal velocity profile along a `C^4`
/// [`crate::plan::bspline::QuinticBSpline`], enforcing lateral acceleration, longitudinal
/// acceleration/braking, and exact continuous steering-rate limits.
///
/// # Panics
/// Panics if `max_speed`, `max_lon_accel`, `max_lon_decel`, or `max_lat_accel` is not positive.
#[must_use]
pub fn generate_quintic_velocity_profile(
    spline: &crate::plan::bspline::QuinticBSpline,
    vehicle: &BicycleModel,
    config: &VelocityProfileConfig,
) -> Trajectory {
    assert!(
        config.max_speed.is_finite() && config.max_speed > 0.0,
        "max_speed must be positive"
    );
    assert!(
        config.max_lon_accel.is_finite() && config.max_lon_accel > 0.0,
        "max_lon_accel must be positive"
    );
    assert!(
        config.max_lon_decel.is_finite() && config.max_lon_decel > 0.0,
        "max_lon_decel must be positive"
    );
    assert!(
        config.max_lat_accel.is_finite() && config.max_lat_accel > 0.0,
        "max_lat_accel must be positive"
    );

    let samples = spline.sample(config.num_samples.max(4));
    let n = samples.len();
    let mut v = vec![config.max_speed; n];

    for (i, sample) in samples.iter().enumerate() {
        let k = sample.curvature.abs();
        if k > 1e-9 {
            v[i] = v[i].min((config.max_lat_accel / k).sqrt());
        }
        if let Some(phi_dot_max) = config.max_steering_rate {
            if phi_dot_max.is_finite() && phi_dot_max > 0.0 {
                let dk_ds = spline.curvature_rate_ds(sample.u).abs();
                if dk_ds > 1e-9 {
                    let w = vehicle.wheelbase;
                    let wk = w * sample.curvature;
                    let v_steer = phi_dot_max * (1.0 + wk * wk) / (w * dk_ds);
                    v[i] = v[i].min(v_steer);
                }
            }
        }
    }

    finalize_velocity_profile(samples, v, vehicle, config)
}

fn finalize_velocity_profile(
    samples: Vec<SplineSample>,
    mut v: Vec<f64>,
    vehicle: &BicycleModel,
    config: &VelocityProfileConfig,
) -> Trajectory {
    let n = samples.len();

    // Apply start and end boundary speeds.
    v[0] = v[0].min(config.start_speed.clamp(0.0, config.max_speed));
    v[n - 1] = v[n - 1].min(config.end_speed.clamp(0.0, config.max_speed));

    // 2. Forward acceleration pass.
    for i in 0..n - 1 {
        let ds = (samples[i + 1].s - samples[i].s).max(0.0);
        let v_next_max = (v[i] * v[i] + 2.0 * config.max_lon_accel * ds).sqrt();
        v[i + 1] = v[i + 1].min(v_next_max);
    }

    // 3. Backward braking pass.
    for i in (0..n - 1).rev() {
        let ds = (samples[i + 1].s - samples[i].s).max(0.0);
        let v_prev_max = (v[i + 1] * v[i + 1] + 2.0 * config.max_lon_decel * ds).sqrt();
        v[i] = v[i].min(v_prev_max);
    }

    // 4. Integrate timestamps and compute accelerations.
    let mut times = vec![0.0; n];
    for i in 0..n - 1 {
        let ds = (samples[i + 1].s - samples[i].s).max(0.0);
        if ds > 0.0 {
            let raw_v_avg = 0.5 * (v[i] + v[i + 1]);
            let v_avg = if raw_v_avg > 1e-9 {
                raw_v_avg
            } else {
                config.min_integration_speed.max(1e-9)
            };
            times[i + 1] = times[i] + ds / v_avg;
        } else {
            times[i + 1] = times[i];
        }
    }

    let points = samples
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let speed = v[i];
            TrajectoryPoint {
                t: times[i],
                s: s.s,
                position: s.position,
                heading: s.heading,
                curvature: s.curvature,
                steering_angle: vehicle.steering_angle_for_curvature(s.curvature),
                speed,
                lon_accel: longitudinal_accel(&samples, &v, i),
                lat_accel: speed * speed * s.curvature,
            }
        })
        .collect();

    Trajectory { points }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn straight_line_reaches_max_speed_with_zero_lateral_accel() {
        let spline = CubicBSpline::from_waypoints(&[Vec2::new(0.0, 0.0), Vec2::new(100.0, 0.0)]);
        let vehicle = BicycleModel::default();
        let cfg = VelocityProfileConfig {
            max_speed: 10.0,
            max_lon_accel: 2.0,
            max_lon_decel: 2.5,
            max_lat_accel: 2.0,
            max_steering_rate: Some(0.5),
            start_speed: 0.0,
            end_speed: 0.0,
            min_integration_speed: 0.05,
            num_samples: 200,
        };

        let traj = generate_velocity_profile(&spline, &vehicle, &cfg);
        assert!((traj.total_length() - 100.0).abs() < 1e-6);
        assert!((traj.max_speed() - 10.0).abs() < 1e-6);
        assert!(traj.max_abs_lat_accel() < 1e-10);
        assert!(traj.max_abs_curvature() < 1e-10);
        assert!(traj.points().iter().all(|p| p.steering_angle.abs() < 1e-10));
    }

    #[test]
    fn non_zero_start_and_end_speeds_and_short_path_triangular_profile() {
        let vehicle = BicycleModel::default();

        // Long straight line: exact non-zero start and end speeds preserved, cruise at max_speed.
        let long_line = CubicBSpline::from_waypoints(&[Vec2::new(0.0, 0.0), Vec2::new(80.0, 0.0)]);
        let cfg = VelocityProfileConfig {
            max_speed: 12.0,
            max_lon_accel: 2.0,
            max_lon_decel: 3.0,
            max_lat_accel: 2.5,
            max_steering_rate: None,
            start_speed: 4.0,
            end_speed: 6.0,
            min_integration_speed: 0.05,
            num_samples: 160,
        };
        let traj = generate_velocity_profile(&long_line, &vehicle, &cfg);
        assert!((traj.points().first().unwrap().speed - 4.0).abs() < 1e-9);
        assert!((traj.points().last().unwrap().speed - 6.0).abs() < 1e-9);
        assert!((traj.max_speed() - 12.0).abs() < 1e-6);

        // Very short straight path (4 m) from rest to rest: cannot reach max_speed = 15.0.
        let short_line = CubicBSpline::from_waypoints(&[Vec2::new(0.0, 0.0), Vec2::new(4.0, 0.0)]);
        let short_cfg = VelocityProfileConfig {
            max_speed: 15.0,
            max_lon_accel: 2.0,
            max_lon_decel: 2.0,
            start_speed: 0.0,
            end_speed: 0.0,
            num_samples: 100,
            ..VelocityProfileConfig::default()
        };
        let short_traj = generate_velocity_profile(&short_line, &vehicle, &short_cfg);
        // Peak speed for symmetric triangular profile over L=4, a=2 is sqrt(2*a*(L/2)) = sqrt(8) ~= 2.828.
        let theoretical_peak = (2.0 * 2.0 * 2.0f64).sqrt();
        assert!(short_traj.max_speed() < short_cfg.max_speed);
        assert!(
            (short_traj.max_speed() - theoretical_peak).abs() < 0.05,
            "Short triangular peak mismatch: got {}, expected ~{theoretical_peak}",
            short_traj.max_speed()
        );

        // Start speed exceeding stopping distance gets pulled down by backward braking pass.
        let brake_cfg = VelocityProfileConfig {
            max_speed: 20.0,
            max_lon_accel: 2.0,
            max_lon_decel: 2.0,
            start_speed: 15.0,
            end_speed: 0.0,
            num_samples: 100,
            ..VelocityProfileConfig::default()
        };
        let brake_traj = generate_velocity_profile(&short_line, &vehicle, &brake_cfg);
        let max_stoppable = (2.0 * 2.0 * 4.0f64).sqrt(); // 4.0 m/s
        assert!(
            (brake_traj.points()[0].speed - max_stoppable).abs() < 0.05,
            "Expected start speed capped to stoppable speed ~{max_stoppable}, got {}",
            brake_traj.points()[0].speed
        );
    }

    #[test]
    fn steering_rate_constraint_caps_speed_on_sharp_transition() {
        // S-curve with rapid curvature sign reversal (high |dk/ds|).
        let s_curve = CubicBSpline::from_waypoints(&[
            Vec2::new(0.0, 0.0),
            Vec2::new(4.0, 0.0),
            Vec2::new(6.0, 3.0),
            Vec2::new(8.0, 0.0),
            Vec2::new(12.0, 0.0),
        ]);
        let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);

        let base_cfg = VelocityProfileConfig {
            max_speed: 12.0,
            max_lon_accel: 4.0,
            max_lon_decel: 4.0,
            max_lat_accel: 10.0, // Loose lateral accel so steering rate is the binding limit.
            max_steering_rate: None,
            start_speed: 12.0,
            end_speed: 12.0,
            min_integration_speed: 0.05,
            num_samples: 250,
        };
        let mut steer_cfg = base_cfg;
        steer_cfg.max_steering_rate = Some(0.25);

        let unconstrained = generate_velocity_profile(&s_curve, &vehicle, &base_cfg);
        let constrained = generate_velocity_profile(&s_curve, &vehicle, &steer_cfg);

        // Minimum speed through the S-curve must drop significantly and total time must increase.
        let min_v_unconstrained = unconstrained
            .points()
            .iter()
            .map(|p| p.speed)
            .fold(f64::INFINITY, f64::min);
        let min_v_constrained = constrained
            .points()
            .iter()
            .map(|p| p.speed)
            .fold(f64::INFINITY, f64::min);

        assert!(
            min_v_constrained < min_v_unconstrained * 0.7,
            "Steering rate should visibly cap speed: constrained={min_v_constrained}, unconstrained={min_v_unconstrained}"
        );
        assert!(constrained.total_time() > unconstrained.total_time() * 1.1);
    }

    #[test]
    fn sample_at_time_clamping_and_interpolation() {
        let spline = CubicBSpline::from_waypoints(&[
            Vec2::new(0.0, 0.0),
            Vec2::new(10.0, 0.0),
            Vec2::new(15.0, 8.0),
        ]);
        let vehicle = BicycleModel::default();
        let traj = generate_velocity_profile(&spline, &vehicle, &VelocityProfileConfig::default());
        let total_t = traj.total_time();
        assert!(total_t > 0.0);

        // Out-of-range clamping: t < 0 returns first point, t > total_time returns last point.
        assert_eq!(traj.sample_at_time(-5.0).unwrap(), traj.points()[0]);
        assert_eq!(traj.sample_at_time(0.0).unwrap(), traj.points()[0]);
        assert_eq!(
            traj.sample_at_time(total_t).unwrap(),
            *traj.points().last().unwrap()
        );
        assert_eq!(
            traj.sample_at_time(total_t + 100.0).unwrap(),
            *traj.points().last().unwrap()
        );

        // Interior samples have monotonic s and finite lat_accel = v^2 * k.
        let mut prev_s = 0.0;
        for step in 1..20 {
            let t = total_t * (step as f64 / 20.0);
            let p = traj.sample_at_time(t).unwrap();
            assert!((p.t - t).abs() < 1e-12);
            assert!(p.s >= prev_s - 1e-12);
            assert!((p.lat_accel - p.speed * p.speed * p.curvature).abs() < 1e-10);
            prev_s = p.s;
        }
    }

    #[test]
    #[should_panic(expected = "max_speed must be positive")]
    fn rejects_non_positive_max_speed() {
        let spline = CubicBSpline::from_waypoints(&[Vec2::new(0.0, 0.0), Vec2::new(5.0, 0.0)]);
        let cfg = VelocityProfileConfig {
            max_speed: 0.0,
            ..VelocityProfileConfig::default()
        };
        let _ = generate_velocity_profile(&spline, &BicycleModel::default(), &cfg);
    }

    #[test]
    #[should_panic(expected = "max_lat_accel must be positive")]
    fn rejects_non_positive_max_lat_accel() {
        let spline = CubicBSpline::from_waypoints(&[Vec2::new(0.0, 0.0), Vec2::new(5.0, 0.0)]);
        let cfg = VelocityProfileConfig {
            max_lat_accel: -1.0,
            ..VelocityProfileConfig::default()
        };
        let _ = generate_velocity_profile(&spline, &BicycleModel::default(), &cfg);
    }

    #[test]
    fn steering_rate_bound_strictly_respected_at_interior_knots() {
        // Regression test: centered finite differences previously underestimated |dk/ds| across
        // C^2 knot jumps by up to 38%, violating phi_dot_max at interior knots.
        let paths = [
            vec![
                Vec2::new(0.0, 0.0),
                Vec2::new(4.0, 0.0),
                Vec2::new(6.0, 3.0),
                Vec2::new(8.0, 0.0),
                Vec2::new(12.0, 0.0),
            ],
            vec![
                Vec2::new(0.0, 0.0),
                Vec2::new(5.0, 0.0),
                Vec2::new(9.0, 4.0),
                Vec2::new(9.0, 10.0),
                Vec2::new(15.0, 12.0),
            ],
        ];
        let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);
        let phi_dot_max = 0.25;
        let cfg = VelocityProfileConfig {
            max_speed: 12.0,
            max_lon_accel: 4.0,
            max_lon_decel: 4.0,
            max_lat_accel: 10.0,
            max_steering_rate: Some(phi_dot_max),
            start_speed: 12.0,
            end_speed: 12.0,
            min_integration_speed: 0.05,
            num_samples: 250,
        };

        for wps in &paths {
            let spline = CubicBSpline::from_waypoints(wps);
            let traj = generate_velocity_profile(&spline, &vehicle, &cfg);
            let n = traj.points().len();
            for (i, pt) in traj.points().iter().enumerate() {
                let u = i as f64 / (n - 1) as f64;
                let dk_ds = spline.max_abs_curvature_rate_ds(u);
                let wk = vehicle.wheelbase * pt.curvature;
                let phi_dot = (vehicle.wheelbase / (1.0 + wk * wk)) * dk_ds * pt.speed;
                assert!(
                    phi_dot <= phi_dot_max + 1e-9,
                    "Steering rate violated at i={i}, u={u}: {phi_dot} > {phi_dot_max}"
                );
            }
        }
    }

    #[test]
    fn dense_sampling_from_rest_converges_to_exact_time_and_matches_lon_accel() {
        // Regression test: min_integration_speed previously clamped non-zero v_avg near rest at
        // dense sampling, introducing a ~25 ms bias in total_time and breaking dv/dt == lon_accel.
        let line = CubicBSpline::from_waypoints(&[Vec2::new(0.0, 0.0), Vec2::new(4.0, 0.0)]);
        let cfg = VelocityProfileConfig {
            max_speed: 15.0,
            max_lon_accel: 2.0,
            max_lon_decel: 2.0,
            max_lat_accel: 2.5,
            max_steering_rate: None,
            start_speed: 0.0,
            end_speed: 0.0,
            min_integration_speed: 0.05,
            num_samples: 5_000,
        };
        let traj = generate_velocity_profile(&line, &BicycleModel::default(), &cfg);
        let exact_time = 2.0 * 2.0f64.sqrt();
        assert!(
            (traj.total_time() - exact_time).abs() < 1e-5,
            "Expected exact triangular time {exact_time}, got {}",
            traj.total_time()
        );

        let pts = traj.points();
        for i in 0..(pts.len() - 1) {
            let dt = pts[i + 1].t - pts[i].t;
            let dv_dt = (pts[i + 1].speed - pts[i].speed) / dt;
            assert!(
                (dv_dt - pts[i].lon_accel).abs() < 1e-6,
                "Inconsistent dv/dt={dv_dt} vs lon_accel={} at i={i}",
                pts[i].lon_accel
            );
            assert!(pts[i].lon_accel <= cfg.max_lon_accel + 1e-6);
            assert!(-pts[i].lon_accel <= cfg.max_lon_decel + 1e-6);
        }
    }
}
