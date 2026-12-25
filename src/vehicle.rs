//! Kinematic bicycle vehicle model from Section II-A of Elbanhawi, Simic & Jazar (2015).

use crate::geometry::Pose2D;

/// Front-wheel steered car-like vehicle modeled via the kinematic bicycle model.
///
/// Maximum curvature is given by Equation (1a):
/// `k_max = 1 / rho_min = tan(phi_max) / W`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BicycleModel {
    /// Wheelbase `W` in meters.
    pub wheelbase: f64,
    /// Maximum front-wheel steering angle `phi_max` in radians (`0 < phi_max < pi/2`).
    pub max_steering_angle: f64,
    /// Bounding-circle collision radius in meters.
    ///
    /// Section III-A approximates the vehicle as a circle of diameter `1.5 * W`,
    /// giving a default radius of `0.75 * W`.
    pub collision_radius: f64,
}

impl BicycleModel {
    /// Creates a bicycle model from wheelbase `W` (m) and maximum steering angle `phi_max` (rad),
    /// using the paper's default collision radius `0.75 * W` (diameter `1.5 * W`).
    ///
    /// # Panics
    /// Panics if `wheelbase <= 0` or `max_steering_angle` is outside `(0, pi/2)`.
    #[must_use]
    pub fn new(wheelbase: f64, max_steering_angle: f64) -> Self {
        assert!(
            wheelbase.is_finite() && wheelbase > 0.0,
            "wheelbase must be finite and positive"
        );
        assert!(
            max_steering_angle > 0.0 && max_steering_angle < std::f64::consts::FRAC_PI_2,
            "max_steering_angle must be in (0, pi/2)"
        );
        Self {
            wheelbase,
            max_steering_angle,
            collision_radius: 0.75 * wheelbase,
        }
    }

    /// Creates a bicycle model directly from an explicit upper curvature bound `k_max` (1/m),
    /// wheelbase `W` (m), and collision radius (m).
    ///
    /// Useful when reproducing the paper's experiments (e.g., `k_max = 0.4 m^-1`).
    ///
    /// # Panics
    /// Panics if `k_max <= 0`, `wheelbase <= 0`, `collision_radius < 0`, or any parameter is non-finite.
    #[must_use]
    pub fn from_max_curvature(k_max: f64, wheelbase: f64, collision_radius: f64) -> Self {
        assert!(
            k_max.is_finite() && k_max > 0.0,
            "k_max must be finite and positive"
        );
        assert!(
            wheelbase.is_finite() && wheelbase > 0.0,
            "wheelbase must be finite and positive"
        );
        assert!(
            collision_radius.is_finite() && collision_radius >= 0.0,
            "collision_radius must be finite and non-negative"
        );
        let max_steering_angle = (k_max * wheelbase).atan();
        Self {
            wheelbase,
            max_steering_angle,
            collision_radius,
        }
    }

    /// Overrides the vehicle collision radius (meters).
    ///
    /// # Panics
    /// Panics if `radius < 0.0` or `radius` is not finite.
    #[must_use]
    pub fn with_collision_radius(mut self, radius: f64) -> Self {
        assert!(
            radius.is_finite() && radius >= 0.0,
            "collision_radius must be finite and non-negative"
        );
        self.collision_radius = radius;
        self
    }

    /// Maximum traversable path curvature `k_max = tan(phi_max) / W` (Equation 1a).
    #[inline]
    #[must_use]
    pub fn max_curvature(&self) -> f64 {
        self.max_steering_angle.tan() / self.wheelbase
    }

    /// Minimum turning radius `rho_min = 1 / k_max` (meters).
    #[inline]
    #[must_use]
    pub fn min_turning_radius(&self) -> f64 {
        1.0 / self.max_curvature()
    }

    /// Steering angle `phi = atan(W * k)` corresponding to signed path curvature `k`.
    #[inline]
    #[must_use]
    pub fn steering_angle_for_curvature(&self, curvature: f64) -> f64 {
        (self.wheelbase * curvature).atan()
    }

    /// One discrete Euler step of the kinematic bicycle model (Equation 1b).
    #[inline]
    #[must_use]
    pub fn step(&self, state: Pose2D, speed: f64, steering_angle: f64, dt: f64) -> Pose2D {
        let phi = steering_angle.clamp(-self.max_steering_angle, self.max_steering_angle);
        Pose2D::new(
            state.x + speed * state.theta.cos() * dt,
            state.y + speed * state.theta.sin() * dt,
            state.theta + speed * (phi.tan() / self.wheelbase) * dt,
        )
    }
}

impl Default for BicycleModel {
    /// Default passenger-car-like model with `k_max = 0.4 m^-1`, `W = 2.5 m`, `radius = 1.0 m`.
    fn default() -> Self {
        Self::from_max_curvature(0.4, 2.5, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

    use super::*;

    #[test]
    fn bicycle_model_new_and_derived_properties() {
        let model = BicycleModel::new(2.0, FRAC_PI_4);
        assert!((model.wheelbase - 2.0).abs() < 1e-12);
        assert!((model.max_steering_angle - FRAC_PI_4).abs() < 1e-12);
        assert!((model.collision_radius - 1.5).abs() < 1e-12);
        // tan(pi/4) / 2.0 = 0.5
        assert!((model.max_curvature() - 0.5).abs() < 1e-12);
        assert!((model.min_turning_radius() - 2.0).abs() < 1e-12);

        let updated = model.with_collision_radius(0.8);
        assert!((updated.collision_radius - 0.8).abs() < 1e-12);
    }

    #[test]
    fn from_max_curvature_round_trips() {
        let model = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);
        assert!((model.max_curvature() - 0.4).abs() < 1e-12);
        assert!((model.min_turning_radius() - 2.5).abs() < 1e-12);
        assert!((model.collision_radius - 1.0).abs() < 1e-12);
        assert_eq!(model, BicycleModel::default());
    }

    #[test]
    fn steering_angle_for_curvature_is_exact_inverse() {
        let model = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);
        assert!(model.steering_angle_for_curvature(0.0).abs() < 1e-12);
        assert!(
            (model.steering_angle_for_curvature(model.max_curvature()) - model.max_steering_angle)
                .abs()
                < 1e-12
        );
        assert!(
            (model.steering_angle_for_curvature(-model.max_curvature()) + model.max_steering_angle)
                .abs()
                < 1e-12
        );
    }

    #[test]
    fn step_integrates_and_clamps_steering() {
        let model = BicycleModel::new(2.0, 0.5);
        let start = Pose2D::new(0.0, 0.0, 0.0);

        // Straight ahead.
        let straight = model.step(start, 4.0, 0.0, 0.5);
        assert!((straight.x - 2.0).abs() < 1e-12);
        assert!(straight.y.abs() < 1e-12);
        assert!(straight.theta.abs() < 1e-12);

        // Exceeding +phi_max clamps identically to +phi_max.
        let at_pos_limit = model.step(start, 3.0, model.max_steering_angle, 0.25);
        let over_pos_limit = model.step(start, 3.0, 1.4, 0.25);
        assert_eq!(at_pos_limit, over_pos_limit);
        let expected_dtheta = 3.0 * (model.max_steering_angle.tan() / 2.0) * 0.25;
        assert!((at_pos_limit.theta - expected_dtheta).abs() < 1e-12);

        // Exceeding -phi_max clamps identically to -phi_max.
        let at_neg_limit = model.step(start, 3.0, -model.max_steering_angle, 0.25);
        let over_neg_limit = model.step(start, 3.0, -1.4, 0.25);
        assert_eq!(at_neg_limit, over_neg_limit);
        assert!((at_neg_limit.theta + expected_dtheta).abs() < 1e-12);

        // Wrapping across +/-pi.
        let near_pi = Pose2D::new(0.0, 0.0, PI - 0.05);
        let wrapped = model.step(near_pi, 2.0, 0.5, 0.5);
        assert!(wrapped.theta < 0.0 && wrapped.theta > -PI);
    }

    #[test]
    #[should_panic(expected = "wheelbase")]
    fn rejects_non_positive_wheelbase() {
        let _ = BicycleModel::new(0.0, 0.5);
    }

    #[test]
    #[should_panic(expected = "max_steering_angle")]
    fn rejects_steering_angle_at_half_pi() {
        let _ = BicycleModel::new(2.0, FRAC_PI_2);
    }

    #[test]
    #[should_panic(expected = "k_max")]
    fn rejects_non_positive_k_max() {
        let _ = BicycleModel::from_max_curvature(-0.1, 2.5, 1.0);
    }

    #[test]
    #[should_panic(expected = "collision_radius")]
    fn rejects_negative_collision_radius() {
        let _ = BicycleModel::default().with_collision_radius(-0.1);
    }
}
