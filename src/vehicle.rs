//! Kinematic bicycle vehicle model (Section II-A of Elbanhawi, Simic & Jazar, 2015)
//! and stack-allocated multi-circle / oriented-box vehicle footprint geometry.

#[cfg(all(not(feature = "std"), not(test)))]
use crate::math::FloatExt;

use crate::geometry::{Pose2D, Vec2};

/// Maximum number of body-frame collision disks supported in a stack-allocated
/// [`VehicleFootprint::MultiCircle`].
pub const MAX_FOOTPRINT_CIRCLES: usize = 8;

/// A single collision disk defined in the vehicle's rear-axle body frame
/// (`+x` forward along vehicle heading, `+y` left).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FootprintCircle {
    /// Longitudinal offset from the rear-axle center along vehicle heading (meters).
    pub longitudinal_offset: f64,
    /// Lateral offset from the rear-axle center to vehicle left (meters).
    pub lateral_offset: f64,
    /// Disk radius in meters (`>= 0`).
    pub radius: f64,
}

impl FootprintCircle {
    /// Creates a new body-frame collision disk.
    ///
    /// # Panics
    /// Panics if any coordinate is non-finite or `radius < 0.0`.
    #[must_use]
    pub fn new(longitudinal_offset: f64, lateral_offset: f64, radius: f64) -> Self {
        assert!(
            longitudinal_offset.is_finite() && lateral_offset.is_finite(),
            "footprint offsets must be finite"
        );
        assert!(
            radius.is_finite() && radius >= 0.0,
            "footprint circle radius must be finite and non-negative"
        );
        Self {
            longitudinal_offset,
            lateral_offset,
            radius,
        }
    }

    /// Transforms this disk's center into the global frame for a vehicle at `pose`.
    #[inline]
    #[must_use]
    pub fn world_center(&self, pose: Pose2D) -> Vec2 {
        pose.transform_point(Vec2::new(self.longitudinal_offset, self.lateral_offset))
    }
}

/// Collision footprint geometry of a car-like vehicle referenced to its rear-axle pose.
///
/// The paper (Section III-A) approximates the car as a single bounding circle of diameter
/// `1.5 * W`. [`VehicleFootprint::MultiCircle`] and [`VehicleFootprint::OrientedBox`] model
/// elongated rectangular vehicles accurately so they can navigate tight lanes and parking bays.
/// All variants are stack-allocated (`Copy`) with zero heap allocations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VehicleFootprint {
    /// Single circular footprint centered at the rear axle (paper default).
    SingleCircle {
        /// Disk radius in meters.
        radius: f64,
    },
    /// Union of overlapping body-frame disks (`1..=MAX_FOOTPRINT_CIRCLES`).
    MultiCircle {
        /// Fixed-capacity stack array of body-frame disks.
        circles: [FootprintCircle; MAX_FOOTPRINT_CIRCLES],
        /// Number of active disks in `circles` (`1..=MAX_FOOTPRINT_CIRCLES`).
        count: usize,
    },
    /// Exact oriented rectangular chassis extending from `-rear_overhang` to
    /// `length - rear_overhang` along `+x` and `[-width/2, +width/2]` along `y`.
    OrientedBox {
        /// Overall bumper-to-bumper vehicle length (meters, `> 0`).
        length: f64,
        /// Overall vehicle width (meters, `> 0`).
        width: f64,
        /// Distance from rear bumper to rear-axle center (meters, in `[0, length]`).
        rear_overhang: f64,
    },
}

impl VehicleFootprint {
    /// Creates a single-circle footprint centered at the rear axle.
    ///
    /// # Panics
    /// Panics if `radius < 0.0` or non-finite.
    #[must_use]
    pub fn single_circle(radius: f64) -> Self {
        assert!(
            radius.is_finite() && radius >= 0.0,
            "collision_radius must be finite and non-negative"
        );
        Self::SingleCircle { radius }
    }

    /// Creates a custom multi-circle footprint from `1..=MAX_FOOTPRINT_CIRCLES` body-frame disks.
    ///
    /// # Panics
    /// Panics if `circles` is empty or exceeds [`MAX_FOOTPRINT_CIRCLES`].
    #[must_use]
    pub fn multi_circle(circles: &[FootprintCircle]) -> Self {
        assert!(
            !circles.is_empty() && circles.len() <= MAX_FOOTPRINT_CIRCLES,
            "MultiCircle footprint requires between 1 and {MAX_FOOTPRINT_CIRCLES} disks"
        );
        let mut storage = [FootprintCircle {
            longitudinal_offset: 0.0,
            lateral_offset: 0.0,
            radius: 0.0,
        }; MAX_FOOTPRINT_CIRCLES];
        storage[..circles.len()].copy_from_slice(circles);
        Self::MultiCircle {
            circles: storage,
            count: circles.len(),
        }
    }

    /// Returns the active slice of body-frame disks if this footprint is a
    /// [`VehicleFootprint::MultiCircle`].
    #[inline]
    #[must_use]
    pub fn multi_circles(&self) -> Option<&[FootprintCircle]> {
        match self {
            Self::MultiCircle { circles, count } => Some(&circles[..*count]),
            _ => None,
        }
    }

    /// Covers a rectangular vehicle chassis (`length` x `width`, with `rear_overhang` behind
    /// the rear axle) using `num_circles` evenly spaced minimal-radius overlapping disks along
    /// the longitudinal centerline.
    ///
    /// Each disk covers a sub-segment of length `l_c = length / num_circles`, giving the exact
    /// minimal circumscribing disk radius `r = hypot(l_c / 2, width / 2)`.
    ///
    /// # Panics
    /// Panics if `length <= 0`, `width <= 0`, `rear_overhang` is outside `[0, length]`,
    /// `num_circles` is outside `1..=MAX_FOOTPRINT_CIRCLES`, or any parameter is non-finite.
    #[must_use]
    pub fn from_rectangle(length: f64, width: f64, rear_overhang: f64, num_circles: usize) -> Self {
        assert!(
            length.is_finite() && length > 0.0,
            "vehicle length must be finite and positive"
        );
        assert!(
            width.is_finite() && width > 0.0,
            "vehicle width must be finite and positive"
        );
        assert!(
            rear_overhang.is_finite() && rear_overhang >= 0.0 && rear_overhang <= length,
            "rear_overhang must lie in [0, length]"
        );
        assert!(
            (1..=MAX_FOOTPRINT_CIRCLES).contains(&num_circles),
            "num_circles must be in 1..={MAX_FOOTPRINT_CIRCLES}"
        );

        let slice_len = length / num_circles as f64;
        let radius = (0.5 * slice_len).hypot(0.5 * width);
        let mut storage = [FootprintCircle {
            longitudinal_offset: 0.0,
            lateral_offset: 0.0,
            radius: 0.0,
        }; MAX_FOOTPRINT_CIRCLES];
        for (i, slot) in storage.iter_mut().take(num_circles).enumerate() {
            let x_local = -rear_overhang + (i as f64 + 0.5) * slice_len;
            *slot = FootprintCircle::new(x_local, 0.0, radius);
        }
        Self::MultiCircle {
            circles: storage,
            count: num_circles,
        }
    }

    /// Creates an exact oriented rectangular bounding-box footprint.
    ///
    /// # Panics
    /// Panics if `length <= 0`, `width <= 0`, `rear_overhang` is outside `[0, length]`,
    /// or any parameter is non-finite.
    #[must_use]
    pub fn oriented_box(length: f64, width: f64, rear_overhang: f64) -> Self {
        assert!(
            length.is_finite() && length > 0.0,
            "vehicle length must be finite and positive"
        );
        assert!(
            width.is_finite() && width > 0.0,
            "vehicle width must be finite and positive"
        );
        assert!(
            rear_overhang.is_finite() && rear_overhang >= 0.0 && rear_overhang <= length,
            "rear_overhang must lie in [0, length]"
        );
        Self::OrientedBox {
            length,
            width,
            rear_overhang,
        }
    }

    /// Returns a conservative inner clearance radius (meters) suitable for fast coarse
    /// point-only heuristics such as narrow-passage bridge sampling.
    #[must_use]
    pub fn inner_radius(&self) -> f64 {
        match self {
            Self::SingleCircle { radius } => *radius,
            Self::MultiCircle { circles, count } => circles[..*count]
                .iter()
                .map(|c| c.radius)
                .fold(f64::INFINITY, f64::min),
            Self::OrientedBox { length, width, .. } => 0.5 * length.min(*width),
        }
    }

    /// Returns the outer circumscribing radius around the rear-axle origin (meters).
    #[must_use]
    pub fn max_bounding_radius(&self) -> f64 {
        match self {
            Self::SingleCircle { radius } => *radius,
            Self::MultiCircle { circles, count } => circles[..*count]
                .iter()
                .map(|c| c.longitudinal_offset.hypot(c.lateral_offset) + c.radius)
                .fold(0.0, f64::max),
            Self::OrientedBox {
                length,
                width,
                rear_overhang,
            } => {
                let front = length - rear_overhang;
                let max_x = front.max(*rear_overhang);
                max_x.hypot(0.5 * width)
            }
        }
    }

    /// Returns `Some(radius)` if this footprint is a rotationally symmetric single circle.
    #[inline]
    #[must_use]
    pub fn is_single_circle(&self) -> Option<f64> {
        match *self {
            Self::SingleCircle { radius } => Some(radius),
            _ => None,
        }
    }

    /// Returns the 4 world-space corners `[rear_right, front_right, front_left, rear_left]`
    /// if this footprint is an [`VehicleFootprint::OrientedBox`].
    #[must_use]
    pub fn oriented_box_corners(&self, pose: Pose2D) -> Option<[Vec2; 4]> {
        let Self::OrientedBox {
            length,
            width,
            rear_overhang,
        } = *self
        else {
            return None;
        };
        let x0 = -rear_overhang;
        let x1 = length - rear_overhang;
        let hy = 0.5 * width;
        Some([
            pose.transform_point(Vec2::new(x0, -hy)),
            pose.transform_point(Vec2::new(x1, -hy)),
            pose.transform_point(Vec2::new(x1, hy)),
            pose.transform_point(Vec2::new(x0, hy)),
        ])
    }

    /// Returns a 180-degree rotated copy of this footprint in the body frame so that
    /// evaluating it along a reverse travel heading `theta + pi` places every disk or corner
    /// at the exact same world coordinates as the original footprint at vehicle nose heading `theta`.
    #[must_use]
    pub fn reversed(&self) -> Self {
        match *self {
            Self::SingleCircle { radius } => Self::SingleCircle { radius },
            Self::MultiCircle { mut circles, count } => {
                for c in circles.iter_mut().take(count) {
                    c.longitudinal_offset = -c.longitudinal_offset;
                    c.lateral_offset = -c.lateral_offset;
                }
                Self::MultiCircle { circles, count }
            }
            Self::OrientedBox {
                length,
                width,
                rear_overhang,
            } => Self::OrientedBox {
                length,
                width,
                rear_overhang: length - rear_overhang,
            },
        }
    }
}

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
    /// Scalar collision radius in meters (kept synchronized with [`Self::footprint`] when
    /// using single-circle mode, or set to the footprint's inner radius for multi-circle/OBB).
    ///
    /// Section III-A approximates the vehicle as a circle of diameter `1.5 * W`,
    /// giving a default radius of `0.75 * W`.
    pub collision_radius: f64,
    /// Detailed stack-allocated collision footprint used during planning and spline verification.
    pub footprint: VehicleFootprint,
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
            max_steering_angle > 0.0 && max_steering_angle < core::f64::consts::FRAC_PI_2,
            "max_steering_angle must be in (0, pi/2)"
        );
        let collision_radius = 0.75 * wheelbase;
        Self {
            wheelbase,
            max_steering_angle,
            collision_radius,
            footprint: VehicleFootprint::SingleCircle {
                radius: collision_radius,
            },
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
            footprint: VehicleFootprint::SingleCircle {
                radius: collision_radius,
            },
        }
    }

    /// Overrides the vehicle collision radius (meters) using a single-circle footprint.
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
        self.footprint = VehicleFootprint::SingleCircle { radius };
        self
    }

    /// Configures a multi-circle or oriented-box collision footprint for this vehicle.
    #[must_use]
    pub fn with_footprint(mut self, footprint: VehicleFootprint) -> Self {
        self.collision_radius = footprint.inner_radius();
        self.footprint = footprint;
        self
    }

    /// Returns a reference to the vehicle's collision footprint.
    #[inline]
    #[must_use]
    pub fn footprint(&self) -> &VehicleFootprint {
        &self.footprint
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
    use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

    use super::*;

    #[test]
    fn bicycle_model_new_and_derived_properties() {
        let model = BicycleModel::new(2.0, FRAC_PI_4);
        assert!((model.wheelbase - 2.0).abs() < 1e-12);
        assert!((model.max_steering_angle - FRAC_PI_4).abs() < 1e-12);
        assert!((model.collision_radius - 1.5).abs() < 1e-12);
        assert_eq!(model.footprint.is_single_circle(), Some(1.5));
        assert!((model.max_curvature() - 0.5).abs() < 1e-12);
        assert!((model.min_turning_radius() - 2.0).abs() < 1e-12);

        let updated = model.with_collision_radius(0.8);
        assert!((updated.collision_radius - 0.8).abs() < 1e-12);
        assert_eq!(updated.footprint.is_single_circle(), Some(0.8));
    }

    #[test]
    fn from_rectangle_covers_all_four_chassis_corners() {
        let length = 4.5;
        let width = 1.9;
        let rear_overhang = 0.9;
        let fp = VehicleFootprint::from_rectangle(length, width, rear_overhang, 3);
        let circles = fp.multi_circles().expect("expected MultiCircle");
        assert_eq!(circles.len(), 3);
        let expected_r = (0.75f64).hypot(0.95);
        assert!((circles[0].radius - expected_r).abs() < 1e-12);

        for ix in 0..=20 {
            let x = -rear_overhang + length * (ix as f64 / 20.0);
            for &y in &[-0.5 * width, 0.5 * width] {
                let covered = circles.iter().any(|c| {
                    let dx = x - c.longitudinal_offset;
                    let dy = y - c.lateral_offset;
                    dx.hypot(dy) <= c.radius + 1e-12
                });
                assert!(covered, "chassis point ({x}, {y}) not covered");
            }
        }
    }

    #[test]
    fn oriented_box_corners_transform_correctly() {
        let fp = VehicleFootprint::oriented_box(4.0, 2.0, 1.0);
        let pose = Pose2D::new(10.0, 5.0, FRAC_PI_2);
        let corners = fp.oriented_box_corners(pose).unwrap();
        assert!(corners[0].distance(Vec2::new(11.0, 4.0)) < 1e-12);
        assert!(corners[1].distance(Vec2::new(11.0, 8.0)) < 1e-12);
        assert!(corners[2].distance(Vec2::new(9.0, 8.0)) < 1e-12);
        assert!(corners[3].distance(Vec2::new(9.0, 4.0)) < 1e-12);
        assert!((fp.inner_radius() - 1.0).abs() < 1e-12);
        assert!((fp.max_bounding_radius() - 3.0f64.hypot(1.0)).abs() < 1e-12);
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

        let straight = model.step(start, 4.0, 0.0, 0.5);
        assert!((straight.x - 2.0).abs() < 1e-12);
        assert!(straight.y.abs() < 1e-12);
        assert!(straight.theta.abs() < 1e-12);

        let at_pos_limit = model.step(start, 3.0, model.max_steering_angle, 0.25);
        let over_pos_limit = model.step(start, 3.0, 1.4, 0.25);
        assert_eq!(at_pos_limit, over_pos_limit);
        let expected_dtheta = 3.0 * (model.max_steering_angle.tan() / 2.0) * 0.25;
        assert!((at_pos_limit.theta - expected_dtheta).abs() < 1e-12);

        let at_neg_limit = model.step(start, 3.0, -model.max_steering_angle, 0.25);
        let over_neg_limit = model.step(start, 3.0, -1.4, 0.25);
        assert_eq!(at_neg_limit, over_neg_limit);
        assert!((at_neg_limit.theta + expected_dtheta).abs() < 1e-12);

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

    #[test]
    #[should_panic(expected = "MultiCircle")]
    fn rejects_empty_multi_circle() {
        let _ = VehicleFootprint::multi_circle(&[]);
    }
}
