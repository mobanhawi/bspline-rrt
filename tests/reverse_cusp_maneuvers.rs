use std::f64::consts::FRAC_PI_2;

use bspline_rrt::{
    angle_diff, BicycleModel, Bounds2D, Box2D, CuspPlanner, CuspPlannerConfig, MotionDirection,
    ObstacleSet, PlannerConfig, Pose2D, VehicleFootprint, VelocityProfileConfig,
};

#[test]
fn reverse_parking_into_dead_end_bay_uses_forward_then_reverse_cusp_maneuver() {
    // Driving lane along y in [14, 28], with a vertical parking bay opening on the south side
    // at x in [17, 23], y in [2, 14] (dead-end back wall at y = 2).
    // Goal pose sits deep inside the bay facing NORTH (outward, +pi/2), so the car MUST
    // drive forward past the bay and then REVERSE into the bay!
    let bounds = Bounds2D::new(0.0, 0.0, 42.0, 30.0);
    let mut obs = ObstacleSet::new().with_bounds(bounds);
    // Left wall of parking bay.
    obs.add_box(Box2D::new(0.0, 0.0, 17.0, 14.0));
    // Right wall of parking bay.
    obs.add_box(Box2D::new(23.0, 0.0, 42.0, 14.0));

    let fp = VehicleFootprint::from_rectangle(4.2, 1.8, 0.8, 3);
    let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0).with_footprint(fp);

    let mut base = PlannerConfig::new(vehicle, bounds);
    base.d_min = 1.5;
    base.d_max = 4.5;
    base.max_iterations = 2_000;
    base.seed = 13;

    let mut cusp_cfg = CuspPlannerConfig::new(base);
    cusp_cfg.max_cusps = 1;
    cusp_cfg.leg_max_iterations = 2_000;

    let start = Pose2D::new(6.0, 21.0, 0.0);
    let goal = Pose2D::new(20.0, 6.0, FRAC_PI_2);

    let plan = CuspPlanner::new(cusp_cfg)
        .plan(start, goal, &obs)
        .expect("should find a multi-gear reverse bay parking plan");

    assert!(
        plan.segments
            .iter()
            .any(|s| s.direction == MotionDirection::Reverse),
        "backing into a dead-end bay facing outward must include a reverse segment"
    );
    assert!(plan.is_collision_free(&obs, vehicle.footprint(), 300));
    assert!(plan.max_curvature() <= vehicle.max_curvature() + 2e-3);

    // Exact start and goal vehicle nose poses.
    let first_pose = plan.segments.first().unwrap().vehicle_pose(0.0);
    let last_pose = plan.segments.last().unwrap().vehicle_pose(1.0);
    assert!(first_pose.position().distance(start.position()) < 1e-6);
    assert!(angle_diff(first_pose.theta, start.theta).abs() < 1e-3);
    assert!(last_pose.position().distance(goal.position()) < 1e-6);
    assert!(angle_diff(last_pose.theta, goal.theta).abs() < 1e-3);

    // Profile the multi-gear trajectory and verify zero speed at every cusp + signed speeds.
    let prof_cfg = VelocityProfileConfig {
        max_speed: 6.0,
        max_lon_accel: 1.5,
        max_lon_decel: 2.5,
        max_lat_accel: 2.0,
        max_steering_rate: Some(0.6),
        start_speed: 0.0,
        end_speed: 0.0,
        min_integration_speed: 0.05,
        num_samples: 150,
    };
    let traj = plan.generate_trajectory(&vehicle, &prof_cfg, 2.5, 0.5);
    assert!(traj.total_time() > 0.0);
    assert_eq!(traj.cusp_times().len(), plan.gear_changes);
    assert!(traj.max_abs_lat_accel() <= prof_cfg.max_lat_accel + 1e-2);

    for w in traj.points().windows(2) {
        assert!(w[1].t >= w[0].t, "timestamps must be non-decreasing");
    }
    for pt in traj.points() {
        match pt.direction {
            MotionDirection::Forward => assert!(pt.signed_speed >= -1e-9),
            MotionDirection::Reverse => assert!(pt.signed_speed <= 1e-9),
        }
    }
    // Check that every gear transition point has speed == 0.
    for w in traj.points().windows(2) {
        if w[0].segment_index != w[1].segment_index {
            assert!(
                w[0].signed_speed.abs() < 1e-6 && w[1].signed_speed.abs() < 1e-6,
                "speed must be zero across gear transition: {} -> {}",
                w[0].signed_speed,
                w[1].signed_speed
            );
        }
    }
}

#[test]
fn direct_reverse_maneuver_works_without_cusps() {
    let bounds = Bounds2D::new(0.0, 0.0, 40.0, 20.0);
    let obs = ObstacleSet::new().with_bounds(bounds);
    let fp = VehicleFootprint::from_rectangle(4.0, 1.8, 0.8, 3);
    let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0).with_footprint(fp);

    let mut base = PlannerConfig::new(vehicle, bounds);
    base.d_min = 1.5;
    base.d_max = 4.5;
    base.seed = 7;

    let mut cfg = CuspPlannerConfig::new(base);
    cfg.max_cusps = 0;

    // Goal is directly behind the car with identical heading: pure reverse is shortest.
    let start = Pose2D::new(30.0, 10.0, 0.0);
    let goal = Pose2D::new(10.0, 10.0, 0.0);

    let plan = CuspPlanner::new(cfg)
        .plan(start, goal, &obs)
        .expect("direct reverse should succeed");
    assert_eq!(plan.gear_changes, 0);
    assert_eq!(plan.segments[0].direction, MotionDirection::Reverse);
    assert!(plan.is_collision_free(&obs, vehicle.footprint(), 200));
    assert!(plan.total_arc_length < 22.0);
}
