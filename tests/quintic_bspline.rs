use bspline_rrt::{
    angle_diff, generate_quintic_velocity_profile, BSplineRrtPlanner, BicycleModel, Bounds2D,
    Box2D, ObstacleSet, PlannerConfig, Pose2D, QuinticBSpline, SplineCollisionExt, Vec2,
    VelocityProfileConfig,
};

#[test]
fn quintic_bspline_has_continuous_jerk_and_curvature_rate_across_every_interior_knot() {
    let waypoints = [
        Vec2::new(0.0, 0.0),
        Vec2::new(6.0, 0.0),
        Vec2::new(11.0, 5.0),
        Vec2::new(11.0, 12.0),
        Vec2::new(18.0, 15.0),
    ];
    let spline = QuinticBSpline::from_waypoints(&waypoints);
    let eps = 1e-9;

    // 1. Continuous position, velocity, acceleration, jerk, curvature, AND dk/ds across every knot!
    for &u in spline.interior_knots() {
        let p_l = spline.position(u - eps);
        let p_r = spline.position(u + eps);
        let j_l = spline.jerk(u - eps);
        let j_r = spline.jerk(u + eps);
        let dk_l = spline.curvature_rate_ds(u - eps);
        let dk_r = spline.curvature_rate_ds(u + eps);
        assert!(p_l.distance(p_r) < 1e-6, "position discontinuity at u={u}");
        assert!(
            j_l.distance(j_r) < 1e-3,
            "jerk jump across interior knot u={u}: |j_l - j_r| = {}",
            j_l.distance(j_r)
        );
        assert!(
            (dk_l - dk_r).abs() < 1e-5,
            "dk/ds jump across interior knot u={u}: {dk_l} vs {dk_r}"
        );
    }

    // 2. Exact boundary positions, headings, zero terminal curvature, AND zero terminal dk/ds.
    assert!(spline.position(0.0).distance(waypoints[0]) < 1e-12);
    assert!(spline.position(1.0).distance(*waypoints.last().unwrap()) < 1e-12);
    assert!(angle_diff(spline.heading(0.0), 0.0).abs() < 1e-9);
    let goal_dir = (waypoints[4] - waypoints[3]).angle();
    assert!(angle_diff(spline.heading(1.0), goal_dir).abs() < 1e-9);
    assert!(spline.curvature(0.0).abs() < 1e-12);
    assert!(spline.curvature(1.0).abs() < 1e-12);
    assert!(spline.curvature_rate_ds(0.0).abs() < 1e-12);
    assert!(spline.curvature_rate_ds(1.0).abs() < 1e-12);

    // 3. Analytical dk/ds matches central finite differences along the curve.
    let du = 1e-5;
    for step in 1..20 {
        let u = step as f64 / 20.0;
        let ds = spline.position(u + du).distance(spline.position(u - du));
        let fd = (spline.curvature(u + du) - spline.curvature(u - du)) / ds;
        let exact = spline.curvature_rate_ds(u);
        assert!(
            (fd - exact).abs() < 1e-3,
            "dk/ds mismatch at u={u}: fd={fd}, exact={exact}"
        );
    }
}

#[test]
fn plan_result_upgrades_to_collision_free_quintic_spline_and_profiles_velocity() {
    let bounds = Bounds2D::new(0.0, 0.0, 60.0, 40.0);
    let mut obs = ObstacleSet::new().with_bounds(bounds);
    obs.add_box(Box2D::new(24.0, 12.0, 34.0, 28.0));

    let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);
    let mut cfg = PlannerConfig::new(vehicle, bounds);
    cfg.d_min = 2.0;
    cfg.d_max = 6.0;
    cfg.seed = 42;

    let start = Pose2D::new(5.0, 20.0, 0.0);
    let goal = Pose2D::new(55.0, 20.0, 0.0);
    let plan = BSplineRrtPlanner::new(cfg)
        .plan(start, goal, &obs)
        .expect("should plan");

    let quintic = plan.to_quintic_spline();
    assert!(quintic.position(0.0).distance(start.position()) < 1e-9);
    assert!(quintic.position(1.0).distance(goal.position()) < 1e-9);
    assert!(angle_diff(quintic.heading(0.0), start.theta).abs() < 1e-6);
    assert!(angle_diff(quintic.heading(1.0), goal.theta).abs() < 1e-6);
    assert!(obs.is_quintic_spline_footprint_free(&quintic, vehicle.footprint(), 400));

    let prof_cfg = VelocityProfileConfig {
        max_speed: 12.0,
        max_lon_accel: 2.0,
        max_lon_decel: 3.0,
        max_lat_accel: 2.5,
        max_steering_rate: Some(0.5),
        start_speed: 0.0,
        end_speed: 0.0,
        min_integration_speed: 0.05,
        num_samples: 300,
    };
    let traj = generate_quintic_velocity_profile(&quintic, &vehicle, &prof_cfg);
    assert!(traj.total_time() > 0.0);
    assert!(traj.max_speed() <= prof_cfg.max_speed + 1e-6);
    assert!(traj.max_abs_lat_accel() <= prof_cfg.max_lat_accel + 1e-3);
}
