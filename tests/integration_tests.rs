use std::f64::consts::{FRAC_PI_2, PI};

use bspline_rrt::{
    angle_diff, curvature_eq6, curvature_uniform_span1, generate_velocity_profile, peak_curvature,
    solve_min_interior_angle, BSplineRrtPlanner, BicycleModel, Bounds2D, Box2D, Circle2D,
    CollisionMap, CompositeMap, CubicBSpline, CurvatureBoundMode, KdTree2D, ObstacleSet,
    OccupancyGrid2D, PlanError, PlannerConfig, Polygon2D, Pose2D, Rng, SplineCollisionExt, Vec2,
    VelocityProfileConfig,
};

#[test]
fn eq6_matches_clamped_5pt_bspline() {
    let cases = [
        (5.0, 1.0, 90.0f64.to_radians()),
        (5.0, 1.5, 120.0f64.to_radians()),
        (3.2, 0.7, 75.0f64.to_radians()),
        (8.0, 2.2, 145.0f64.to_radians()),
    ];
    for (l, r, alpha) in cases {
        let p4 = Vec2::new(-r * l * alpha.cos(), r * l * alpha.sin());
        let waypoints = [Vec2::new(-l, 0.0), Vec2::new(0.0, 0.0), p4];
        let spline = CubicBSpline::from_waypoints(&waypoints);
        for step in 1..20 {
            let u = step as f64 / 20.0;
            let k_spline = spline.curvature(u).abs();
            let k_eq6 = curvature_eq6(l, r, alpha, u);
            assert!(
                (k_spline - k_eq6).abs() < 1e-6,
                "Mismatch at L={l}, r={r}, alpha={alpha}, u={u}: spline={k_spline}, eq6={k_eq6}"
            );
        }
    }
}

#[test]
fn uniform_span1_matches_global_interior_spline() {
    // 5 waypoints (9 control points) so middle corner at (0,0) is purely interior uniform.
    let l = 5.0;
    let r = 1.6;
    let alpha = 110.0f64.to_radians();
    let p_after = Vec2::new(-r * l * alpha.cos(), r * l * alpha.sin());
    let waypoints = [
        Vec2::new(-2.0 * l, 0.0),
        Vec2::new(-l, 0.0),
        Vec2::new(0.0, 0.0),
        p_after,
        p_after * 2.0,
    ];
    let spline = CubicBSpline::from_waypoints(&waypoints);
    // Clamped knots for n = 9, p = 3 have 6 spans: [0, 1/6, 2/6, 3/6, 4/6, 5/6, 1].
    // Spans 2 and 3 ([2/6, 3/6] and [3/6, 4/6]) are the uniform interior spans of corner (0, 0).
    for step in 1..10 {
        let t = step as f64 / 10.0;
        let u1 = (2.0 + t) / 6.0;
        let u2 = (3.0 + t) / 6.0;
        let k1_spline = spline.curvature(u1).abs();
        let k1_cf = curvature_uniform_span1(l, r, alpha, t);
        assert!(
            (k1_spline - k1_cf).abs() < 1e-6,
            "Span1 mismatch at t={t}: spline={k1_spline}, cf={k1_cf}"
        );

        let k2_spline = spline.curvature(u2).abs();
        let k2_cf = curvature_uniform_span1(r * l, 1.0 / r, alpha, 1.0 - t);
        assert!(
            (k2_spline - k2_cf).abs() < 1e-6,
            "Span2 mismatch at t={t}: spline={k2_spline}, cf={k2_cf}"
        );
    }
}

#[test]
fn solve_min_interior_angle_is_tight_and_feasible() {
    for mode in [
        CurvatureBoundMode::PaperEq6,
        CurvatureBoundMode::StrictGlobal,
    ] {
        for &(l, r, k_max) in &[(4.0, 1.0, 0.4), (3.0, 1.8, 0.25), (6.0, 0.6, 0.5)] {
            let alpha_min = solve_min_interior_angle(l, r, k_max, mode);
            let k_at_min = peak_curvature(l, r, alpha_min, mode);
            assert!(
                k_at_min <= k_max + 1e-6,
                "alpha_min must be feasible: mode={mode:?}, k={k_at_min} > {k_max}"
            );
            if alpha_min > 1e-3 && alpha_min < PI - 1e-3 {
                let k_tighter = peak_curvature(l, r, alpha_min - 1e-3, mode);
                assert!(
                    k_tighter > k_max - 1e-5,
                    "alpha_min should be tight: mode={mode:?}, k(alpha_min-1e-3)={k_tighter} <= {k_max}"
                );
            }
        }
    }
}

#[test]
fn cubic_bspline_is_c2_continuous() {
    let waypoints = [
        Vec2::new(0.0, 0.0),
        Vec2::new(5.0, 0.0),
        Vec2::new(9.0, 4.0),
        Vec2::new(9.0, 10.0),
        Vec2::new(15.0, 12.0),
    ];
    let spline = CubicBSpline::from_waypoints(&waypoints);
    let knots = spline.knots();
    // Check C0, C1, C2 continuity across every interior knot.
    let eps = 1e-6;
    for &u in &knots[4..knots.len() - 4] {
        let p_l = spline.position(u - eps);
        let p_r = spline.position(u + eps);
        let v_l = spline.velocity(u - eps);
        let v_r = spline.velocity(u + eps);
        let a_l = spline.acceleration(u - eps);
        let a_r = spline.acceleration(u + eps);
        assert!(
            p_l.distance(p_r) < 1e-3,
            "Position discontinuity at knot {u}"
        );
        assert!(
            v_l.distance(v_r) < 1e-2,
            "Velocity discontinuity at knot {u}"
        );
        assert!(
            a_l.distance(a_r) < 1e-1,
            "Acceleration discontinuity at knot {u}"
        );
    }
}

#[test]
fn kdtree_matches_brute_force_exact() {
    let mut rng = Rng::from_seed(12345);
    let mut tree = KdTree2D::new();
    let mut poses = Vec::new();
    for i in 0..350 {
        let p = Pose2D::new(
            rng.range_f64(-50.0, 50.0),
            rng.range_f64(-50.0, 50.0),
            rng.range_f64(-PI, PI),
        );
        tree.insert(p.position(), p.theta, i);
        poses.push(p);
    }

    for _ in 0..80 {
        let q = Pose2D::new(
            rng.range_f64(-60.0, 60.0),
            rng.range_f64(-60.0, 60.0),
            rng.range_f64(-PI, PI),
        );
        for wrap in [true, false] {
            let (kd_id, kd_cost) = tree.nearest_pose(q, 1.5, wrap).unwrap();
            let (bf_id, bf_cost) = poses
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let dt = if wrap {
                        angle_diff(q.theta, p.theta).abs()
                    } else {
                        (q.theta - p.theta).abs()
                    };
                    (i, p.position().distance(q.position()) + 1.5 * dt)
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            assert_eq!(kd_id, bf_id);
            assert!((kd_cost - bf_cost).abs() < 1e-10);
        }

        let knn = tree.k_nearest_euclidean(q.position(), 7);
        let mut bf_knn: Vec<(usize, f64)> = poses
            .iter()
            .enumerate()
            .map(|(i, p)| (i, p.position().distance(q.position())))
            .collect();
        bf_knn.sort_by(|a, b| a.1.total_cmp(&b.1));
        bf_knn.truncate(7);
        assert_eq!(knn.len(), bf_knn.len());
        for (a, b) in knn.iter().zip(bf_knn.iter()) {
            assert_eq!(a.0, b.0);
            assert!((a.1 - b.1).abs() < 1e-10);
        }
    }
}

#[test]
fn collision_backends_polygon_box_circle_and_occupancy_grid() {
    // Non-convex L-shaped polygon.
    let l_poly = Polygon2D::new(vec![
        Vec2::new(10.0, 10.0),
        Vec2::new(20.0, 10.0),
        Vec2::new(20.0, 14.0),
        Vec2::new(14.0, 14.0),
        Vec2::new(14.0, 20.0),
        Vec2::new(10.0, 20.0),
    ]);
    assert!(l_poly.contains_point(Vec2::new(12.0, 12.0)));
    assert!(l_poly.contains_point(Vec2::new(12.0, 18.0)));
    assert!(!l_poly.contains_point(Vec2::new(17.0, 17.0))); // concave notch is outside

    let mut obs = ObstacleSet::new().with_bounds(Bounds2D::new(0.0, 0.0, 40.0, 40.0));
    obs.add_polygon(l_poly);
    obs.add_box(Box2D::new(25.0, 25.0, 30.0, 30.0));
    obs.add_circle(Circle2D::new(Vec2::new(5.0, 30.0), 2.0));

    assert!(!obs.is_point_free(Vec2::new(12.0, 12.0), 0.5));
    assert!(obs.is_point_free(Vec2::new(17.5, 17.5), 1.0));
    assert!(!obs.is_point_free(Vec2::new(14.5, 17.5), 1.0)); // within inflation of vertical arm
    assert!(!obs.is_segment_free(Vec2::new(22.0, 27.5), Vec2::new(33.0, 27.5), 0.5));
    assert!(obs.is_segment_free(Vec2::new(2.0, 2.0), Vec2::new(38.0, 2.0), 0.5));

    // Occupancy grid from ASCII map with precomputed inflation.
    let ascii = "\
        ..........
        ....##....
        ....##....
        ..........
        ..........
    ";
    let grid = OccupancyGrid2D::from_ascii(Vec2::new(0.0, 0.0), 2.0, ascii)
        .with_precomputed_inflation(1.0);
    // Occupied block spans cols 4..6 (x in [8, 12]), rows 2..4 (y in [4, 8]).
    // With resolution = 2.0 and inflation radius = 1.0, row 1 (y in [2, 4]) is within
    // 1.0 m of row 2, while row 0 (y in [0, 2]) at y = 1.5 is strictly free.
    assert!(!grid.is_point_free(Vec2::new(10.0, 6.0), 1.0));
    assert!(!grid.is_point_free(Vec2::new(10.0, 3.5), 1.0));
    assert!(grid.is_point_free(Vec2::new(3.0, 3.0), 1.0));
    assert!(!grid.is_segment_free(Vec2::new(2.0, 6.0), Vec2::new(18.0, 6.0), 1.0));
    assert!(grid.is_segment_free(Vec2::new(2.0, 1.5), Vec2::new(18.0, 1.5), 1.0));

    // Composite map combines both backends.
    let composite = CompositeMap::new().with_map(obs).with_map(grid);
    assert!(!composite.is_point_free(Vec2::new(10.0, 6.0), 1.0));
    assert!(composite.is_point_free(Vec2::new(3.0, 1.5), 1.0));
}

fn verify_plan_invariants(
    result: &bspline_rrt::PlanResult,
    start: Pose2D,
    goal: Pose2D,
    vehicle: &BicycleModel,
    map: &dyn CollisionMap,
    check_strict_curvature: bool,
) {
    let radius = vehicle.collision_radius;
    let k_max = vehicle.max_curvature();

    // Start & goal positions match exactly.
    assert!(result.spline.position(0.0).distance(start.position()) < 1e-6);
    assert!(result.spline.position(1.0).distance(goal.position()) < 1e-6);

    // Boundary headings match exactly when boundary heading anchors were active.
    assert!(
        angle_diff(result.spline.heading(0.0), start.theta).abs() < 1e-3,
        "Start heading mismatch: got {}, expected {}",
        result.spline.heading(0.0),
        start.theta
    );
    assert!(
        angle_diff(result.spline.heading(1.0), goal.theta).abs() < 1e-3,
        "Goal heading mismatch: got {}, expected {}",
        result.spline.heading(1.0),
        goal.theta
    );

    // Entire global C2 spline is collision-free.
    assert!(
        map.is_spline_free(&result.spline, radius, 400),
        "Planned global B-spline collides with obstacle!"
    );

    // Curvature bound verification along the global C2 spline.
    if check_strict_curvature {
        let measured_max_k = result.spline.max_curvature(800);
        assert!(
            measured_max_k <= k_max + 2e-3,
            "Global spline max curvature {measured_max_k} exceeded k_max {k_max}"
        );
    }
}

#[test]
fn plan_cluttered_boxes_and_polygons() {
    let bounds = Bounds2D::new(0.0, 0.0, 60.0, 40.0);
    let mut obs = ObstacleSet::new().with_bounds(bounds);
    obs.add_box(Box2D::new(16.0, 14.0, 22.0, 26.0));
    obs.add_box(Box2D::new(30.0, 4.0, 36.0, 20.0));
    obs.add_box(Box2D::new(38.0, 24.0, 44.0, 36.0));
    obs.add_polygon(Polygon2D::new(vec![
        Vec2::new(24.0, 28.0),
        Vec2::new(32.0, 28.0),
        Vec2::new(28.0, 35.0),
    ]));
    obs.add_circle(Circle2D::new(Vec2::new(48.0, 14.0), 3.0));

    let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);
    let mut config = PlannerConfig::new(vehicle, bounds);
    config.d_min = 2.0;
    config.d_max = 6.0;
    config.max_iterations = 5_000;
    config.seed = 7;

    let planner = BSplineRrtPlanner::new(config);
    let start = Pose2D::new(4.0, 20.0, 0.0);
    let goal = Pose2D::new(56.0, 20.0, 0.0);

    let result = planner
        .plan(start, goal, &obs)
        .expect("should solve cluttered scene");
    verify_plan_invariants(&result, start, goal, &vehicle, &obs, true);
    assert!(result.stats.pruned_arc_length <= result.stats.raw_polyline_length + 1e-3);
}

#[test]
fn plan_bug_trap_environment() {
    // U-shaped bug trap facing the goal (similar to Fig. 10 of the paper).
    let bounds = Bounds2D::new(0.0, 0.0, 70.0, 50.0);
    let mut obs = ObstacleSet::new().with_bounds(bounds);
    // Back wall blocking straight line from start (18, 25) to goal (58, 25).
    obs.add_box(Box2D::new(28.0, 14.0, 31.0, 36.0));
    // Top and bottom walls of the U-trap.
    obs.add_box(Box2D::new(10.0, 33.0, 31.0, 36.0));
    obs.add_box(Box2D::new(10.0, 14.0, 31.0, 17.0));

    let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);
    let mut config = PlannerConfig::new(vehicle, bounds);
    config.d_min = 2.0;
    config.d_max = 6.0;
    config.max_iterations = 8_000;
    config.seed = 19;

    let planner = BSplineRrtPlanner::new(config);
    // Start inside the trap facing left (out of the trap) or facing right;
    // facing left lets the car exit the U-trap and curve around to the goal.
    let start = Pose2D::new(22.0, 25.0, PI);
    let goal = Pose2D::new(58.0, 25.0, 0.0);

    let result = planner
        .plan(start, goal, &obs)
        .expect("should escape bug-trap");
    verify_plan_invariants(&result, start, goal, &vehicle, &obs, true);
}

#[test]
fn plan_narrow_passage_with_bridge_test() {
    // Wall dividing workspace with a narrow passage in the middle (similar to Fig. 12).
    let bounds = Bounds2D::new(0.0, 0.0, 60.0, 40.0);
    let mut obs = ObstacleSet::new().with_bounds(bounds);
    obs.add_box(Box2D::new(27.0, 0.0, 33.0, 16.5));
    obs.add_box(Box2D::new(27.0, 23.5, 33.0, 40.0));

    let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);
    let mut config = PlannerConfig::new(vehicle, bounds);
    config.d_min = 1.8;
    config.d_max = 5.5;
    config.bridge_test_probability = 0.20;
    config.bridge_test_sigma = 4.0;
    config.max_iterations = 8_000;
    config.seed = 101;

    let planner = BSplineRrtPlanner::new(config);
    let start = Pose2D::new(6.0, 8.0, 0.0);
    let goal = Pose2D::new(54.0, 32.0, 0.0);

    let result = planner
        .plan(start, goal, &obs)
        .expect("should pass through narrow corridor");
    verify_plan_invariants(&result, start, goal, &vehicle, &obs, true);
}

#[test]
fn plan_occupancy_grid_environment() {
    let mut grid = OccupancyGrid2D::new_empty(Vec2::new(0.0, 0.0), 0.5, 120, 80);
    grid.mark_box(Box2D::new(22.0, 0.0, 26.0, 24.0));
    grid.mark_box(Box2D::new(38.0, 16.0, 42.0, 40.0));

    let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);
    let grid = grid.with_precomputed_inflation(vehicle.collision_radius);

    let mut config = PlannerConfig::new(vehicle, grid.bounds());
    config.d_min = 2.0;
    config.d_max = 5.5;
    config.max_iterations = 6_000;
    config.seed = 77;

    let planner = BSplineRrtPlanner::new(config);
    let start = Pose2D::new(6.0, 8.0, 0.0);
    let goal = Pose2D::new(54.0, 32.0, 0.0);

    let result = planner
        .plan(start, goal, &grid)
        .expect("should plan through occupancy grid");
    verify_plan_invariants(&result, start, goal, &vehicle, &grid, true);
}

#[test]
fn plan_on_road_lane_change_and_uturn() {
    let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 0.9);

    // 1. Structured on-road Lane Change around two stationary cars.
    let lc_bounds = Bounds2D::new(0.0, 0.0, 50.0, 14.0);
    let mut lc_obs = ObstacleSet::new().with_bounds(lc_bounds);
    lc_obs.add_box(Box2D::new(18.0, 1.5, 24.0, 4.5));
    lc_obs.add_box(Box2D::new(32.0, 9.5, 38.0, 12.5));

    let mut lc_cfg = PlannerConfig::new(vehicle, lc_bounds);
    lc_cfg.d_min = 1.5;
    lc_cfg.d_max = 4.5;
    lc_cfg.seed = 11;
    let lc_start = Pose2D::new(4.0, 3.5, 0.0);
    let lc_goal = Pose2D::new(46.0, 3.5, 0.0);
    let lc_res = BSplineRrtPlanner::new(lc_cfg)
        .plan(lc_start, lc_goal, &lc_obs)
        .expect("lane change should succeed");
    verify_plan_invariants(&lc_res, lc_start, lc_goal, &vehicle, &lc_obs, true);

    // 2. Structured on-road U-Turn.
    let ut_bounds = Bounds2D::new(0.0, 0.0, 36.0, 22.0);
    let ut_obs = ObstacleSet::new().with_bounds(ut_bounds);
    let mut ut_cfg = PlannerConfig::new(vehicle, ut_bounds);
    ut_cfg.d_min = 1.5;
    ut_cfg.d_max = 4.5;
    ut_cfg.seed = 23;
    let ut_start = Pose2D::new(6.0, 5.0, 0.0);
    let ut_goal = Pose2D::new(6.0, 17.0, PI);
    let ut_res = BSplineRrtPlanner::new(ut_cfg)
        .plan(ut_start, ut_goal, &ut_obs)
        .expect("u-turn should succeed");
    verify_plan_invariants(&ut_res, ut_start, ut_goal, &vehicle, &ut_obs, true);
}

#[test]
fn plan_paper_faithful_mode_works() {
    let bounds = Bounds2D::new(0.0, 0.0, 60.0, 40.0);
    let mut obs = ObstacleSet::new().with_bounds(bounds);
    obs.add_box(Box2D::new(24.0, 12.0, 34.0, 28.0));

    let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);
    let mut config = PlannerConfig::paper_faithful(vehicle, bounds);
    config.d_min = 2.0;
    config.d_max = 6.0;
    config.seed = 99;

    let start = Pose2D::new(5.0, 20.0, 0.0);
    let goal = Pose2D::new(55.0, 20.0, 0.0);
    let result = BSplineRrtPlanner::new(config)
        .plan(start, goal, &obs)
        .expect("paper-faithful mode should succeed");

    assert!(result.spline.position(0.0).distance(start.position()) < 1e-6);
    assert!(result.spline.position(1.0).distance(goal.position()) < 1e-6);
    assert!(result.waypoints.len() <= result.raw_waypoints.len());
}

#[test]
fn anytime_informed_optimization_refines_solution() {
    let bounds = Bounds2D::new(0.0, 0.0, 60.0, 40.0);
    let mut obs = ObstacleSet::new().with_bounds(bounds);
    obs.add_box(Box2D::new(24.0, 14.0, 34.0, 26.0));

    let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);
    let start = Pose2D::new(5.0, 20.0, 0.0);
    let goal = Pose2D::new(55.0, 20.0, 0.0);

    let mut cfg_first = PlannerConfig::new(vehicle, bounds);
    cfg_first.d_min = 2.0;
    cfg_first.d_max = 6.0;
    cfg_first.seed = 42;
    cfg_first.anytime_iterations = 0;

    let mut cfg_anytime = cfg_first.clone();
    cfg_anytime.anytime_iterations = 350;
    cfg_anytime.curvature_cost_weight = 0.5;

    let first_res = BSplineRrtPlanner::new(cfg_first)
        .plan(start, goal, &obs)
        .unwrap();
    let opt_res = BSplineRrtPlanner::new(cfg_anytime)
        .plan(start, goal, &obs)
        .unwrap();

    verify_plan_invariants(&opt_res, start, goal, &vehicle, &obs, true);
    assert!(opt_res.stats.solutions_found >= first_res.stats.solutions_found);
    let first_cost =
        first_res.spline.arc_length(160) + 0.5 * first_res.spline.curvature_energy(160);
    let opt_cost = opt_res.spline.arc_length(160) + 0.5 * opt_res.spline.curvature_energy(160);
    assert!(
        opt_cost <= first_cost + 1e-6,
        "Anytime optimization should never worsen cost: opt={opt_cost}, first={first_cost}"
    );
}

#[test]
fn velocity_profiler_respects_dynamic_constraints() {
    let bounds = Bounds2D::new(0.0, 0.0, 50.0, 40.0);
    let obs = ObstacleSet::new().with_bounds(bounds);
    let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);
    let mut cfg = PlannerConfig::new(vehicle, bounds);
    cfg.d_min = 2.0;
    cfg.d_max = 5.0;
    cfg.seed = 5;

    let start = Pose2D::new(6.0, 6.0, 0.0);
    let goal = Pose2D::new(40.0, 34.0, FRAC_PI_2);
    let plan = BSplineRrtPlanner::new(cfg)
        .plan(start, goal, &obs)
        .expect("open-space curved plan");

    let prof_cfg = VelocityProfileConfig {
        max_speed: 12.0,
        max_lon_accel: 2.0,
        max_lon_decel: 3.0,
        max_lat_accel: 2.2,
        max_steering_rate: Some(0.6),
        start_speed: 0.0,
        end_speed: 0.0,
        min_integration_speed: 0.05,
        num_samples: 300,
    };

    let traj = generate_velocity_profile(&plan.spline, &vehicle, &prof_cfg);
    assert!(traj.total_time() > 0.0);
    assert!(traj.total_length() > 30.0);
    assert!(traj.max_speed() <= prof_cfg.max_speed + 1e-6);
    assert!(
        traj.max_abs_lat_accel() <= prof_cfg.max_lat_accel + 1e-3,
        "Lateral accel exceeded: {} > {}",
        traj.max_abs_lat_accel(),
        prof_cfg.max_lat_accel
    );

    let pts = traj.points();
    assert!(pts.first().unwrap().speed <= 1e-6);
    assert!(pts.last().unwrap().speed <= 1e-6);
    for w in pts.windows(2) {
        assert!(w[1].t >= w[0].t);
        let ds = (w[1].s - w[0].s).max(1e-9);
        let a = (w[1].speed * w[1].speed - w[0].speed * w[0].speed) / (2.0 * ds);
        assert!(
            a <= prof_cfg.max_lon_accel + 1e-3,
            "Accel exceeded: {a} > {}",
            prof_cfg.max_lon_accel
        );
        assert!(
            -a <= prof_cfg.max_lon_decel + 1e-3,
            "Decel exceeded: {} > {}",
            -a,
            prof_cfg.max_lon_decel
        );
    }

    // Time interpolation sanity check.
    let mid = traj.sample_at_time(0.5 * traj.total_time()).unwrap();
    assert!(mid.speed > 0.0);
    assert!(mid.s > 0.0 && mid.s < traj.total_length());
}

#[test]
fn rejects_colliding_start_or_goal() {
    let bounds = Bounds2D::new(0.0, 0.0, 30.0, 30.0);
    let mut obs = ObstacleSet::new().with_bounds(bounds);
    obs.add_box(Box2D::new(10.0, 10.0, 20.0, 20.0));
    let vehicle = BicycleModel::default();
    let planner = BSplineRrtPlanner::new(PlannerConfig::new(vehicle, bounds));

    assert_eq!(
        planner
            .plan(
                Pose2D::new(15.0, 15.0, 0.0),
                Pose2D::new(25.0, 25.0, 0.0),
                &obs
            )
            .unwrap_err(),
        PlanError::StartInCollision
    );
    assert_eq!(
        planner
            .plan(
                Pose2D::new(5.0, 5.0, 0.0),
                Pose2D::new(15.0, 15.0, 0.0),
                &obs
            )
            .unwrap_err(),
        PlanError::GoalInCollision
    );
}
