use std::f64::consts::PI;

use bspline_rrt::{
    angle_diff, BSplineRrtPlanner, BicycleModel, Bounds2D, Box2D, Circle2D, CollisionMap,
    ObstacleSet, PlanError, PlanResult, PlannerConfig, Polygon2D, Pose2D, SplineCollisionExt, Vec2,
};

fn build_cluttered_scene() -> (Bounds2D, ObstacleSet, Pose2D, Pose2D) {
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
    let start = Pose2D::new(4.0, 20.0, 0.0);
    let goal = Pose2D::new(56.0, 20.0, 0.0);
    (bounds, obs, start, goal)
}

fn build_narrow_scene() -> (Bounds2D, ObstacleSet, Pose2D, Pose2D) {
    let bounds = Bounds2D::new(0.0, 0.0, 60.0, 40.0);
    let mut obs = ObstacleSet::new().with_bounds(bounds);
    obs.add_box(Box2D::new(27.0, 0.0, 33.0, 16.5));
    obs.add_box(Box2D::new(27.0, 23.5, 33.0, 40.0));
    let start = Pose2D::new(6.0, 8.0, 0.0);
    let goal = Pose2D::new(54.0, 32.0, 0.0);
    (bounds, obs, start, goal)
}

fn assert_strict_plan_valid(
    res: &PlanResult,
    start: Pose2D,
    goal: Pose2D,
    vehicle: &BicycleModel,
    map: &dyn CollisionMap,
    check_headings: bool,
) {
    assert!(res.spline.position(0.0).distance(start.position()) < 1e-6);
    assert!(res.spline.position(1.0).distance(goal.position()) < 1e-6);

    if check_headings {
        assert!(
            angle_diff(res.spline.heading(0.0), start.theta).abs() < 1e-3,
            "Start heading mismatch: got {}, expected {}",
            res.spline.heading(0.0),
            start.theta
        );
        assert!(
            angle_diff(res.spline.heading(1.0), goal.theta).abs() < 1e-3,
            "Goal heading mismatch: got {}, expected {}",
            res.spline.heading(1.0),
            goal.theta
        );
    }

    assert!(
        map.is_spline_free(&res.spline, vehicle.collision_radius, 400),
        "Planned global B-spline collides with obstacle"
    );

    let max_k = res.spline.max_curvature(800);
    assert!(
        max_k <= vehicle.max_curvature() + 2e-3,
        "Global spline curvature {max_k} exceeded k_max {}",
        vehicle.max_curvature()
    );
}

#[test]
fn planner_rejects_invalid_config_before_searching() {
    let bounds = Bounds2D::new(0.0, 0.0, 30.0, 30.0);
    let obs = ObstacleSet::new().with_bounds(bounds);
    let vehicle = BicycleModel::default();
    let mut cfg = PlannerConfig::new(vehicle, bounds);
    cfg.d_min = 6.0;
    cfg.d_max = 3.0;

    let planner = BSplineRrtPlanner::new(cfg);
    assert!((planner.config().d_min - 6.0).abs() < 1e-12);
    let err = planner
        .plan(
            Pose2D::new(5.0, 15.0, 0.0),
            Pose2D::new(25.0, 15.0, 0.0),
            &obs,
        )
        .unwrap_err();
    assert!(matches!(err, PlanError::InvalidConfig(_)));
}

#[test]
fn walled_off_goal_returns_max_iterations_reached() {
    let bounds = Bounds2D::new(0.0, 0.0, 40.0, 30.0);
    let mut obs = ObstacleSet::new().with_bounds(bounds);
    // Solid full-height wall sealing off the left and right halves.
    obs.add_box(Box2D::new(18.0, 0.0, 22.0, 30.0));

    let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);
    let mut cfg = PlannerConfig::new(vehicle, bounds);
    cfg.max_iterations = 400;
    cfg.seed = 123;

    let err = BSplineRrtPlanner::new(cfg)
        .plan(
            Pose2D::new(6.0, 15.0, 0.0),
            Pose2D::new(34.0, 15.0, 0.0),
            &obs,
        )
        .unwrap_err();

    match err {
        PlanError::MaxIterationsReached {
            iterations,
            start_tree_nodes,
            goal_tree_nodes,
        } => {
            assert_eq!(iterations, 400);
            assert!(start_tree_nodes >= 2);
            assert!(goal_tree_nodes >= 2);
        }
        other => panic!("Expected MaxIterationsReached, got {other:?}"),
    }
}

#[test]
fn determinism_same_seed_and_diversity_across_seeds() {
    let (bounds, obs, start, goal) = build_cluttered_scene();
    let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);

    let mut cfg1 = PlannerConfig::new(vehicle, bounds);
    cfg1.d_min = 2.0;
    cfg1.d_max = 6.0;
    cfg1.seed = 2025;

    let run_a = BSplineRrtPlanner::new(cfg1.clone())
        .plan(start, goal, &obs)
        .expect("run A should succeed");
    let run_b = BSplineRrtPlanner::new(cfg1.clone())
        .plan(start, goal, &obs)
        .expect("run B should succeed");

    // Bit-for-bit identical output for identical seed.
    assert_eq!(run_a.raw_waypoints, run_b.raw_waypoints);
    assert_eq!(run_a.waypoints, run_b.waypoints);
    assert_eq!(run_a.spline.control_points(), run_b.spline.control_points());
    assert_eq!(run_a.stats.iterations, run_b.stats.iterations);
    assert_eq!(
        run_a.stats.pruned_arc_length.to_bits(),
        run_b.stats.pruned_arc_length.to_bits()
    );

    // Different seeds should explore distinct trees/waypoints.
    let mut cfg2 = cfg1;
    cfg2.seed = 9999;
    let run_c = BSplineRrtPlanner::new(cfg2)
        .plan(start, goal, &obs)
        .expect("run C should succeed");
    assert_ne!(run_a.raw_waypoints, run_c.raw_waypoints);
}

#[test]
fn multi_seed_reliability_cluttered_scene() {
    let (bounds, obs, start, goal) = build_cluttered_scene();
    let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);
    let seeds = [1u64, 7, 13, 42, 77, 101, 256, 512, 1024, 9001];

    for &seed in &seeds {
        let mut cfg = PlannerConfig::new(vehicle, bounds);
        cfg.d_min = 2.0;
        cfg.d_max = 6.0;
        cfg.max_iterations = 6_000;
        cfg.seed = seed;

        let res = BSplineRrtPlanner::new(cfg)
            .plan(start, goal, &obs)
            .unwrap_or_else(|e| panic!("Cluttered scene failed on seed {seed}: {e}"));
        assert_strict_plan_valid(&res, start, goal, &vehicle, &obs, true);
    }
}

#[test]
fn multi_seed_reliability_narrow_passage_scene() {
    let (bounds, obs, start, goal) = build_narrow_scene();
    let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);
    let seeds = [3u64, 11, 29, 42, 88, 101, 222, 404, 777, 1337];

    for &seed in &seeds {
        let mut cfg = PlannerConfig::new(vehicle, bounds);
        cfg.d_min = 1.8;
        cfg.d_max = 5.5;
        cfg.bridge_test_probability = 0.20;
        cfg.bridge_test_sigma = 4.0;
        cfg.max_iterations = 8_000;
        cfg.seed = seed;

        let res = BSplineRrtPlanner::new(cfg)
            .plan(start, goal, &obs)
            .unwrap_or_else(|e| panic!("Narrow scene failed on seed {seed}: {e}"));
        assert_strict_plan_valid(&res, start, goal, &vehicle, &obs, true);
    }
}

#[test]
fn enforce_boundary_headings_false_plans_valid_curvature_bounded_path() {
    let (bounds, obs, start, goal) = build_cluttered_scene();
    let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);

    let mut cfg = PlannerConfig::new(vehicle, bounds);
    cfg.d_min = 2.0;
    cfg.d_max = 6.0;
    cfg.enforce_boundary_headings = false;
    cfg.seed = 55;

    let res = BSplineRrtPlanner::new(cfg)
        .plan(start, goal, &obs)
        .expect("enforce_boundary_headings=false should succeed on cluttered scene");
    assert_strict_plan_valid(&res, start, goal, &vehicle, &obs, false);

    // Also test non-trivial headings with enforce_boundary_headings = false.
    let start2 = Pose2D::new(4.0, 20.0, PI);
    let goal2 = Pose2D::new(56.0, 20.0, -PI / 2.0);
    let mut cfg2 = PlannerConfig::new(vehicle, bounds);
    cfg2.d_min = 2.0;
    cfg2.d_max = 6.0;
    cfg2.enforce_boundary_headings = false;
    cfg2.seed = 77;
    let res2 = BSplineRrtPlanner::new(cfg2)
        .plan(start2, goal2, &obs)
        .expect("enforce_boundary_headings=false should succeed with rotated endpoints");
    assert_strict_plan_valid(&res2, start2, goal2, &vehicle, &obs, false);
}

#[test]
fn open_space_aligned_endpoints_connect_immediately() {
    let bounds = Bounds2D::new(0.0, 0.0, 40.0, 20.0);
    let obs = ObstacleSet::new().with_bounds(bounds);
    let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);
    let cfg = PlannerConfig::new(vehicle, bounds);

    let start = Pose2D::new(5.0, 10.0, 0.0);
    let goal = Pose2D::new(35.0, 10.0, 0.0);
    let res = BSplineRrtPlanner::new(cfg)
        .plan(start, goal, &obs)
        .expect("aligned open-space path should connect immediately");

    assert_eq!(res.stats.iterations, 0);
    assert_eq!(res.stats.first_solution_iteration, 0);
    assert_eq!(res.stats.solutions_found, 1);
    assert!((res.stats.pruned_arc_length - 30.0).abs() < 1e-6);
    assert!(res.stats.max_curvature < 1e-10);
    assert_strict_plan_valid(&res, start, goal, &vehicle, &obs, true);
}
