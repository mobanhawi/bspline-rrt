use bspline_rrt::{
    BSplineRrtPlanner, BicycleModel, Bounds2D, Box2D, ObstacleSet, PlanError, PlannerConfig,
    Pose2D, SplineCollisionExt, VehicleFootprint,
};

/// Demonstrates that an elongated passenger car (4.5 m x 1.8 m, rear overhang 0.9 m) modeled
/// with either a 3-circle multi-circle footprint or an exact oriented box navigates a tight
/// 3.2 m corridor where a single circumscribing rear-axle circle cannot even fit.
#[test]
fn multi_circle_and_obb_navigate_tight_corridor_impossible_for_single_circle() {
    let bounds = Bounds2D::new(0.0, 0.0, 60.0, 30.0);
    let mut obs = ObstacleSet::new().with_bounds(bounds);
    // Wall across x in [24, 34] with a narrow 3.4 m horizontal slot y in [13.3, 16.7].
    obs.add_box(Box2D::new(24.0, 0.0, 34.0, 13.3));
    obs.add_box(Box2D::new(24.0, 16.7, 34.0, 30.0));

    let length = 4.5;
    let width = 1.8;
    let rear_overhang = 0.9;
    let start = Pose2D::new(6.0, 15.0, 0.0);
    let goal = Pose2D::new(50.0, 15.0, 0.0);

    // 1. Single circumscribing circle around rear axle has radius ~3.71 m -> cannot fit in 3.4 m slot.
    let obb_fp = VehicleFootprint::oriented_box(length, width, rear_overhang);
    let conservative_single =
        BicycleModel::from_max_curvature(0.35, 2.7, obb_fp.max_bounding_radius());
    let mut single_cfg = PlannerConfig::new(conservative_single, bounds);
    single_cfg.d_min = 2.0;
    single_cfg.d_max = 5.0;
    single_cfg.max_iterations = 400;
    let single_res = BSplineRrtPlanner::new(single_cfg).plan(start, goal, &obs);
    assert!(
        matches!(single_res, Err(PlanError::MaxIterationsReached { .. })),
        "conservative single bounding circle must not fit through 3.4 m slot"
    );

    // 2. 3-circle covering footprint (disk radius ~1.17 m -> diameter 2.34 m < 3.4 m) succeeds!
    let multi_fp = VehicleFootprint::from_rectangle(length, width, rear_overhang, 3);
    let multi_vehicle = BicycleModel::from_max_curvature(0.35, 2.7, 1.0).with_footprint(multi_fp);
    let mut multi_cfg = PlannerConfig::new(multi_vehicle, bounds);
    multi_cfg.d_min = 2.0;
    multi_cfg.d_max = 5.5;
    multi_cfg.bridge_test_probability = 0.2;
    multi_cfg.max_iterations = 6_000;
    multi_cfg.seed = 17;

    let multi_res = BSplineRrtPlanner::new(multi_cfg)
        .plan(start, goal, &obs)
        .expect("3-circle footprint should navigate tight corridor");
    assert!(obs.is_spline_footprint_free(&multi_res.spline, multi_vehicle.footprint(), 500));
    assert!(multi_res.stats.max_curvature <= multi_vehicle.max_curvature() + 2e-3);

    // 3. Exact OrientedBox footprint (width 1.8 m < 3.4 m) succeeds with an offset lane-change entry!
    let obb_vehicle = BicycleModel::from_max_curvature(0.35, 2.7, 1.0).with_footprint(obb_fp);
    let mut obb_cfg = PlannerConfig::new(obb_vehicle, bounds);
    obb_cfg.d_min = 2.0;
    obb_cfg.d_max = 5.5;
    obb_cfg.bridge_test_probability = 0.2;
    obb_cfg.max_iterations = 6_000;
    obb_cfg.seed = 29;

    let offset_start = Pose2D::new(6.0, 9.0, 0.0);
    let offset_goal = Pose2D::new(50.0, 21.0, 0.0);
    let obb_res = BSplineRrtPlanner::new(obb_cfg)
        .plan(offset_start, offset_goal, &obs)
        .expect("OBB footprint should navigate offset tight corridor");
    assert!(obs.is_spline_footprint_free(&obb_res.spline, obb_vehicle.footprint(), 500));
    assert!(obb_res.stats.max_curvature <= obb_vehicle.max_curvature() + 2e-3);
}

#[test]
fn asymmetric_footprint_detects_front_overhang_collision_at_goal_pose() {
    // Car has 3.6 m front extension ahead of rear axle and only 0.9 m rear overhang.
    // Wall sits at x in [52, 55]; rear axle at x = 50 facing +X hits the wall with its hood,
    // whereas facing -X clears the wall easily.
    let bounds = Bounds2D::new(0.0, 0.0, 60.0, 30.0);
    let mut obs = ObstacleSet::new().with_bounds(bounds);
    obs.add_box(Box2D::new(52.0, 10.0, 55.0, 20.0));

    let fp = VehicleFootprint::from_rectangle(4.5, 1.8, 0.9, 3);
    let vehicle = BicycleModel::from_max_curvature(0.4, 2.7, 1.0).with_footprint(fp);
    let planner = BSplineRrtPlanner::new(PlannerConfig::new(vehicle, bounds));

    let start = Pose2D::new(10.0, 15.0, 0.0);
    let colliding_goal = Pose2D::new(50.0, 15.0, 0.0);
    assert_eq!(
        planner.plan(start, colliding_goal, &obs).unwrap_err(),
        PlanError::GoalInCollision
    );
}
