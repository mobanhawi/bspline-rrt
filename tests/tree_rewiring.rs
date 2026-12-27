use bspline_rrt::{
    BSplineRrtPlanner, BicycleModel, Bounds2D, Box2D, ObstacleSet, PlannerConfig, Pose2D,
    SplineCollisionExt,
};

#[test]
fn nonholonomic_rewiring_executes_safely_and_preserves_strict_curvature_bounds() {
    let bounds = Bounds2D::new(0.0, 0.0, 60.0, 40.0);
    let mut obs = ObstacleSet::new().with_bounds(bounds);
    obs.add_box(Box2D::new(22.0, 12.0, 30.0, 28.0));
    obs.add_box(Box2D::new(38.0, 6.0, 44.0, 22.0));

    let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);
    let start = Pose2D::new(5.0, 20.0, 0.0);
    let goal = Pose2D::new(55.0, 20.0, 0.0);

    let mut cfg = PlannerConfig::new(vehicle, bounds);
    cfg.d_min = 2.0;
    cfg.d_max = 6.0;
    cfg.enable_rewiring = true;
    cfg.rewire_max_neighbors = 16;
    cfg.anytime_iterations = 500;
    cfg.seed = 42;

    let res = BSplineRrtPlanner::new(cfg)
        .plan(start, goal, &obs)
        .expect("Bi-RRT* with rewiring should succeed");

    assert!(
        res.stats.rewired_nodes > 0,
        "expected nonholonomic rewiring to re-parent at least one node during anytime search"
    );
    assert!(
        res.stats.max_curvature <= vehicle.max_curvature() + 2e-3,
        "rewiring violated global curvature limit: {} > {}",
        res.stats.max_curvature,
        vehicle.max_curvature()
    );
    assert!(obs.is_spline_footprint_free(&res.spline, vehicle.footprint(), 500));
}

#[test]
fn disabling_rewiring_reports_zero_rewired_nodes() {
    let bounds = Bounds2D::new(0.0, 0.0, 60.0, 40.0);
    let mut obs = ObstacleSet::new().with_bounds(bounds);
    obs.add_box(Box2D::new(24.0, 12.0, 34.0, 28.0));

    let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);
    let mut cfg = PlannerConfig::new(vehicle, bounds);
    cfg.enable_rewiring = false;
    cfg.anytime_iterations = 150;
    cfg.seed = 42;

    let res = BSplineRrtPlanner::new(cfg)
        .plan(
            Pose2D::new(5.0, 20.0, 0.0),
            Pose2D::new(55.0, 20.0, 0.0),
            &obs,
        )
        .expect("plan without rewiring should succeed");
    assert_eq!(res.stats.rewired_nodes, 0);
}
