//! Integration tests for PR #5: Bayesian log-odds OccupancyGrid2D updates
//! and incremental replanning (ERRT waypoint cache + subtree pruning).

use std::f64::consts::PI;

use bspline_rrt::{
    BicycleModel, Bounds2D, Box2D, CollisionMap, LidarScan2DRef, LogOddsConfig, ObstacleSet,
    OccupancyGrid2D, PlannerConfig, Pose2D, ReplanSession, SplineCollisionExt, Vec2,
};

#[test]
fn log_odds_lidar_filters_transient_outliers_and_tracks_moving_obstacles() {
    let cfg = LogOddsConfig {
        l_occ: 0.85,
        l_free: -0.45,
        l_min: -3.5,
        l_max: 3.5,
        occupied_threshold: 1.2,
    };
    let mut grid = OccupancyGrid2D::new_empty(Vec2::new(0.0, 0.0), 0.5, 40, 20).with_log_odds(cfg);

    let sensor_pose = Pose2D::new(2.0, 5.0, 0.0);
    let angle_min = -0.4;
    let angle_inc = 0.1;

    // Frame 1: a single noisy false return at beam 4 (angle 0.0, range 6.0 -> (8.0, 5.0)).
    let mut noisy_ranges = [f64::INFINITY; 9];
    noisy_ranges[4] = 6.0;
    let noisy_scan =
        LidarScan2DRef::new(sensor_pose, angle_min, angle_inc, 0.2, 15.0, &noisy_ranges);
    grid.apply_lidar_scan_log_odds(&noisy_scan);

    let (oc, or) = grid.world_to_cell(Vec2::new(8.0, 5.0)).unwrap();
    assert!(
        !grid.is_cell_occupied(oc, or),
        "Single noisy LIDAR return should stay below occupied threshold"
    );

    // Frame 2: clean scan clears the noisy cell back down.
    let clear_ranges = [f64::INFINITY; 9];
    let clear_scan =
        LidarScan2DRef::new(sensor_pose, angle_min, angle_inc, 0.2, 15.0, &clear_ranges);
    grid.apply_lidar_scan_log_odds(&clear_scan);
    assert!(
        grid.cell_probability(oc, or) < 0.65,
        "Subsequent free ray should lower spurious probability"
    );

    // Frames 3..5: real obstacle appears at range 8.0 -> (10.0, 5.0) across multiple frames.
    let mut wall_ranges = [f64::INFINITY; 9];
    wall_ranges[3] = 8.0;
    wall_ranges[4] = 8.0;
    wall_ranges[5] = 8.0;
    let wall_scan = LidarScan2DRef::new(sensor_pose, angle_min, angle_inc, 0.2, 15.0, &wall_ranges);
    for _ in 0..3 {
        grid.apply_lidar_scan_log_odds(&wall_scan);
    }

    let (wc, wr) = grid.world_to_cell(Vec2::new(10.0, 5.0)).unwrap();
    assert!(
        grid.is_cell_occupied(wc, wr),
        "Persistent LIDAR obstacle must converge above occupied threshold"
    );
    grid.precompute_inflation(0.75);
    assert!(!grid.is_point_free(Vec2::new(10.0, 5.0), 0.75));
    assert!(grid.is_point_free(Vec2::new(5.0, 5.0), 0.75));

    // Frames 6..15: obstacle moves away; free-space rays clear it smoothly.
    for _ in 0..10 {
        grid.apply_lidar_scan_log_odds(&clear_scan);
    }
    assert!(
        !grid.is_cell_occupied(wc, wr),
        "Cleared obstacle must return to free space after repeated free observations"
    );
}

#[test]
fn replan_session_fast_path_reuses_valid_plan_and_repairs_on_dynamic_obstacle() {
    let bounds = Bounds2D::new(0.0, 0.0, 50.0, 30.0);
    let vehicle = BicycleModel::new(2.7, 30.0_f64.to_radians()).with_collision_radius(0.9);
    let mut config = PlannerConfig::new(vehicle, bounds);
    config.d_min = 3.0;
    config.d_max = 6.0;
    config.max_iterations = 2500;
    config.anytime_iterations = 40;
    config.seed = 202605;

    let start = Pose2D::new(4.0, 15.0, 0.0);
    let goal = Pose2D::new(46.0, 15.0, 0.0);

    // Initial environment with one small side obstacle.
    let mut map = ObstacleSet::new();
    map.add_box(Box2D::new(20.0, 2.0, 25.0, 8.0));
    let mut session = ReplanSession::new(config.clone(), start, goal);
    let initial = session
        .plan_initial(&map)
        .expect("Initial plan should succeed");
    assert!(map.is_spline_footprint_free(&initial.spline, &vehicle.footprint, 400));

    // Update 1: add an obstacle far away from the current path -> instant fast-path reuse!
    map.add_box(Box2D::new(20.0, 23.0, 25.0, 28.0));
    if map.is_spline_footprint_free(&initial.spline, &vehicle.footprint, 400) {
        let fast = session
            .replan(&map)
            .expect("Fast-path replan should succeed");
        assert!(
            fast.reused_existing_plan,
            "Off-path obstacle must trigger zero-iteration fast-path plan reuse"
        );
        assert_eq!(fast.plan.stats.iterations, 0);
        assert_eq!(fast.pruned_start_nodes, 0);
        assert_eq!(fast.pruned_goal_nodes, 0);
    }

    // Update 2: drop a dynamic obstacle directly on the midpoint of the active spline!
    let mid = initial.spline.position(0.5);
    map.add_box(Box2D::new(
        mid.x - 2.0,
        mid.y - 2.5,
        mid.x + 2.0,
        mid.y + 2.5,
    ));
    assert!(
        !map.is_spline_footprint_free(&initial.spline, &vehicle.footprint, 400),
        "Dynamic obstacle must actually invalidate the previous spline"
    );

    let repaired = session
        .replan(&map)
        .expect("Incremental replan must route around the new dynamic obstacle");
    assert!(
        !repaired.reused_existing_plan,
        "Invalidated plan must trigger incremental repair"
    );
    assert!(
        repaired.survived_start_nodes > 0 && repaired.survived_goal_nodes > 0,
        "Subtree pruning should preserve surviving nodes in both trees (s={}, g={})",
        repaired.survived_start_nodes,
        repaired.survived_goal_nodes
    );
    assert!(
        map.is_spline_footprint_free(&repaired.plan.spline, &vehicle.footprint, 500),
        "Repaired spline must be strictly collision-free in the updated map"
    );
    assert!(
        repaired.plan.spline.max_curvature(400) <= vehicle.max_curvature() + 1e-3,
        "Repaired spline must respect strict curvature bound"
    );

    // Update 3: receding-horizon start update along the repaired spline, keeping tree_g & cache.
    let progressed = Pose2D::new(
        repaired.plan.spline.position(0.25).x,
        repaired.plan.spline.position(0.25).y,
        repaired.plan.spline.heading(0.25),
    );
    session.update_start(progressed);
    let receding = session
        .replan(&map)
        .expect("Receding-horizon replan from advanced start pose should succeed");
    assert!(!receding.reused_existing_plan);
    assert_eq!(receding.survived_start_nodes, 0);
    assert!(
        receding.survived_goal_nodes > 0,
        "update_start must preserve tree_g nodes across receding-horizon replans"
    );
    assert!(map.is_spline_footprint_free(&receding.plan.spline, &vehicle.footprint, 500));
    let heading_err = (receding.plan.spline.heading(0.0) - progressed.theta)
        .rem_euclid(2.0 * PI)
        .min((progressed.theta - receding.plan.spline.heading(0.0)).rem_euclid(2.0 * PI));
    assert!(heading_err < 1e-3, "Start heading must remain enforced");
}
