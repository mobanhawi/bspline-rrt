//! End-to-end integration tests verifying strict `map` / `plan` decoupling,
//! 2D LIDAR ingestion (`LidarScan2D` and zero-copy `LidarScan2DRef`), dynamic ray-clearing,
//! grid-free `PointObstacleMap` planning, heterogeneous `CompositeMap` fusion, and custom
//! user `MapInput` adapters.

use std::f64::consts::PI;

use bspline_rrt::geometry::{angle_diff, Bounds2D, Pose2D, Vec2};
use bspline_rrt::map::{
    Box2D, Circle2D, CollisionMap, CompositeMap, LidarScan2D, LidarScan2DRef, MapInput,
    ObstacleSet, OccupancyGrid2D, PointCloud2D, PointObstacleMap, Polygon2D,
};
use bspline_rrt::plan::{
    generate_velocity_profile, BSplineRrtPlanner, PlannerConfig, SplineCollisionExt,
    VelocityProfileConfig,
};
use bspline_rrt::vehicle::BicycleModel;

/// Simple ray-caster against a ground-truth `CollisionMap` to synthesize realistic 2D LIDAR scans.
fn simulate_lidar_ranges(
    world: &dyn CollisionMap,
    sensor_pose: Pose2D,
    angle_min: f64,
    angle_increment: f64,
    num_beams: usize,
    range_max: f64,
    step: f64,
) -> Vec<f64> {
    let origin = sensor_pose.position();
    let mut ranges = Vec::with_capacity(num_beams);
    for i in 0..num_beams {
        let angle = sensor_pose.theta + angle_min + (i as f64) * angle_increment;
        let dir = Vec2::from_angle(angle);
        let mut r = step;
        let mut hit = f64::INFINITY;
        while r <= range_max {
            let p = origin + dir * r;
            if !world.is_point_free(p, 0.0) {
                hit = r;
                break;
            }
            r += step;
        }
        ranges.push(hit);
    }
    ranges
}

fn verify_c2_plan(
    result: &bspline_rrt::PlanResult,
    start: Pose2D,
    goal: Pose2D,
    vehicle: &BicycleModel,
    map: &dyn CollisionMap,
) {
    assert!(result.spline.position(0.0).distance(start.position()) < 1e-6);
    assert!(result.spline.position(1.0).distance(goal.position()) < 1e-6);
    assert!(angle_diff(result.spline.heading(0.0), start.theta).abs() < 1e-3);
    assert!(angle_diff(result.spline.heading(1.0), goal.theta).abs() < 1e-3);
    assert!(
        map.is_spline_free(&result.spline, vehicle.collision_radius, 400),
        "Planned C^2 B-spline collided with map obstacle"
    );
    let max_k = result.spline.max_curvature(800);
    assert!(
        max_k <= vehicle.max_curvature() + 2e-3,
        "Max curvature {max_k} exceeded k_max {}",
        vehicle.max_curvature()
    );
}

#[test]
fn lidar_scan_builds_and_dynamically_updates_grid_then_plans_and_profiles_trajectory() {
    let bounds = Bounds2D::new(0.0, 0.0, 50.0, 30.0);

    // Ground truth frame 1: central pillar plus a temporary dynamic blocker in the upper corridor.
    let mut truth_t1 = ObstacleSet::new().with_bounds(bounds);
    truth_t1.add_box(Box2D::new(22.0, 10.0, 28.0, 20.0));
    truth_t1.add_box(Box2D::new(23.0, 21.0, 27.0, 28.5)); // blocks upper corridor initially

    // Ground truth frame 2: dynamic blocker moves away, leaving only the central pillar.
    let mut truth_t2 = ObstacleSet::new().with_bounds(bounds);
    truth_t2.add_box(Box2D::new(22.0, 10.0, 28.0, 20.0));

    let mut grid = OccupancyGrid2D::new_empty(Vec2::new(0.0, 0.0), 0.5, 100, 60);
    let num_beams = 360;
    let angle_min = -PI;
    let angle_inc = 2.0 * PI / num_beams as f64;
    let range_max = 35.0;

    // Frame 1: owned LidarScan2D from vantage point near the left side.
    let sensor_pose_1 = Pose2D::new(12.0, 24.0, 0.0);
    let ranges_t1 = simulate_lidar_ranges(
        &truth_t1,
        sensor_pose_1,
        angle_min,
        angle_inc,
        num_beams,
        range_max,
        0.15,
    );
    let scan_t1 = LidarScan2D::new(
        sensor_pose_1,
        angle_min,
        angle_inc,
        0.25,
        range_max,
        ranges_t1,
    );
    grid.apply_input(&scan_t1);
    // The dynamic blocker face at x=23, y=24 must be marked occupied.
    assert!(!grid.is_point_free(Vec2::new(23.2, 24.0), 0.5));

    // Frame 2: zero-copy LidarScan2DRef from a stack-allocated fixed DMA buffer clears the
    // departed blocker via free-space ray tracing while keeping the central pillar!
    let mut dma_buffer = [f64::INFINITY; 360];
    let ranges_t2 = simulate_lidar_ranges(
        &truth_t2,
        sensor_pose_1,
        angle_min,
        angle_inc,
        num_beams,
        range_max,
        0.15,
    );
    dma_buffer.copy_from_slice(&ranges_t2);
    // Inject a couple of corrupted readings into the DMA buffer to verify zero-panic hardening.
    dma_buffer[0] = f64::NAN;
    dma_buffer[1] = -3.0;

    let scan_t2_ref = LidarScan2DRef::new(
        sensor_pose_1,
        angle_min,
        angle_inc,
        0.25,
        range_max,
        &dma_buffer,
    );
    grid.apply_input(&scan_t2_ref);

    // Also observe the central pillar from the right-hand side so all faces are mapped.
    let sensor_pose_2 = Pose2D::new(38.0, 15.0, PI);
    let ranges_right = simulate_lidar_ranges(
        &truth_t2,
        sensor_pose_2,
        angle_min,
        angle_inc,
        num_beams,
        range_max,
        0.15,
    );
    let scan_right = LidarScan2DRef::new(
        sensor_pose_2,
        angle_min,
        angle_inc,
        0.25,
        range_max,
        &ranges_right,
    );
    grid.apply_input(&scan_right);

    // Free-ray clearing removed the departed blocker in the upper corridor.
    assert!(grid.is_point_free(Vec2::new(25.0, 24.5), 1.0));
    // Central pillar face remains occupied.
    assert!(!grid.is_point_free(Vec2::new(22.2, 15.0), 0.5));

    // Precompute Euclidean disk inflation for O(1) collision checks during RRT planning.
    let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);
    grid.precompute_inflation(vehicle.collision_radius);
    assert_eq!(grid.inflated_radius(), Some(vehicle.collision_radius));

    let mut cfg = PlannerConfig::new(vehicle, grid.bounds());
    cfg.d_min = 2.0;
    cfg.d_max = 5.5;
    cfg.max_iterations = 6_000;
    cfg.seed = 42;

    let start = Pose2D::new(5.0, 15.0, 0.0);
    let goal = Pose2D::new(45.0, 15.0, 0.0);
    let result = BSplineRrtPlanner::new(cfg)
        .plan(start, goal, &grid)
        .expect("should plan through live LIDAR occupancy grid");

    verify_c2_plan(&result, start, goal, &vehicle, &grid);

    // Generate dynamically feasible velocity-profiled trajectory.
    let vel_cfg = VelocityProfileConfig {
        max_speed: 8.0,
        max_lon_accel: 2.0,
        max_lon_decel: 3.0,
        max_lat_accel: 2.0,
        max_steering_rate: Some(0.5),
        ..VelocityProfileConfig::default()
    };
    let traj = generate_velocity_profile(&result.spline, &vehicle, &vel_cfg);
    assert!(traj.total_time() > 0.0);
    assert!(traj.max_speed() <= vel_cfg.max_speed + 1e-6);
    assert!(traj.max_abs_lat_accel() <= vel_cfg.max_lat_accel + 1e-3);
}

#[test]
fn point_cloud_and_grid_free_point_obstacle_map_planning() {
    let bounds = Bounds2D::new(0.0, 0.0, 50.0, 30.0);

    // Simulated radar / stereo depth returns expressed in sensor frame, then transformed to world.
    let mut local_cloud = PointCloud2D::new();
    for i in 0..=16 {
        let y = -4.0 + i as f64 * 0.5;
        local_cloud.push(Vec2::new(15.0, y));
        local_cloud.push(Vec2::new(17.0, y));
    }
    // Malformed sensor returns are silently filtered out.
    local_cloud.push(Vec2::new(f64::NAN, 0.0));
    local_cloud.push(Vec2::new(5.0, f64::INFINITY));

    let sensor_pose = Pose2D::new(10.0, 15.0, 0.0);
    let world_cloud = local_cloud.transform(sensor_pose);
    assert_eq!(world_cloud.len(), 34);

    // Build a grid-free KD-tree-backed collision map directly from the point cloud.
    let point_map = PointObstacleMap::from_point_cloud(&world_cloud, 0.4).with_bounds(bounds);
    assert_eq!(point_map.bounds(), Some(bounds));

    let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);
    let mut cfg = PlannerConfig::new(vehicle, bounds);
    cfg.d_min = 2.0;
    cfg.d_max = 5.5;
    cfg.seed = 17;

    let start = Pose2D::new(5.0, 15.0, 0.0);
    let goal = Pose2D::new(45.0, 15.0, 0.0);
    let result = BSplineRrtPlanner::new(cfg)
        .plan(start, goal, &point_map)
        .expect("should plan directly on KD-tree PointObstacleMap without any grid");

    verify_c2_plan(&result, start, goal, &vehicle, &point_map);
    // Ensure the planned path truly detoured around the radar cluster at x in [25, 27], y in [11, 19].
    assert!(result.stats.pruned_arc_length > start.position().distance(goal.position()) + 0.5);
}

#[test]
fn composite_map_fuses_live_lidar_grid_with_static_hd_keepout_zones() {
    let bounds = Bounds2D::new(0.0, 0.0, 60.0, 40.0);
    let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);

    // Layer 1: Static HD-map keep-out zones (e.g., restricted island + polygon barrier).
    let mut static_zones = ObstacleSet::new().with_bounds(bounds);
    static_zones.add_polygon(Polygon2D::new(vec![
        Vec2::new(26.0, 22.0),
        Vec2::new(34.0, 22.0),
        Vec2::new(34.0, 38.0),
        Vec2::new(26.0, 38.0),
    ]));
    static_zones.add_circle(Circle2D::new(Vec2::new(45.0, 12.0), 3.0));

    // Layer 2: Live LIDAR occupancy grid detecting a parked obstacle blocking the lower lane.
    let mut lidar_truth = ObstacleSet::new().with_bounds(bounds);
    lidar_truth.add_box(Box2D::new(26.0, 2.0, 34.0, 14.0));

    let sensor_pose = Pose2D::new(15.0, 10.0, 0.0);
    let num_beams = 360;
    let angle_inc = 2.0 * PI / num_beams as f64;
    let ranges = simulate_lidar_ranges(
        &lidar_truth,
        sensor_pose,
        -PI,
        angle_inc,
        num_beams,
        30.0,
        0.15,
    );
    let scan = LidarScan2DRef::new(sensor_pose, -PI, angle_inc, 0.2, 30.0, &ranges);

    let mut live_grid = OccupancyGrid2D::new_empty(Vec2::new(0.0, 0.0), 0.5, 120, 80);
    live_grid.apply_input(&scan);
    live_grid.precompute_inflation(vehicle.collision_radius);

    // Fuse static HD map + live LIDAR occupancy grid via CompositeMap.
    let fused = CompositeMap::new()
        .with_map(static_zones)
        .with_map(live_grid);
    assert_eq!(fused.len(), 2);
    assert_eq!(fused.bounds(), Some(bounds));

    let mut cfg = PlannerConfig::new(vehicle, bounds);
    cfg.d_min = 2.0;
    cfg.d_max = 5.5;
    cfg.max_iterations = 8_000;
    cfg.seed = 33;

    let start = Pose2D::new(6.0, 18.0, 0.0);
    let goal = Pose2D::new(54.0, 22.0, 0.0);
    let result = BSplineRrtPlanner::new(cfg)
        .plan(start, goal, &fused)
        .expect("should route through middle gap respecting both LIDAR and static keep-out layers");

    verify_c2_plan(&result, start, goal, &vehicle, &fused);
}

#[test]
fn custom_user_map_input_feeds_grid_and_point_map_into_planner() {
    /// Example external perception feed (e.g., V2X / ultrasonic ring detections).
    struct V2xObstacleFeed {
        centers: Vec<Vec2>,
    }

    impl MapInput for V2xObstacleFeed {
        fn for_each_obstacle_point(&self, f: &mut dyn FnMut(Vec2)) {
            for &c in &self.centers {
                // Emit a small cluster around each reported V2X obstacle center.
                for dx in [-0.5, 0.0, 0.5] {
                    for dy in [-0.5, 0.0, 0.5] {
                        f(Vec2::new(c.x + dx, c.y + dy));
                    }
                }
            }
        }
    }

    let bounds = Bounds2D::new(0.0, 0.0, 45.0, 25.0);
    let feed = V2xObstacleFeed {
        centers: vec![
            Vec2::new(22.0, 10.5),
            Vec2::new(22.0, 12.5),
            Vec2::new(22.0, 14.5),
        ],
    };

    let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);
    let start = Pose2D::new(5.0, 12.5, 0.0);
    let goal = Pose2D::new(40.0, 12.5, 0.0);

    // 1. Feed custom MapInput into OccupancyGrid2D.
    let mut grid = OccupancyGrid2D::new_empty(Vec2::new(0.0, 0.0), 0.5, 90, 50);
    grid.apply_input(&feed);
    grid.precompute_inflation(vehicle.collision_radius);

    let mut cfg = PlannerConfig::new(vehicle, bounds);
    cfg.d_min = 1.8;
    cfg.d_max = 5.0;
    cfg.seed = 91;

    let res_grid = BSplineRrtPlanner::new(cfg.clone())
        .plan(start, goal, &grid)
        .expect("should plan through grid populated by custom MapInput");
    verify_c2_plan(&res_grid, start, goal, &vehicle, &grid);

    // 2. Feed the exact same custom MapInput directly into grid-free PointObstacleMap.
    let pt_map = PointObstacleMap::from_input(&feed, 0.35).with_bounds(bounds);
    let res_pts = BSplineRrtPlanner::new(cfg)
        .plan(start, goal, &pt_map)
        .expect("should plan through PointObstacleMap populated by custom MapInput");
    verify_c2_plan(&res_pts, start, goal, &vehicle, &pt_map);
}

#[test]
fn backwards_compatible_top_level_aliases_still_work() {
    use bspline_rrt::{CollisionChecker, CompositeCollisionChecker};

    let bounds = Bounds2D::new(0.0, 0.0, 20.0, 20.0);
    let mut obs = ObstacleSet::new().with_bounds(bounds);
    obs.add_box(Box2D::new(8.0, 8.0, 12.0, 12.0));

    let composite = CompositeCollisionChecker::new().with_checker(obs);
    let checker: &dyn CollisionChecker = &composite;
    assert!(!checker.is_point_free(Vec2::new(10.0, 10.0), 0.5));
    assert!(checker.is_point_free(Vec2::new(3.0, 3.0), 0.5));
}
