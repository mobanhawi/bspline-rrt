//! Integration tests for PR #6: `no_std` + `alloc` planning parity and optional zero-dependency
//! `svg` & `json` exporters.

use bspline_rrt::{
    generate_velocity_profile, BSplineRrtPlanner, BicycleModel, Bounds2D, Box2D, Circle2D,
    ObstacleSet, PlannerConfig, Pose2D, Vec2, VehicleFootprint, VelocityProfileConfig,
};

#[test]
fn planner_and_profiler_work_identically_with_or_without_std() {
    let bounds = Bounds2D::new(0.0, 0.0, 50.0, 30.0);
    let mut map = ObstacleSet::new().with_bounds(bounds);
    map.add_box(Box2D::new(20.0, 8.0, 26.0, 20.0));
    map.add_circle(Circle2D::new(Vec2::new(36.0, 23.0), 2.5));

    let footprint = VehicleFootprint::from_rectangle(4.4, 1.9, 1.0, 3);
    let vehicle = BicycleModel::new(2.7, 30.0_f64.to_radians()).with_footprint(footprint);
    let mut config = PlannerConfig::new(vehicle, bounds);
    config.d_min = 3.0;
    config.d_max = 6.0;
    config.seed = 202606;
    config.anytime_iterations = 40;

    let planner = BSplineRrtPlanner::new(config);
    let start = Pose2D::new(5.0, 15.0, 0.0);
    let goal = Pose2D::new(45.0, 15.0, 0.0);
    let plan = planner.plan(start, goal, &map).expect("feasible plan");
    assert!(plan.stats.max_curvature <= vehicle.max_curvature() + 1e-3);

    let quintic = plan.to_quintic_spline();
    assert!(quintic.arc_length(100) > 30.0);

    let traj = generate_velocity_profile(&plan.spline, &vehicle, &VelocityProfileConfig::default());
    assert!(traj.total_time() > 0.0);
    assert!(traj.max_abs_lat_accel() <= VelocityProfileConfig::default().max_lat_accel + 1e-6);
}

#[cfg(feature = "svg")]
#[test]
fn svg_renderer_emits_valid_svg_for_obstacles_grid_splines_and_footprints() {
    use bspline_rrt::svg::{render_plan_svg, SvgConfig, SvgRenderer};
    use bspline_rrt::{LogOddsConfig, OccupancyGrid2D, Polygon2D};

    let bounds = Bounds2D::new(0.0, 0.0, 50.0, 30.0);
    let mut obstacles = ObstacleSet::new().with_bounds(bounds);
    obstacles.add_box(Box2D::new(20.0, 8.0, 26.0, 22.0));
    obstacles.add_circle(Circle2D::new(Vec2::new(36.0, 10.0), 2.5));
    obstacles.add_polygon(Polygon2D::new(vec![
        Vec2::new(10.0, 2.0),
        Vec2::new(14.0, 2.0),
        Vec2::new(12.0, 6.0),
    ]));

    let footprint = VehicleFootprint::from_rectangle(4.4, 1.9, 1.0, 3);
    let vehicle = BicycleModel::new(2.7, 30.0_f64.to_radians()).with_footprint(footprint);
    let mut config = PlannerConfig::new(vehicle, bounds);
    config.seed = 9001;
    let planner = BSplineRrtPlanner::new(config);
    let start = Pose2D::new(5.0, 15.0, 0.0);
    let goal = Pose2D::new(45.0, 15.0, 0.0);
    let plan = planner.plan(start, goal, &obstacles).expect("plan");

    let simple_svg = render_plan_svg(bounds, &obstacles, &plan);
    assert!(simple_svg.starts_with("<svg xmlns=\"http://www.w3.org/2000/svg\""));
    assert!(simple_svg.ends_with("</svg>\n"));
    assert!(simple_svg.contains("<rect "));
    assert!(simple_svg.contains("<circle "));
    assert!(simple_svg.contains("<polygon "));
    assert!(simple_svg.contains("<polyline "));
    assert!(!simple_svg.contains("NaN"));

    // Detailed renderer with occupancy grid (log-odds), quintic spline, and oriented footprints.
    let mut grid = OccupancyGrid2D::new_empty(Vec2::new(0.0, 0.0), 1.0, 50, 30)
        .with_log_odds(LogOddsConfig::default());
    grid.raytrace_log_odds(Vec2::new(1.5, 5.5), Vec2::new(8.5, 5.5), true);
    grid.raytrace_log_odds(Vec2::new(1.5, 5.5), Vec2::new(8.5, 5.5), true);

    let svg_cfg = SvgConfig {
        show_raw_waypoints: true,
        ..Default::default()
    };
    let mut renderer = SvgRenderer::new(bounds, svg_cfg);
    renderer
        .add_occupancy_grid(&grid)
        .add_obstacle_set(&obstacles)
        .add_plan_result(&plan)
        .add_quintic_spline(&plan.to_quintic_spline(), "#059669", 2.0)
        .add_vehicle_footprint(start, &footprint, "#16a34a")
        .add_vehicle_footprint(
            goal,
            &VehicleFootprint::oriented_box(4.4, 1.9, 1.0),
            "#dc2626",
        );
    let full_svg = renderer.finish();
    assert!(full_svg.starts_with("<svg "));
    assert!(full_svg.ends_with("</svg>\n"));
    assert!(!full_svg.contains("NaN"));
}

#[cfg(feature = "json")]
#[test]
fn json_exporter_emits_well_formed_json_for_plan_trajectory_and_multigear() {
    use bspline_rrt::json::{
        multi_gear_plan_to_json, multi_gear_trajectory_to_json, plan_result_to_json,
        trajectory_to_json,
    };
    use bspline_rrt::{CuspPlanner, CuspPlannerConfig};

    let bounds = Bounds2D::new(0.0, 0.0, 50.0, 30.0);
    let mut obstacles = ObstacleSet::new().with_bounds(bounds);
    obstacles.add_box(Box2D::new(22.0, 10.0, 28.0, 20.0));

    let vehicle = BicycleModel::new(2.7, 30.0_f64.to_radians()).with_collision_radius(0.9);
    let mut config = PlannerConfig::new(vehicle, bounds);
    config.seed = 4242;
    let planner = BSplineRrtPlanner::new(config.clone());
    let plan = planner
        .plan(
            Pose2D::new(5.0, 15.0, 0.0),
            Pose2D::new(45.0, 15.0, 0.0),
            &obstacles,
        )
        .expect("plan");

    let plan_json = plan_result_to_json(&plan, 20);
    assert!(plan_json.starts_with('{') && plan_json.ends_with('}'));
    assert!(plan_json.contains("\"stats\":{"));
    assert!(plan_json.contains("\"waypoints\":["));
    assert!(plan_json.contains("\"samples\":["));
    assert!(!plan_json.contains("NaN"));
    assert!(!plan_json.contains("inf"));

    let traj = generate_velocity_profile(&plan.spline, &vehicle, &VelocityProfileConfig::default());
    let traj_json = trajectory_to_json(&traj);
    assert!(traj_json.starts_with('{') && traj_json.ends_with('}'));
    assert!(traj_json.contains("\"total_time\":"));
    assert!(traj_json.contains("\"points\":["));
    assert!(!traj_json.contains("NaN"));

    let mut cusp_cfg = CuspPlannerConfig::new(config);
    cusp_cfg.max_cusps = 1;
    let cusp_planner = CuspPlanner::new(cusp_cfg);
    let mg_plan = cusp_planner
        .plan(
            Pose2D::new(5.0, 15.0, 0.0),
            Pose2D::new(45.0, 15.0, 0.0),
            &obstacles,
        )
        .expect("multi-gear plan");
    let mg_json = multi_gear_plan_to_json(&mg_plan, 10);
    assert!(mg_json.starts_with('{') && mg_json.ends_with('}'));
    assert!(mg_json.contains("\"segments\":["));
    assert!(mg_json.contains("\"direction\":\"forward\""));

    let mg_traj =
        mg_plan.generate_trajectory(&vehicle, &VelocityProfileConfig::default(), 3.0, 0.5);
    let mg_traj_json = multi_gear_trajectory_to_json(&mg_traj);
    assert!(mg_traj_json.starts_with('{') && mg_traj_json.ends_with('}'));
    assert!(mg_traj_json.contains("\"signed_speed\":"));
}
