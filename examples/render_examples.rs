//! Generates standalone SVG visualizations of `bspline-rrt` motion plans into `docs/images/`.
//!
//! Run with:
//! ```bash
//! cargo run --release --features svg --example render_examples
//! ```

use std::f64::consts::FRAC_PI_2;
use std::fs;
use std::path::Path;

use bspline_rrt::svg::{SvgConfig, SvgRenderer};
use bspline_rrt::{
    BSplineRrtPlanner, BicycleModel, Bounds2D, Box2D, Circle2D, CuspPlanner, CuspPlannerConfig,
    LidarScan2DRef, LogOddsConfig, MotionDirection, ObstacleSet, OccupancyGrid2D, PlannerConfig,
    Polygon2D, Pose2D, ReplanSession, Vec2, VehicleFootprint,
};

fn base_svg_config() -> SvgConfig {
    SvgConfig {
        width_px: 840.0,
        height_px: 520.0,
        padding_px: 38.0,
        spline_samples: 240,
        background: "#f8fafc",
        show_waypoints: true,
        show_raw_waypoints: false,
    }
}

fn render_cluttered_scene(out_dir: &Path) {
    let bounds = Bounds2D::new(0.0, 0.0, 60.0, 36.0);
    let mut obstacles = ObstacleSet::new().with_bounds(bounds);
    obstacles.add_box(Box2D::new(16.0, 14.0, 24.0, 30.0));
    obstacles.add_box(Box2D::new(34.0, 5.0, 42.0, 21.0));
    obstacles.add_circle(Circle2D::new(Vec2::new(28.0, 8.5), 3.0));
    obstacles.add_polygon(Polygon2D::new(vec![
        Vec2::new(46.0, 22.0),
        Vec2::new(52.0, 24.0),
        Vec2::new(50.0, 31.0),
        Vec2::new(44.0, 28.0),
    ]));

    let vehicle = BicycleModel::from_max_curvature(0.35, 2.6, 1.0);
    let mut config = PlannerConfig::new(vehicle, bounds);
    config.d_min = 2.5;
    config.d_max = 5.5;
    config.anytime_iterations = 250;
    config.seed = 42;

    let start = Pose2D::new(5.0, 18.0, 0.0);
    let goal = Pose2D::new(55.0, 15.0, 0.0);
    let plan = BSplineRrtPlanner::new(config)
        .plan(start, goal, &obstacles)
        .expect("cluttered scene plan");
    let quintic = plan.to_quintic_spline();

    let cfg = SvgConfig {
        show_raw_waypoints: true,
        ..base_svg_config()
    };
    let mut renderer = SvgRenderer::new(bounds, cfg);
    renderer
        .add_obstacle_set(&obstacles)
        .add_plan_result(&plan)
        .add_quintic_spline(&quintic, "#059669", 2.2)
        .add_title("Cluttered Scene: C2 Cubic vs. C4 Quintic B-Spline (Bi-RRT* + Informed Opt)")
        .add_legend(&[
            ("C2 Cubic Spline", "#2563eb"),
            ("C4 Quintic Spline", "#059669"),
            ("Pruned Control Poly", "#64748b"),
            ("Start / Goal", "#16a34a"),
        ]);

    fs::write(out_dir.join("cluttered_scene.svg"), renderer.finish()).expect("write cluttered SVG");
}

fn render_footprint_corridor(out_dir: &Path) {
    let bounds = Bounds2D::new(0.0, 0.0, 60.0, 30.0);
    let mut obstacles = ObstacleSet::new().with_bounds(bounds);
    obstacles.add_box(Box2D::new(24.0, 0.0, 34.0, 13.3));
    obstacles.add_box(Box2D::new(24.0, 16.7, 34.0, 30.0));

    let obb_fp = VehicleFootprint::oriented_box(4.5, 1.8, 0.9);
    let vehicle = BicycleModel::from_max_curvature(0.35, 2.7, 1.0).with_footprint(obb_fp);
    let mut config = PlannerConfig::new(vehicle, bounds);
    config.d_min = 2.0;
    config.d_max = 5.5;
    config.bridge_test_probability = 0.2;
    config.anytime_iterations = 120;
    config.max_iterations = 6_000;
    config.seed = 29;

    let start = Pose2D::new(6.0, 9.0, 0.0);
    let goal = Pose2D::new(50.0, 21.0, 0.0);
    let plan = BSplineRrtPlanner::new(config)
        .plan(start, goal, &obstacles)
        .expect("corridor OBB plan");

    let cfg = SvgConfig {
        show_waypoints: false,
        ..base_svg_config()
    };
    let mut renderer = SvgRenderer::new(bounds, cfg);
    renderer.add_obstacle_set(&obstacles);

    // Stamp oriented chassis outlines along the path to visualize swept clearance.
    let stamps = 10usize;
    for i in 0..=stamps {
        let u = i as f64 / stamps as f64;
        let p = plan.spline.position(u);
        let pose = Pose2D::new(p.x, p.y, plan.spline.heading(u));
        renderer.add_vehicle_footprint(pose, &obb_fp, "#0284c7");
    }

    renderer
        .add_plan_result(&plan)
        .add_title(
            "Narrow 3.4 m Corridor with Exact Oriented-Box Chassis Footprint (4.5 m x 1.8 m)",
        )
        .add_legend(&[
            ("C2 Rear-Axle Spline", "#2563eb"),
            ("Swept Chassis Footprint", "#0284c7"),
            ("Start", "#16a34a"),
            ("Goal", "#dc2626"),
        ]);

    fs::write(out_dir.join("footprint_corridor.svg"), renderer.finish())
        .expect("write corridor SVG");
}

fn render_reverse_parking(out_dir: &Path) {
    let bounds = Bounds2D::new(0.0, 0.0, 42.0, 30.0);
    let mut obstacles = ObstacleSet::new().with_bounds(bounds);
    obstacles.add_box(Box2D::new(0.0, 0.0, 17.0, 14.0));
    obstacles.add_box(Box2D::new(23.0, 0.0, 42.0, 14.0));

    let fp = VehicleFootprint::from_rectangle(4.2, 1.8, 0.8, 3);
    let obb = VehicleFootprint::oriented_box(4.2, 1.8, 0.8);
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
        .plan(start, goal, &obstacles)
        .expect("reverse parking cusp plan");

    let mut renderer = SvgRenderer::new(bounds, base_svg_config());
    renderer.add_obstacle_set(&obstacles);

    // Stamp chassis along each gear leg with color matching Forward / Reverse gear.
    for seg in &plan.segments {
        let color = match seg.direction {
            MotionDirection::Forward => "#2563eb",
            MotionDirection::Reverse => "#ea580c",
        };
        for i in 0..=4 {
            let u = i as f64 / 4.0;
            renderer.add_vehicle_footprint(seg.vehicle_pose(u), &obb, color);
        }
    }

    renderer
        .add_multi_gear_plan(&plan)
        .add_title(
            "Dead-End Reverse Bay Parking: Forward Pull-Past + Zero-Velocity Cusp + Reverse Entry",
        )
        .add_legend(&[
            ("Forward Leg", "#2563eb"),
            ("Reverse Leg", "#ea580c"),
            ("Zero-Speed Cusp", "#9333ea"),
            ("Start / Goal", "#16a34a"),
        ]);

    fs::write(out_dir.join("reverse_parking.svg"), renderer.finish()).expect("write parking SVG");
}

fn render_lidar_log_odds_replan(out_dir: &Path) {
    let bounds = Bounds2D::new(0.0, 0.0, 50.0, 30.0);
    let mut grid = OccupancyGrid2D::new_empty(Vec2::new(0.0, 0.0), 0.5, 100, 60)
        .with_log_odds(LogOddsConfig::default());

    // Static corridor walls sensed by LIDAR frames.
    grid.mark_box(Box2D::new(15.0, 0.0, 21.0, 9.0));
    grid.mark_box(Box2D::new(31.0, 21.0, 37.0, 30.0));
    grid.precompute_inflation(0.9);

    let vehicle = BicycleModel::new(2.7, 30.0_f64.to_radians()).with_collision_radius(0.9);
    let mut config = PlannerConfig::new(vehicle, bounds);
    config.d_min = 3.0;
    config.d_max = 6.0;
    config.anytime_iterations = 80;
    config.seed = 202605;

    let start = Pose2D::new(4.0, 15.0, 0.0);
    let goal = Pose2D::new(46.0, 15.0, 0.0);

    let mut session = ReplanSession::new(config, start, goal);
    let initial = session.plan_initial(&grid).expect("initial LIDAR plan");

    // Simulate a dynamic obstacle appearing right across the active path via 4 LIDAR frames.
    let mid = initial.spline.position(0.5);
    let sensor = Pose2D::new(mid.x - 10.0, mid.y, 0.0);
    let mut ranges = [f64::INFINITY; 17];
    for (i, r) in ranges.iter_mut().enumerate() {
        let angle = -0.32 + i as f64 * 0.04;
        if angle.abs() <= 0.22 {
            *r = 10.0 / angle.cos();
        }
    }
    let scan = LidarScan2DRef::new(sensor, -0.32, 0.04, 0.2, 25.0, &ranges);
    for _ in 0..4 {
        grid.apply_lidar_scan_log_odds(&scan);
    }
    grid.mark_box(Box2D::new(
        mid.x - 1.5,
        mid.y - 2.5,
        mid.x + 1.5,
        mid.y + 2.5,
    ));
    grid.precompute_inflation(0.9);

    let repaired = session
        .replan(&grid)
        .expect("incremental replan around new LIDAR obstacle");

    let cfg = SvgConfig {
        show_waypoints: false,
        ..base_svg_config()
    };
    let mut renderer = SvgRenderer::new(bounds, cfg);
    renderer.add_occupancy_grid(&grid);

    // Draw the invalidated original spline as a dashed gray polyline for comparison.
    let old_pts: Vec<Vec2> = (0..=120)
        .map(|i| initial.spline.position(i as f64 / 120.0))
        .collect();
    renderer
        .add_polyline(&old_pts, "#94a3b8", 2.2, true)
        .add_plan_result(&repaired.plan)
        .add_title(
            "Bayesian Log-Odds LIDAR Grid + Incremental ReplanSession Around Dynamic Obstacle",
        )
        .add_legend(&[
            ("Repaired C2 Spline", "#2563eb"),
            ("Invalidated Prior Path", "#94a3b8"),
            ("Occupied Grid Cells", "#1e293b"),
            ("Start / Goal", "#16a34a"),
        ]);

    fs::write(out_dir.join("lidar_log_odds_replan.svg"), renderer.finish())
        .expect("write replan SVG");
}

fn main() {
    let out_dir = Path::new("docs/images");
    fs::create_dir_all(out_dir).expect("create docs/images");

    render_cluttered_scene(out_dir);
    render_footprint_corridor(out_dir);
    render_reverse_parking(out_dir);
    render_lidar_log_odds_replan(out_dir);

    println!("Exported 4 SVG visualizations to {}/", out_dir.display());
}
