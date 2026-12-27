# `bspline-rrt`

A pure-Rust, zero-dependency implementation of **Randomized Bidirectional B-Spline Parameterization Motion Planning** for car-like nonholonomic vehicles:

> M. Elbanhawi, M. Simic, and R. Jazar, *"Randomized Bidirectional B-Spline Parameterization Motion Planning,"* IEEE Transactions on Intelligent Transportation Systems, 2015. DOI: `10.1109/TITS.2015.2477355`.

This crate implements the complete paper algorithm—coupled kinematic bicycle model, midpoint-inserted $C^2$ cubic B-spline paths, closed-form 5-point curvature checking, continuous reachable-cone steering (`New_Node`), bidirectional tree growth and BVP connection (`Join`), and `Prune` shortcutting—architected with strict separation between **Maps** (`crate::map`) and **Planning** (`crate::plan`) for embedded and real-time robotics firmware.

---

## Visual Examples

All diagrams below are generated directly by this crate's zero-dependency `svg` exporter (`cargo run --release --features svg --example render_examples`):

| Cluttered Scene ($C^2$ Cubic vs. $C^4$ Quintic) | Narrow 3.4 m Corridor (Exact `OrientedBox` Footprint) |
| :---: | :---: |
| ![Cluttered scene cubic vs quintic spline](docs/images/cluttered_scene.svg) | ![Narrow corridor with oriented box footprint](docs/images/footprint_corridor.svg) |
| **Dead-End Reverse Bay Parking (`CuspPlanner`)** | **Bayesian Log-Odds LIDAR Grid + Incremental Replan** |
| ![Reverse bay parking cusp maneuver](docs/images/reverse_parking.svg) | ![Log-odds LIDAR occupancy grid and incremental replan](docs/images/lidar_log_odds_replan.svg) |

---

## Architecture: Decoupled Maps & Planning

```text
  Sensors (2D LIDAR, Radar, Depth, Ultrasonic, V2X)
                       │  implements MapInput
                       ▼
  ┌──────────────────────────────────────────────────────────┐
  │  crate::map  (depends ONLY on geometry & kdtree)         │
  │  • CollisionMap trait                                    │
  │  • OccupancyGrid2D (ray-traced updates, O(1) inflation)  │
  │  • ObstacleSet (Box2D, Circle2D, Polygon2D)              │
  │  • PointObstacleMap (grid-free KD-tree point cloud map)  │
  │  • CompositeMap (fuses live grids + static HD-map zones) │
  │  • LidarScan2D / LidarScan2DRef (zero-copy DMA slices)   │
  └──────────────────────────┬───────────────────────────────┘
                             │  &dyn CollisionMap
                             ▼
  ┌──────────────────────────────────────────────────────────┐
  │  crate::plan                                             │
  │  • SplineCollisionExt (zero-alloc B-spline checks)       │
  │  • BSplineRrtPlanner (bidirectional RRT + anytime opt)   │
  │  • CubicBSpline (C^2 clamped midpoint-inserted spline)   │
  │  • Curvature bounds (StrictGlobal & PaperEq6)            │
  │  • Trajectory velocity profiler (lat/lon/steering-rate)  │
  └──────────────────────────────────────────────────────────┘
```

- **`crate::map`** has **zero imports** from `crate::plan`, B-splines, curvature, or vehicle models—perception teams and embedded firmware can build or swap map representations without pulling in planning internals.
- **`crate::plan`** consumes environment geometry strictly through `&dyn CollisionMap`, adding zero-allocation spline arc collision verification via the [`SplineCollisionExt`] extension trait.

---

## Key Features

- **Zero external dependencies & `#![no_std]` + `alloc`**: Compiles with `default = ["std"]` or bare-metal `--no-default-features` (built-in pure-Rust IEEE-754 `f64` math fallback), deterministic `Xoshiro256++` PRNG, bounded-work loops, and fail-safe handling of untrusted/non-finite sensor inputs.
- **Guaranteed $C^2$ cubic & $C^4$ quintic B-spline paths**: Clamped midpoint-inserted `CubicBSpline` ($C^2$) plus one-call upgrade to `QuinticBSpline` ($p = 5, C^4$, continuous curvature derivative $dk/ds$ and zero terminal steering velocity).
- **Dual curvature bound modes**:
  - `CurvatureBoundMode::StrictGlobal` *(default)*: Exact worst-case bound over all uniform & clamped interior/boundary knot spans of the global B-spline, guaranteeing $|k(u)| \le k_{\max}$ everywhere on the final curve.
  - `CurvatureBoundMode::PaperEq6`: Exact Equation (6) from the paper (with the proof parenthesis erratum fixed).
- **Exact vehicle footprints & multi-gear cusp maneuvers**:
  - Stack-allocated `Copy` `VehicleFootprint` supporting `SingleCircle`, `MultiCircle` (`from_rectangle` minimal-radius disk cover), and `OrientedBox`.
  - `CuspPlanner` for forward/reverse multi-gear parking and 3-point turns with exact zero-velocity gear-shift cusps and `VehicleFootprint::reversed()`.
- **Sensor-agnostic map ingestion (`crate::map::sensor`)**:
  - `LidarScan2D` and zero-copy borrowed `LidarScan2DRef<'a>` (accepting `&'a [f64]` DMA/ring buffers) with Liang-Barsky-clipped integer Bresenham ray-tracing (both binary free-space clearing and Bayesian `LogOddsConfig` probabilistic updates).
  - `MapInput` trait for plugging in any sensor (LIDAR, radar, depth cameras, ultrasonic rings, V2X feeds).
  - `PointCloud2D` and grid-free `PointObstacleMap` backed by a balanced `KdTree2D` with zero-allocation $O(\log N)$ point/segment collision queries.
  - `OccupancyGrid2D` with reusable internal inflation & log-odds buffers (`precompute_inflation` / `precompute_inflation_into`) for zero steady-state heap allocations in periodic real-time map refreshes.
  - `CompositeMap` to fuse live sensor maps with static geometric `ObstacleSet` keep-out zones (`Box2D`, `Circle2D`, `Polygon2D`).
- **Spatial indexing, nonholonomic Bi-RRT\* rewiring & incremental replanning**:
  - Exact 2D `KdTree2D` supporting admissible pruning under the position + heading metric (Eq. 7) as well as $k$-NN, radius, and zero-alloc existence queries.
  - Full nonholonomic Bi-RRT\* subtree rewiring (`enable_rewiring`), Bridge-Test narrow-passage sampling, greedy multi-step `Join`, Informed RRT\* ellipsoidal refinement, curvature-energy cost $\int k(s)^2\,ds$, and multi-pass `Prune` shortcutting.
  - `ReplanSession` for dynamic environments: zero-iteration fast-path spline reuse, BFS subtree pruning on map updates, ERRT waypoint-cache bias, and receding-horizon `update_start` / `update_goal`.
- **Longitudinal speed profiler & optional SVG / JSON export**:
  - Forward–backward time-optimal `Trajectory` & `MultiGearTrajectory` generators respecting cruise speed, lateral acceleration ($v^2 |k| \le a_{\text{lat,max}}$), longitudinal accel/decel, and exact analytical steering-rate bounds $|\dot{\phi}| \le \dot{\phi}_{\max}$.
  - Optional zero-dependency `svg` (`SvgRenderer`, `render_plan_svg`, `render_multi_gear_svg`) and `json` (`plan_result_to_json`, `trajectory_to_json`, `multi_gear_plan_to_json`, `multi_gear_trajectory_to_json`) feature flags.

---

## Cargo Features

| Feature | Default | Description |
| --- | :---: | --- |
| `std` | Yes | Uses Rust `std` hardware/libm float intrinsics. Disable with `--no-default-features` for `#![no_std]` + `alloc` builds. |
| `svg` | No | Zero-dependency standalone SVG visualization renderer (`bspline_rrt::svg`), works in both `std` and `no_std + alloc`. |
| `json` | No | Zero-dependency RFC-8259 JSON telemetry exporter (`bspline_rrt::json`), works in both `std` and `no_std + alloc`. |

---

## Quick Start

### 1. Geometric Map + Velocity-Profiled Trajectory

```rust
use bspline_rrt::{
    generate_velocity_profile, BSplineRrtPlanner, BicycleModel, Bounds2D, Box2D, ObstacleSet,
    PlannerConfig, Pose2D, VelocityProfileConfig,
};

fn main() {
    let bounds = Bounds2D::new(0.0, 0.0, 60.0, 40.0);
    let mut obstacles = ObstacleSet::new().with_bounds(bounds);
    obstacles.add_box(Box2D::new(24.0, 10.0, 34.0, 30.0));

    // k_max = 0.4 m^-1, wheelbase = 2.5 m, bounding circle radius = 1.0 m
    let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);

    // Use PlannerConfig::paper_faithful(vehicle, bounds) to reproduce the 2015 paper closely.
    let mut config = PlannerConfig::new(vehicle, bounds);
    config.anytime_iterations = 200; // Optional anytime Informed RRT* refinement

    let planner = BSplineRrtPlanner::new(config);
    let start = Pose2D::new(5.0, 20.0, 0.0);
    let goal = Pose2D::new(55.0, 20.0, 0.0);

    let result = planner.plan(start, goal, &obstacles).expect("feasible path");
    println!(
        "Planned C2 path: length = {:.2} m, max |k| = {:.4} m^-1 (limit {:.4})",
        result.stats.pruned_arc_length,
        result.stats.max_curvature,
        vehicle.max_curvature(),
    );

    let traj = generate_velocity_profile(
        &result.spline,
        &vehicle,
        &VelocityProfileConfig::default(),
    );
    println!(
        "Trajectory duration = {:.2} s, max |a_lat| = {:.2} m/s^2",
        traj.total_time(),
        traj.max_abs_lat_accel(),
    );
}
```

### 2. Live 2D LIDAR (`LidarScan2DRef`) -> `OccupancyGrid2D` -> `BSplineRrtPlanner`

```rust
use bspline_rrt::map::{LidarScan2DRef, OccupancyGrid2D};
use bspline_rrt::plan::{BSplineRrtPlanner, PlannerConfig};
use bspline_rrt::{BicycleModel, Pose2D, Vec2};

let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);
let mut grid = OccupancyGrid2D::new_empty(Vec2::new(0.0, 0.0), 0.5, 100, 60);

// Zero-copy borrowed scan directly from an embedded DMA / ring buffer:
let dma_ranges: [f64; 3] = [14.0, 12.5, f64::INFINITY];
let scan = LidarScan2DRef::new(
    Pose2D::new(5.0, 15.0, 0.0),
    -0.25, // angle_min (rad)
    0.25,  // angle_increment (rad)
    0.2,   // range_min (m)
    30.0,  // range_max (m)
    &dma_ranges,
);

// Updates grid with free-space ray clearing + obstacle hits (zero heap allocations).
grid.apply_input(&scan);
// Reuses internal inflation & offset buffers after the first frame (zero steady-state allocs).
grid.precompute_inflation(vehicle.collision_radius);

let planner = BSplineRrtPlanner::new(PlannerConfig::new(vehicle, grid.bounds()));
let plan = planner
    .plan(Pose2D::new(5.0, 15.0, 0.0), Pose2D::new(45.0, 15.0, 0.0), &grid)
    .expect("collision-free path");
```

### 3. Custom Perception Feed (`MapInput`) & Grid-Free `PointObstacleMap`

```rust
use bspline_rrt::map::{MapInput, PointObstacleMap};
use bspline_rrt::{Bounds2D, Vec2};

struct RadarFrame {
    detections: [Vec2; 2],
}

impl MapInput for RadarFrame {
    fn for_each_obstacle_point(&self, f: &mut dyn FnMut(Vec2)) {
        for &pt in &self.detections {
            f(pt);
        }
    }
}

let radar = RadarFrame {
    detections: [Vec2::new(20.0, 10.0), Vec2::new(21.0, 11.0)],
};
let bounds = Bounds2D::new(0.0, 0.0, 50.0, 30.0);
// Plan directly on a KD-tree point map without allocating a raster grid:
let map = PointObstacleMap::from_input(&radar, 0.4).with_bounds(bounds);
```

### 4. Exporting Paths & Obstacles as SVG (`--features svg`)

```rust
use bspline_rrt::svg::{SvgConfig, SvgRenderer};

let mut renderer = SvgRenderer::new(bounds, SvgConfig::default());
renderer
    .add_obstacle_set(&obstacles) // or .add_occupancy_grid(&grid)
    .add_plan_result(&plan)       // or .add_multi_gear_plan(&mg_plan)
    .add_quintic_spline(&plan.to_quintic_spline(), "#059669", 2.2)
    .add_title("Planned C2 & C4 B-Spline Trajectory");
std::fs::write("docs/images/plan.svg", renderer.finish()).unwrap();
```

To regenerate all four diagrams shown above:

```bash
cargo run --release --features svg --example render_examples
```

---

## Module Layout

| Module | Purpose |
| --- | --- |
| `src/geometry.rs` | `Vec2`, `Pose2D` (`transform_point`, `compose`), `Bounds2D` (`union`, `intersection`), angle wrapping, segment distances |
| `src/math.rs` | Pure-Rust IEEE-754 `f64` math fallback compiled only when `not(feature = "std")` |
| `src/vehicle.rs` | `BicycleModel` (Eq. 1a/1b) and stack-allocated `VehicleFootprint` (`SingleCircle`, `MultiCircle`, `OrientedBox`) |
| `src/kdtree.rs` | Dynamic balanced 2D KD-tree with exact Eq. (7) pruning, `update_heading`, bulk `from_points`, and zero-alloc `any_within_radius` / `any_within_segment` |
| `src/map/mod.rs` | `CollisionMap` trait (zero dependency on `plan`) and map re-exports |
| `src/map/shapes.rs` | `ObstacleSet`, `Box2D`, `Circle2D`, `Polygon2D` |
| `src/map/grid.rs` | `OccupancyGrid2D` with clipped Bresenham `raytrace_ray`, Bayesian `LogOddsConfig` / `raytrace_log_odds`, `clear`, and reusable-buffer inflation |
| `src/map/composite.rs` | `CompositeMap` fusing heterogeneous `CollisionMap` layers |
| `src/map/sensor.rs` | `MapInput` trait, `LidarScan2D`, zero-copy `LidarScan2DRef`, `PointCloud2D`, and KD-tree-backed `PointObstacleMap` |
| `src/plan/mod.rs` | `SplineCollisionExt` (zero-alloc cubic/quintic/footprint arc & curve collision checks) and planning re-exports |
| `src/plan/bspline.rs` | Midpoint & quintic subdivisions, clamped uniform knots, zero-alloc De Boor (`p <= 5`), `CubicBSpline`, `QuinticBSpline`, analytical `|dk/ds|` |
| `src/plan/curvature.rs` | Cancellation-free Eq. (6) + `StrictGlobal` analytical/hybrid peak curvature bounds and $\alpha_{\min}$ solver |
| `src/plan/cusp.rs` | `CuspPlanner`, `MultiGearPlan`, `GearSegment`, `MotionDirection`, `MultiGearTrajectory` |
| `src/plan/rrt/` | `BSplineRrtPlanner` & `ReplanSession` (`config`, `tree`, `sampler`, `prune`, `replan`, `result`) consuming `&dyn CollisionMap` |
| `src/plan/trajectory.rs` | Forward–backward longitudinal speed profiler (`Trajectory`, `VelocityProfileConfig`, cubic & quintic profiling) |
| `src/rng.rs` | Deterministic `Xoshiro256++` PRNG |
| `src/svg.rs` | *(feature `svg`)* Zero-dependency standalone SVG renderer (`SvgRenderer`, `render_plan_svg`, `render_multi_gear_svg`) |
| `src/json.rs` | *(feature `json`)* Zero-dependency RFC-8259 JSON telemetry exporter |

---

## Running Tests & Verification

```bash
cargo test --all-features
cargo test --release --all-features
cargo test --no-default-features --release
cargo check --no-default-features --features svg,json --lib
cargo clippy --all-targets --all-features -- -D warnings
cargo clippy --no-default-features --features svg,json --lib -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features
```

See [`ENHANCEMENTS.md`](./ENHANCEMENTS.md) for a detailed mathematical, algorithmic, and embedded architecture breakdown.

