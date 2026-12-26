# Enhancements & Embedded Architecture Notes

This document details the mathematical findings, robotics/numerical hardening, decoupled map/plan architecture, and embedded engineering design built on top of:

> M. Elbanhawi, M. Simic, and R. Jazar, *"Randomized Bidirectional B-Spline Parameterization Motion Planning,"* IEEE Transactions on Intelligent Transportation Systems, 2015 (DOI: `10.1109/TITS.2015.2477355`).

Every planner enhancement is configurable via `PlannerConfig`, and `PlannerConfig::paper_faithful(vehicle, bounds)` toggles them off to closely match the baseline Algorithm 1 from the paper.

---

## 1. Proof Erratum Fixed in Equation (6)

In the IEEE proof of Equation (6), the denominator polynomial was typeset with `- 4u + 1` inside the `- 2u^2(...)` parentheses:

```text
Proof text:  ... - 2 u^2 (r cos(alpha) - 3 - 4 u + 1)
Exact math:  ... - 2 u^2 (r cos(alpha) - 3) - 4 u + 1
```

Moving `- 4u + 1` outside the parentheses yields:

$$k(u) = \frac{2 r u (u - 1) \sin\alpha}{3 L \left(u^4 (r^2 - 2 r \cos\alpha + 1) + 4 u^3 (r \cos\alpha - 1) - 2 u^2 (r \cos\alpha - 3) - 4 u + 1\right)^{3/2}}$$

To avoid catastrophic floating-point cancellation at small interior angles $\alpha$ or extreme leg-length ratios $r \in [10^{-3}, 10^3]$, the denominator is evaluated in the algebraically identical non-negative sum-of-squares form:

$$a^2 + b^2 - 2ab\cos\alpha = \left((a - b) + 2 b \sin^2\frac{\alpha}{2}\right)^2 + (b\sin\alpha)^2$$

which matches exact De Boor curvature to full `f64` precision across all $(L, r, \alpha, u)$.

---

## 2. Mathematical & Planning Enhancements

### 2.1 Strict Global Curvature Bound (`CurvatureBoundMode::StrictGlobal`)
- **Gap in baseline**: Equation (6) gives the exact curvature of a standalone *both-ends-clamped* 5-point cubic B-spline (`[0, 0, 0, 0, 0.5, 1, 1, 1, 1]`). When $K \ge 4$ waypoints are combined into a **single global clamped uniform cubic B-spline** with midpoint insertion:
  - Interior turning segments ($1 \le i \le K - 3$) use the *uniform* cubic B-spline basis (`[0, 1, 2, 3, 4, 5, 6, 7, 8]`), whose closed-form first-span curvature is:
    $$k_{\text{unif},1}(t) = \frac{16 r t \sin\alpha}{L \left((2 - t^2)^2 + r^2 t^4 - 2 r t^2 (2 - t^2) \cos\alpha\right)^{3/2}}, \quad t \in [0, 1]$$
    with span 2 given by symmetry $(L, r, t) \mapsto (rL, 1/r, 1 - t)$, and exact analytical peak solving $5 A x^2 + 2 B x - C = 0$ ($x = t^2$) via Citardauq's cancellation-free quadratic formula.
  - The first and last turning segments use *one-sided clamped* knot vectors (`[0,0,0,0,1,2,3,4,5]` and `[0,1,2,3,4,5,5,5,5]`), evaluated via exact closed-form expressions (`curvature_left_clamped_span0` / `curvature_left_clamped_span1`) and analytical/hinted peak finding.
  - For a symmetric $90^\circ$ turn ($r = 1$), the uniform interior peak curvature is **exactly $1.5\times$** higher than Equation (6).
- **Enhancement**: `CurvatureBoundMode::StrictGlobal` (default) evaluates the exact worst-case peak curvature over all four knot configurations (uniform interior, left-clamped, right-clamped, and both-clamped Eq. 6), mathematically guaranteeing $|k(u)| \le k_{\max}$ everywhere on the final global $C^2$ spline—even after `Prune` deletes neighboring nodes.

### 2.2 Exact Clamped Cubic B-Spline Arc Collision Verification (Zero-Alloc)
- **Gap in baseline**: Checking only straight control-polygon segments `q_near -> q_new` misses obstacles protruding into the smoothed inner corner, and checking only uniform interior arcs underestimates inward deviation at clamped first/last boundary corners.
- **Enhancement**: When `config.check_spline_arc_collision = true` (default), `Extend`, `Join`, `choose_best_parent`, and `Prune` verify the exact boundary-aware turning arc (`TurnArcClamping::{Uniform, StartClamped, EndClamped, BothClamped}`) via `SplineCollisionExt::is_clamped_turn_arc_free`, which evaluates De Boor points directly on the stack via `try_for_each_clamped_turn_arc_point` with **zero heap allocations** and immediate short-circuiting. Final candidate verification uses dense sampling (`(len * 32).max(400)`) to prevent chord-sagitta grazing misses on long pruned spans.

### 2.3 Wrapped & Weighted Heading Metric
- **Enhancement**: `config.wrap_heading_metric = true` replaces the raw $|\theta_{\text{rand}} - \theta_i|$ branch-cut discontinuity in Equation (7) with shortest wrapped angular difference $|\operatorname{wrap}(\theta_{\text{rand}} - \theta_i)| \in [0, \pi]$ scaled by `config.heading_weight`.

### 2.4 Exact Boundary-Heading Enforcement
- **Enhancement**: With `config.enforce_boundary_headings = true` (default), lead-in and lead-out anchors along $\theta_{\text{start}}$ and $\theta_{\text{goal}}$ are seeded and protected during `Prune`, guaranteeing exact terminal headings and zero terminal curvature (straight wheels at start and goal).

### 2.5 2D KD-Tree Spatial Index (`KdTree2D`)
- Dynamic auto-rebalancing 2D KD-tree with exact pruning for the full position + heading metric (Eq. 7), bulk `O(N log N)` construction (`from_points`), $k$-NN / radius queries, and **zero-allocation** existence queries (`any_within_radius`, `any_within_segment`) powering grid-free point-cloud collision maps.

### 2.6 Narrow-Passage Bridge-Test Sampling & Anytime Informed Optimization
- Mixes configurable Bridge-Test narrow-passage sampling (`bridge_test_probability`, default `0.10`) with uniform Voronoi-biased exploration, optional greedy multi-step `Join`, RRT\*-style local parent selection, Informed RRT\* prolate-ellipse refinement (`anytime_iterations > 0`) minimizing `arc_length + curvature_cost_weight * integral(k^2 ds)`, and multi-pass farthest-first `Prune` shortcutting.

### 2.7 Exact Analytical Longitudinal Speed Profiler (`plan::trajectory`)
- `generate_velocity_profile` computes a time-optimal forward–backward velocity profile respecting:
  - Cruise speed $v \le v_{\max}$
  - Lateral acceleration $v^2 |k(s)| \le a_{\text{lat,max}}$
  - Longitudinal acceleration/braking $a_{\text{lon}} \in [-a_{\text{decel}}, a_{\text{accel}}]$
  - Exact analytical steering-rate limit $|\dot{\phi}| \le \dot{\phi}_{\max}$ via `CubicBSpline::max_abs_curvature_rate_ds(u)`, taking the maximum of both one-sided third-derivative limits $c'''(u^-)$ and $c'''(u^+)$ across every $C^2$ interior knot jump.
  - Exact constant-acceleration time integration $\Delta t = 2 \Delta s / (v_i + v_{i+1})$ from rest without artificial low-speed bias (using `min_integration_speed` solely when both endpoints are identically zero).

### 2.8 Multi-Circle & Oriented Bounding Box Vehicle Footprints (`VehicleFootprint`)
- **Gap in baseline**: Approximating an elongated car with a single rear-axle circle of diameter $1.5 W$ (or a circumscribing circle) is overly conservative in narrow corridors and tight parking bays.
- **Enhancement**: `VehicleFootprint` adds `MultiCircle` (with `VehicleFootprint::from_rectangle(length, width, rear_overhang, num_circles)` computing exact minimal-radius overlapping disks) and `OrientedBox` (exact perimeter edges + inscribed core capsule + strictly interior corner-fill disks). `SplineCollisionExt` evaluates oriented footprints along `try_for_each_clamped_turn_arc_pose` and `CubicBSpline::heading(u)` with zero heap allocations, accounting for backward goal-tree edge orientation so asymmetric front/rear overhangs always face true travel direction.

### 2.9 Full Nonholonomic Bi-RRT\* Tree Rewiring (`enable_rewiring`)
- **Gap in baseline**: Local parent selection only optimizes the incoming parent of a newly inserted node without improving existing suboptimal tree branches passing nearby.
- **Enhancement**: When `config.enable_rewiring = true` (default; disabled in `paper_faithful`), `rewire_neighbors` evaluates nearby nodes within `d_max` after every extension, re-parenting a node to `new_idx` whenever doing so strictly reduces cumulative cost (guaranteeing cycle-freedom), passes curvature and spline-arc checks at `new_idx`, AND preserves curvature and spline-arc feasibility across **every existing outgoing child edge** of the rewired node. `SearchTree::rewire_node` updates parent/child adjacency lists, synchronizes the KD-tree heading via `KdTree2D::update_heading`, and iteratively propagates the cost reduction down the entire descendant subtree.

### 2.10 Quintic ($p = 5$, $C^4$) B-Spline Support (`QuinticBSpline`)
- **Gap in baseline**: Cubic ($p = 3$, $C^2$) B-splines have continuous curvature $k(s)$ but piecewise-constant jumps in third derivative $c'''(u)$ and curvature derivative $dk/ds$ at interior knots.
- **Enhancement**: Added `QuinticBSpline` (`DEGREE = 5`, generalized stack-allocated De Boor for `degree <= 5`) with `insert_quintic_subdivisions` (providing 4 collinear boundary control points so $k(0) = dk/ds(0) = k(1) = dk/ds(1) = 0$), analytical `jerk(u)` and continuous `curvature_rate_ds(u)` across every interior knot, `PlanResult::to_quintic_spline()`, zero-alloc `SplineCollisionExt::is_quintic_spline_footprint_free`, and `generate_quintic_velocity_profile`.

### 2.11 Reverse & Cusp Maneuvers (`plan::cusp`)
- **Gap in baseline**: Forward-only B-spline trees cannot plan parallel parking, reverse bay entry, or 3-point turns in spaces narrower than $2 \rho_{\min}$.
- **Enhancement**: Added `CuspPlanner`, `MultiGearPlan`, `GearSegment`, `MotionDirection::{Forward, Reverse}`, and `MultiGearTrajectory` in `src/plan/cusp.rs`. Reverse segments plan cleanly via `VehicleFootprint::reversed()` (180° body-frame reflection so asymmetric overhangs remain exact at vehicle nose heading $\theta + \pi$) and inverted steering sign $\phi = \operatorname{atan}(-W k_{\text{travel}})$. Multi-gear trajectory generation strictly enforces zero velocity (`signed_speed == 0`) and optional shift dwell time at every cusp.

### 2.12 Bayesian Log-Odds Probabilistic Occupancy Grid (`LogOddsConfig`)
- **Gap in baseline**: Hard binary ray-clearing flips cells immediately on a single spurious LIDAR return or specular outlier.
- **Enhancement**: `OccupancyGrid2D` supports optional lazy Bayesian log-odds tracking via `with_log_odds` / `enable_log_odds`, `raytrace_log_odds` (zero-allocation Liang–Barsky + Bresenham), and `apply_lidar_scan_log_odds`. Transient single-frame noise stays below `occupied_threshold` while persistent obstacles converge smoothly and clear cleanly when free-space rays pass through vacated cells, synchronizing automatically with `CollisionMap` queries and cached Euclidean inflation.

### 2.13 Incremental Replanning (`ReplanSession` — ERRT + Subtree Pruning)
- **Gap in baseline**: Dynamic obstacle updates forced discarding both bidirectional search trees and replanning from scratch on every map tick.
- **Enhancement**: Added `ReplanSession` and `ReplanResult` (`src/plan/rrt/replan.rs`) plus `SearchTree::prune_invalid` (`src/plan/rrt/tree.rs`):
  - **Fast-path reuse**: If the current `C^2` spline remains collision-free in the updated map, returns immediately with zero iterations (`reused_existing_plan = true`).
  - **Incremental subtree pruning**: BFS from each tree root retains all collision-free connected branches, compacts surviving nodes, preserves heading anchors, and rebuilds synchronized `KdTree2D` indices.
  - **Warm-started repair & receding horizon**: Attempts immediate reconnection between surviving trees before growing with an ERRT waypoint-cache bias (`with_waypoint_cache_bias`), and supports `update_start` / `update_goal` to keep the opposite tree and waypoint cache alive as the vehicle progresses.

### 2.14 `#![no_std]` + `alloc` Support & Optional Zero-Dependency `svg` / `json` Exporters
- **Gap in baseline**: Embedded Cortex-M / RISC-V controllers and WASM targets without `std` could not compile the crate, and debugging/visualization required ad-hoc plotting scripts.
- **Enhancement**:
  - **Cargo feature flags**: `default = ["std"]`, `std`, `svg`, and `json` — still **zero external dependencies**.
  - **True `no_std` + `alloc`**: Enabled `#![cfg_attr(not(feature = "std"), no_std)]` with `extern crate alloc;`, `core::error::Error` for `PlanError`, and a pure-Rust IEEE-754 `f64` math fallback module (`src/math.rs`, accurate to `< 1e-14` vs `std`) compiled solely when `not(feature = "std")`.
  - **Zero-dependency `svg` module (`feature = "svg"`)**: `SvgRenderer`, `SvgConfig`, `render_plan_svg`, and `render_multi_gear_svg` emit standalone `<svg>` documents showing `ObstacleSet`, `OccupancyGrid2D` (with Bayesian log-odds opacity), cubic & quintic B-splines, multi-gear forward/reverse segments with cusp diamonds, and oriented `VehicleFootprint` outlines.
  - **Zero-dependency `json` module (`feature = "json"`)**: `plan_result_to_json`, `trajectory_to_json`, `multi_gear_plan_to_json`, and `multi_gear_trajectory_to_json` emit deterministic RFC-8259 JSON telemetry strings compatible with both `std` and `no_std + alloc`.

---

## 3. Decoupled Map Architecture & Sensor Ingestion (`crate::map`)

To support embedded robotics stacks where perception and motion planning run as independent subsystems (often on different RTOS tasks or update rates), maps and planning are strictly separated:

1. **Strict Dependency Direction (`crate::plan -> crate::map -> crate::geometry / crate::kdtree`)**:
   - `crate::map` has **zero imports** from `crate::plan`, `crate::vehicle`, or `crate::rng`.
   - `CollisionMap` exposes only geometric/spatial predicates (`is_point_free`, `is_segment_free`, `is_polyline_free`, `bounds`).
   - Spline-specific collision checks (`is_turn_arc_free`, `is_clamped_turn_arc_free`, `is_spline_free`, `is_quintic_spline_free`, `is_pose_footprint_free`, `is_spline_footprint_free`, `is_quintic_spline_footprint_free`) live in `crate::plan::SplineCollisionExt`, implemented generically for `T: CollisionMap + ?Sized`.

2. **Uniform Sensor-to-Map Ingestion (`crate::map::sensor`)**:
   - **`MapInput` trait**: Any external perception source implements `for_each_obstacle_point(&self, f: &mut dyn FnMut(Vec2))` (and optionally overrides `apply_to_grid` for free-space ray clearing) to populate `OccupancyGrid2D`, `PointCloud2D`, or `PointObstacleMap` uniformly.
   - **`LidarScan2D` & Zero-Copy `LidarScan2DRef<'a>`**: Projects 2D polar range scans from an arbitrary sensor mounting `Pose2D` into world space. `LidarScan2DRef<'a>` borrows `&'a [f64]` directly from static/DMA ring buffers with zero copying. Supports binary hit/clear updates (`clear_free_rays`) as well as Bayesian log-odds integration (`OccupancyGrid2D::apply_lidar_scan_log_odds`), handling ROS-style `+inf` max-range no-returns.
   - **`PointCloud2D` & Grid-Free `PointObstacleMap`**: Allows planning directly on LIDAR, radar, or stereo-depth obstacle clouds via a balanced `KdTree2D` without allocating a raster grid.
   - **`CompositeMap`**: Fuses heterogeneous `CollisionMap` layers (e.g., live LIDAR `OccupancyGrid2D` + static HD-map `ObstacleSet` keep-out polygons).

---

## 4. Embedded & Real-Time Firmware Design Considerations

| Concern | Implementation Strategy |
| --- | --- |
| **`#![no_std]` + `alloc` targets** | Disable default features (`--no-default-features`) to compile without `std`, using `core::error::Error`, `alloc`, and the built-in zero-dependency IEEE-754 `f64` software math fallback (`src/math.rs`). Both `svg` and `json` features work in `no_std + alloc` too. |
| **Hot-loop heap allocations** | `SplineCollisionExt::is_clamped_turn_arc_free`, `is_clamped_turn_arc_footprint_free`, `is_turn_arc_free`, `is_spline_free`, `is_spline_footprint_free`, `is_quintic_spline_footprint_free`, `CubicBSpline::curvature_energy`, `QuinticBSpline::curvature_energy`, `KdTree2D::any_within_radius`, `KdTree2D::any_within_segment`, `OccupancyGrid2D::raytrace_ray`, and `OccupancyGrid2D::raytrace_log_odds` all execute with **zero heap allocations**. |
| **Periodic sensor refresh** | `OccupancyGrid2D` retains its internal `inflated_cells`, `log_odds`, and Euclidean disk `inflation_offsets` buffers across `clear()` and live `apply_input()` / `apply_lidar_scan_log_odds()` updates, achieving **zero steady-state allocations** in periodic 10–50 Hz LIDAR update loops. `precompute_inflation_into` also supports caller-managed double-buffered ping-pong memory. |
| **Bounded ray-tracing work** | `OccupancyGrid2D::raytrace_ray` and `raytrace_log_odds` apply Liang–Barsky slab clipping against the grid AABB before stepping with integer Bresenham, strictly bounding loop iterations to `<= width + height` even if an untrusted range reading lies kilometers outside the grid. |
| **Untrusted sensor hardening** | `LidarScan2DRef`, `LidarScan2D`, `PointCloud2D`, `OccupancyGrid2D::world_to_cell`, and all `CollisionMap` implementations guard against `NaN`, `+/-inf`, negative ranges/radii, empty slices, and inverted scan metadata without panicking (failing safe as colliding on corrupted query poses). |
| **Determinism & zero deps** | Pure Rust (`std` or `no_std + alloc`), zero external crates, deterministic `Xoshiro256++` PRNG seeded via `PlannerConfig::seed`, ensuring bit-for-bit reproducible trajectories for regression replay and SIL/HIL certification. |

---

## 5. Roadmap Status

All 6 planned roadmap enhancements have been implemented:

- [x] **Multi-Circle & Oriented Bounding Box Footprints** (`VehicleFootprint::{MultiCircle, OrientedBox}`, `VehicleFootprint::from_rectangle`)
- [x] **Full Nonholonomic Bi-RRT\* Tree Rewiring** (`PlannerConfig::{enable_rewiring, rewire_max_neighbors}`, `SearchTree::rewire_node`)
- [x] **Quintic ($p = 5$, $C^4$) B-Spline Support** (`QuinticBSpline`, `PlanResult::to_quintic_spline`, `generate_quintic_velocity_profile`)
- [x] **Reverse & Cusp Maneuvers** (`CuspPlanner`, `MultiGearPlan`, `MultiGearTrajectory`, `VehicleFootprint::reversed`)
- [x] **Log-Odds Probabilistic `OccupancyGrid2D` & Incremental Replanning** (`LogOddsConfig`, `raytrace_log_odds`, `ReplanSession`, `SearchTree::prune_invalid`)
- [x] **`#![no_std]` + `alloc` Support & Optional Zero-Dependency `svg` / `json` Feature Flags** (`default = ["std"]`, `svg`, `json`)


