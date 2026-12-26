//! 2D occupancy grid map backend with reusable-buffer Euclidean disk inflation and
//! zero-allocation ray-traced live updates.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(all(not(feature = "std"), not(test)))]
use crate::math::FloatExt;

use crate::geometry::{Bounds2D, Vec2};

use super::sensor::MapInput;
use super::shapes::Box2D;
use super::CollisionMap;

/// Computes the Euclidean disk cell-offset structuring element for `radius` (meters).
fn fill_inflation_offsets(resolution: f64, radius: f64, offsets: &mut Vec<(isize, isize)>) {
    offsets.clear();
    if !radius.is_finite() || radius <= 0.0 {
        return;
    }
    let r_cells = (radius / resolution).ceil() as isize;
    let r_sq_m = radius * radius;
    for dy in -r_cells..=r_cells {
        for dx in -r_cells..=r_cells {
            // Conservative cell-to-cell Euclidean distance check.
            let dist_x = (dx.abs() as f64 - 0.5).max(0.0) * resolution;
            let dist_y = (dy.abs() as f64 - 0.5).max(0.0) * resolution;
            if dist_x * dist_x + dist_y * dist_y <= r_sq_m {
                offsets.push((dx, dy));
            }
        }
    }
}

/// Liang-Barsky slab clipping of segment `a -> b` (`t in [0, 1]`) against `bounds`.
#[inline]
fn clip_segment_to_bounds(a: Vec2, b: Vec2, bounds: Bounds2D) -> Option<(f64, f64)> {
    let mut t0 = 0.0f64;
    let mut t1 = 1.0f64;
    let dx = b.x - a.x;
    let dy = b.y - a.y;

    let edges = [
        (-dx, a.x - bounds.min_x),
        (dx, bounds.max_x - a.x),
        (-dy, a.y - bounds.min_y),
        (dy, bounds.max_y - a.y),
    ];

    for (p, q) in edges {
        if p.abs() <= 1e-15 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    (t0 <= t1).then_some((t0, t1))
}

/// Bayesian log-odds parameters for probabilistic [`OccupancyGrid2D`] updates under noisy
/// LIDAR or radar measurements.
///
/// Each cell maintains a clamped log-odds score `l in [l_min, l_max]` related to occupancy
/// probability by `p = 1 / (1 + exp(-l))`, and is considered occupied in the binary collision
/// layer whenever `l >= occupied_threshold`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogOddsConfig {
    /// Positive log-odds increment added when a sensor beam hits a cell (default: `+0.85`).
    pub l_occ: f32,
    /// Negative log-odds decrement added along free cells traversed by a beam (default: `-0.40`).
    pub l_free: f32,
    /// Minimum clamped log-odds value (default: `-3.5`, `p ~= 0.029`).
    pub l_min: f32,
    /// Maximum clamped log-odds value (default: `+3.5`, `p ~= 0.971`).
    pub l_max: f32,
    /// Binary occupancy threshold (default: `+0.40`, `p ~= 0.599`).
    pub occupied_threshold: f32,
}

impl Default for LogOddsConfig {
    fn default() -> Self {
        Self {
            l_occ: 0.85,
            l_free: -0.40,
            l_min: -3.5,
            l_max: 3.5,
            occupied_threshold: 0.40,
        }
    }
}

/// 2D occupancy grid map backend (suitable for 2D LIDAR / SLAM / radar costmaps).
///
/// Cells are stored in row-major order (`index = row * width + col`) where:
/// - `col` maps to `+X`: `x = origin.x + (col + 0.5) * resolution`
/// - `row` maps to `+Y`: `y = origin.y + (row + 0.5) * resolution`
///
/// Call [`OccupancyGrid2D::with_precomputed_inflation`] or [`OccupancyGrid2D::precompute_inflation`]
/// to bake an exact Euclidean disk inflation mask for `O(1)` point collision queries during
/// planning. Internal inflation buffers and structuring-element offsets are retained across
/// [`Self::clear`] and live sensor updates so periodic real-time map refreshes run with zero
/// steady-state heap allocations.
#[derive(Debug, Clone)]
pub struct OccupancyGrid2D {
    origin: Vec2,
    resolution: f64,
    width: usize,
    height: usize,
    /// Raw occupancy (`true` = occupied).
    cells: Vec<bool>,
    /// Optional Bayesian log-odds buffer lazily enabled via [`Self::with_log_odds`].
    log_odds: Option<(LogOddsConfig, Vec<f32>)>,
    /// Reusable pre-inflated occupancy buffer (`len == width * height` once initialized).
    inflated_cells: Vec<bool>,
    /// Radius for which `inflated_cells` is currently valid, or `None` if invalidated.
    inflated_radius: Option<f64>,
    /// Cached structuring-element cell offsets to avoid reallocations on repeated inflation.
    inflation_offsets: Vec<(isize, isize)>,
    /// Radius corresponding to `inflation_offsets`.
    inflation_offsets_radius: Option<f64>,
    /// If `true`, points outside the grid bounds are treated as occupied (default: `true`).
    out_of_bounds_occupied: bool,
}

impl OccupancyGrid2D {
    /// Creates an occupancy grid from a boolean vector (`true` = occupied).
    ///
    /// # Panics
    /// Panics if `cells.len() != width * height`, `width == 0`, `height == 0`,
    /// `!origin.is_finite()`, or `resolution <= 0`.
    #[must_use]
    pub fn from_bools(
        origin: Vec2,
        resolution: f64,
        width: usize,
        height: usize,
        cells: Vec<bool>,
    ) -> Self {
        assert!(origin.is_finite(), "grid origin must be finite");
        assert!(width > 0 && height > 0, "grid dimensions must be positive");
        assert!(
            resolution.is_finite() && resolution > 0.0,
            "resolution must be finite and positive"
        );
        assert_eq!(
            cells.len(),
            width * height,
            "cells length must equal width * height"
        );
        Self {
            origin,
            resolution,
            width,
            height,
            cells,
            log_odds: None,
            inflated_cells: Vec::new(),
            inflated_radius: None,
            inflation_offsets: Vec::new(),
            inflation_offsets_radius: None,
            out_of_bounds_occupied: true,
        }
    }

    /// Creates an occupancy grid from byte costmap values (e.g., ROS `0..=100`, occupied if `>= threshold`).
    ///
    /// # Panics
    /// Panics under the same conditions as [`Self::from_bools`].
    #[must_use]
    pub fn from_u8(
        origin: Vec2,
        resolution: f64,
        width: usize,
        height: usize,
        data: &[u8],
        occupied_threshold: u8,
    ) -> Self {
        let cells = data.iter().map(|&v| v >= occupied_threshold).collect();
        Self::from_bools(origin, resolution, width, height, cells)
    }

    /// Creates an empty (all-free) occupancy grid.
    ///
    /// # Panics
    /// Panics if `width == 0`, `height == 0`, `!origin.is_finite()`, or `resolution <= 0`.
    #[must_use]
    pub fn new_empty(origin: Vec2, resolution: f64, width: usize, height: usize) -> Self {
        Self::from_bools(
            origin,
            resolution,
            width,
            height,
            vec![false; width * height],
        )
    }

    /// Parses an ASCII map where `'#'` / `'X'` / `'1'` are occupied and `'.'` / `' '` / `'0'` are free.
    ///
    /// Note: The first line in `ascii` corresponds to the **top** row (`row = height - 1`),
    /// matching standard visual layout (`+Y` pointing upward).
    ///
    /// # Panics
    /// Panics if `ascii` has no non-empty lines, has uneven row widths, or `resolution <= 0`.
    #[must_use]
    pub fn from_ascii(origin: Vec2, resolution: f64, ascii: &str) -> Self {
        let lines: Vec<&str> = ascii
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        assert!(!lines.is_empty(), "ASCII map must not be empty");
        let height = lines.len();
        let width = lines[0].chars().count();
        assert!(width > 0, "ASCII map width must be positive");
        let mut cells = vec![false; width * height];
        for (line_idx, line) in lines.iter().enumerate() {
            let row = height - 1 - line_idx;
            assert_eq!(
                line.chars().count(),
                width,
                "All rows in ASCII map must have equal width"
            );
            for (col, ch) in line.chars().enumerate() {
                cells[row * width + col] = matches!(ch, '#' | 'X' | 'x' | '1');
            }
        }
        Self::from_bools(origin, resolution, width, height, cells)
    }

    /// Configures whether queries outside grid bounds are considered occupied.
    #[must_use]
    pub fn with_out_of_bounds_occupied(mut self, occupied: bool) -> Self {
        self.out_of_bounds_occupied = occupied;
        self
    }

    /// Precomputes an inflated occupancy layer using an exact Euclidean disk structuring element
    /// of radius `radius` (meters) so subsequent queries at `radius` run in `O(1)`.
    #[must_use]
    pub fn with_precomputed_inflation(mut self, radius: f64) -> Self {
        self.precompute_inflation(radius);
        self
    }

    /// Builds (or rebuilds) the internal pre-inflated occupancy layer for `radius` (meters).
    ///
    /// Reuses existing internal cell and structuring-element buffers so repeated calls at the
    /// same `radius` (e.g., after live LIDAR updates) perform zero heap allocations.
    pub fn precompute_inflation(&mut self, radius: f64) {
        if !radius.is_finite() {
            return;
        }
        let clamped_r = radius.max(0.0);
        let total = self.width * self.height;
        self.inflated_cells.resize(total, false);

        if clamped_r <= 0.0 {
            self.inflated_cells.copy_from_slice(&self.cells);
            self.inflated_radius = Some(0.0);
            return;
        }

        let reuse_offsets = self
            .inflation_offsets_radius
            .is_some_and(|cached| (cached - clamped_r).abs() <= 1e-12);
        if !reuse_offsets {
            fill_inflation_offsets(self.resolution, clamped_r, &mut self.inflation_offsets);
            self.inflation_offsets_radius = Some(clamped_r);
        }

        self.inflated_cells.fill(false);
        Self::dilate_with_offsets(
            self.width,
            self.height,
            &self.cells,
            &self.inflation_offsets,
            &mut self.inflated_cells,
        );
        self.inflated_radius = Some(clamped_r);
    }

    /// Computes the Euclidean-disk inflated occupancy layer for `radius` (meters) into a
    /// caller-provided buffer `out` (reusing `out`'s existing capacity).
    ///
    /// Useful for embedded double-buffering patterns where a sensor task computes an updated
    /// inflated layer without mutating the planner's active grid.
    pub fn precompute_inflation_into(&self, radius: f64, out: &mut Vec<bool>) {
        let total = self.width * self.height;
        out.resize(total, false);
        if !radius.is_finite() || radius <= 0.0 {
            out.copy_from_slice(&self.cells);
            return;
        }
        out.fill(false);

        if self
            .inflation_offsets_radius
            .is_some_and(|cached| (cached - radius).abs() <= 1e-12)
        {
            Self::dilate_with_offsets(
                self.width,
                self.height,
                &self.cells,
                &self.inflation_offsets,
                out,
            );
            return;
        }

        let mut offsets = Vec::new();
        fill_inflation_offsets(self.resolution, radius, &mut offsets);
        Self::dilate_with_offsets(self.width, self.height, &self.cells, &offsets, out);
    }

    fn dilate_with_offsets(
        width: usize,
        height: usize,
        raw: &[bool],
        offsets: &[(isize, isize)],
        out: &mut [bool],
    ) {
        for row in 0..height {
            let row_offset = row * width;
            for col in 0..width {
                if raw[row_offset + col] {
                    for &(dx, dy) in offsets {
                        let nx = col as isize + dx;
                        let ny = row as isize + dy;
                        if nx >= 0 && ny >= 0 && (nx as usize) < width && (ny as usize) < height {
                            out[ny as usize * width + nx as usize] = true;
                        }
                    }
                }
            }
        }
    }

    /// Clears all cells to free (`false`) in place (and resets log-odds scores to `0.0` if enabled),
    /// invalidating the cached inflation layer while retaining allocated buffer capacity for
    /// zero-allocation reuse.
    pub fn clear(&mut self) {
        self.cells.fill(false);
        if let Some((_, ref mut lo)) = self.log_odds {
            lo.fill(0.0);
        }
        self.inflated_radius = None;
    }

    /// Enables Bayesian log-odds occupancy tracking with `config`, initializing log-odds scores
    /// from the current binary `cells` (`occupied_threshold` for occupied, `0.0` for free).
    pub fn enable_log_odds(&mut self, config: LogOddsConfig) {
        let mut lo = vec![0.0f32; self.width * self.height];
        for (dst, &occ) in lo.iter_mut().zip(self.cells.iter()) {
            if occ {
                *dst = config.occupied_threshold.clamp(config.l_min, config.l_max);
            }
        }
        self.log_odds = Some((config, lo));
    }

    /// Builder-style helper enabling Bayesian log-odds tracking with `config`.
    #[must_use]
    pub fn with_log_odds(mut self, config: LogOddsConfig) -> Self {
        self.enable_log_odds(config);
        self
    }

    /// Returns the active [`LogOddsConfig`] if log-odds mode is enabled.
    #[inline]
    #[must_use]
    pub fn log_odds_config(&self) -> Option<LogOddsConfig> {
        self.log_odds.as_ref().map(|(cfg, _)| *cfg)
    }

    /// Returns the log-odds score of cell `(col, row)`, or `0.0` if out of bounds or disabled.
    #[inline]
    #[must_use]
    pub fn cell_log_odds(&self, col: usize, row: usize) -> f32 {
        if col >= self.width || row >= self.height {
            return 0.0;
        }
        self.log_odds
            .as_ref()
            .map_or(0.0, |(_, lo)| lo[row * self.width + col])
    }

    /// Returns the posterior occupancy probability `p = 1 / (1 + exp(-l))` of cell `(col, row)`
    /// (defaults to `1.0` / `0.0` from binary occupancy when log-odds mode is disabled).
    #[inline]
    #[must_use]
    pub fn cell_probability(&self, col: usize, row: usize) -> f64 {
        if col >= self.width || row >= self.height {
            return if self.out_of_bounds_occupied {
                1.0
            } else {
                0.0
            };
        }
        match &self.log_odds {
            Some((_, lo)) => {
                let l = f64::from(lo[row * self.width + col]);
                1.0 / (1.0 + (-l).exp())
            }
            None => {
                if self.cells[row * self.width + col] {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }

    /// Applies a single Bayesian log-odds delta to cell `(col, row)`, clamping to `[l_min, l_max]`
    /// and updating the binary occupancy flag from `occupied_threshold`.
    ///
    /// Lazily initializes log-odds with [`LogOddsConfig::default`] if not yet enabled.
    pub fn update_cell_log_odds(&mut self, col: usize, row: usize, delta: f32) {
        if col >= self.width || row >= self.height || !delta.is_finite() {
            return;
        }
        if self.log_odds.is_none() {
            self.enable_log_odds(LogOddsConfig::default());
        }
        if let Some((cfg, ref mut lo)) = self.log_odds {
            let idx = row * self.width + col;
            let updated = (lo[idx] + delta).clamp(cfg.l_min, cfg.l_max);
            lo[idx] = updated;
            self.cells[idx] = updated >= cfg.occupied_threshold;
            self.inflated_radius = None;
        }
    }

    /// Marks cell `(col, row)` as occupied or free. Invalidates any cached inflation layer.
    pub fn set_cell(&mut self, col: usize, row: usize, occupied: bool) {
        if col < self.width && row < self.height {
            self.cells[row * self.width + col] = occupied;
            self.inflated_radius = None;
        }
    }

    /// Marks the cell containing world point `p` as occupied or free, returning `true` if `p`
    /// is finite and inside grid bounds.
    pub fn set_world_point(&mut self, p: Vec2, occupied: bool) -> bool {
        if let Some((col, row)) = self.world_to_cell(p) {
            self.cells[row * self.width + col] = occupied;
            self.inflated_radius = None;
            true
        } else {
            false
        }
    }

    /// Applies any generic [`MapInput`] sensor observation (e.g., [`super::LidarScan2D`],
    /// [`super::LidarScan2DRef`], [`super::PointCloud2D`], or custom firmware feed) to this grid.
    pub fn apply_input<I: MapInput + ?Sized>(&mut self, input: &I) {
        input.apply_to_grid(self);
    }

    /// Traces a single sensor ray from `origin` to `end` using clipped integer Bresenham traversal
    /// with zero heap allocations.
    ///
    /// - When `clear_free` is `true`, all cells along the clipped ray prior to the hit cell are
    ///   cleared to `false` (free).
    /// - When `mark_hit` is `true` and `end` falls inside the grid, the endpoint cell is marked
    ///   `true` (occupied).
    /// - Safely ignores non-finite endpoints and clips rays extending beyond grid bounds so loop
    ///   iterations are strictly bounded by `width + height`.
    pub fn raytrace_ray(&mut self, origin: Vec2, end: Vec2, mark_hit: bool, clear_free: bool) {
        if !origin.is_finite() || !end.is_finite() || (!mark_hit && !clear_free) {
            return;
        }
        if !clear_free {
            let _ = self.set_world_point(end, true);
            return;
        }

        let hit_cell = if mark_hit {
            self.world_to_cell(end)
        } else {
            None
        };

        let Some((t0, t1)) = clip_segment_to_bounds(origin, end, self.bounds()) else {
            return;
        };

        let p_enter = origin.lerp(end, t0);
        let p_exit = origin.lerp(end, t1);

        // If the segment only touches the outer max_x/max_y boundary at a single point
        // outside the half-open grid domain, do not modify interior border cells.
        if (t1 - t0).abs() <= 1e-15 && self.world_to_cell(p_enter).is_none() {
            return;
        }

        let (x0, y0) = self.world_to_clamped_cell(p_enter);
        let (x1, y1) = self.world_to_clamped_cell(p_exit);

        let mut x = x0 as isize;
        let mut y = y0 as isize;
        let tx = x1 as isize;
        let ty = y1 as isize;
        let dx = (tx - x).abs();
        let sx = if x < tx { 1 } else { -1 };
        let dy = -(ty - y).abs();
        let sy = if y < ty { 1 } else { -1 };
        let mut err = dx + dy;

        loop {
            let cell = (x as usize, y as usize);
            let idx = cell.1 * self.width + cell.0;
            self.cells[idx] = hit_cell == Some(cell);
            if x == tx && y == ty {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy && x != tx {
                err += dy;
                x += sx;
            }
            if e2 <= dx && y != ty {
                err += dx;
                y += sy;
            }
        }

        if let Some((hc, hr)) = hit_cell {
            self.cells[hr * self.width + hc] = true;
        }
        self.inflated_radius = None;
    }

    /// Traces a sensor ray from `origin` to `end` applying Bayesian log-odds updates with zero
    /// heap allocations: intermediate cells receive `l_free`, and the endpoint cell (when
    /// `mark_hit == true` and inside bounds) receives `l_occ`.
    ///
    /// Lazily enables log-odds with [`LogOddsConfig::default`] if not yet enabled.
    pub fn raytrace_log_odds(&mut self, origin: Vec2, end: Vec2, mark_hit: bool) {
        if !origin.is_finite() || !end.is_finite() {
            return;
        }
        if self.log_odds.is_none() {
            self.enable_log_odds(LogOddsConfig::default());
        }

        let hit_cell = if mark_hit {
            self.world_to_cell(end)
        } else {
            None
        };

        let Some((t0, t1)) = clip_segment_to_bounds(origin, end, self.bounds()) else {
            return;
        };
        let p_enter = origin.lerp(end, t0);
        let p_exit = origin.lerp(end, t1);
        if (t1 - t0).abs() <= 1e-15 && self.world_to_cell(p_enter).is_none() {
            return;
        }

        let (x0, y0) = self.world_to_clamped_cell(p_enter);
        let (x1, y1) = self.world_to_clamped_cell(p_exit);

        let Some((cfg, ref mut lo)) = self.log_odds else {
            return;
        };

        let mut x = x0 as isize;
        let mut y = y0 as isize;
        let tx = x1 as isize;
        let ty = y1 as isize;
        let dx = (tx - x).abs();
        let sx = if x < tx { 1 } else { -1 };
        let dy = -(ty - y).abs();
        let sy = if y < ty { 1 } else { -1 };
        let mut err = dx + dy;

        let mut hit_updated = false;
        loop {
            let cell = (x as usize, y as usize);
            let idx = cell.1 * self.width + cell.0;
            let delta = if hit_cell == Some(cell) {
                hit_updated = true;
                cfg.l_occ
            } else {
                cfg.l_free
            };
            let updated = (lo[idx] + delta).clamp(cfg.l_min, cfg.l_max);
            lo[idx] = updated;
            self.cells[idx] = updated >= cfg.occupied_threshold;
            if x == tx && y == ty {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy && x != tx {
                err += dy;
                x += sx;
            }
            if e2 <= dx && y != ty {
                err += dx;
                y += sy;
            }
        }

        if let Some((hc, hr)) = hit_cell {
            if !hit_updated {
                let idx = hr * self.width + hc;
                let updated = (lo[idx] + cfg.l_occ).clamp(cfg.l_min, cfg.l_max);
                lo[idx] = updated;
                self.cells[idx] = updated >= cfg.occupied_threshold;
            }
        }
        self.inflated_radius = None;
    }

    /// Integrates a 2D LIDAR scan into this occupancy grid using Bayesian log-odds updates
    /// (filtering out transient single-frame sensor outliers while tracking dynamic obstacles).
    pub fn apply_lidar_scan_log_odds(&mut self, scan: &super::sensor::LidarScan2DRef<'_>) {
        if !scan.sensor_pose.is_finite()
            || !scan.angle_min.is_finite()
            || !scan.angle_increment.is_finite()
            || !scan.range_min.is_finite()
            || !scan.range_max.is_finite()
            || scan.range_min < 0.0
            || scan.range_max <= scan.range_min
        {
            return;
        }
        let origin = scan.sensor_pose.position();
        for (i, &range) in scan.ranges.iter().enumerate() {
            let local_angle = scan.angle_min + i as f64 * scan.angle_increment;
            let world_angle = scan.sensor_pose.theta + local_angle;
            let dir = Vec2::from_angle(world_angle);
            if range.is_finite() && range >= scan.range_min && range <= scan.range_max {
                let hit = origin + dir * range;
                self.raytrace_log_odds(origin, hit, true);
            } else if range.is_infinite() && range.is_sign_positive() {
                let max_end = origin + dir * scan.range_max;
                self.raytrace_log_odds(origin, max_end, false);
            }
        }
    }

    #[inline]
    fn world_to_clamped_cell(&self, p: Vec2) -> (usize, usize) {
        let col = (((p.x - self.origin.x) / self.resolution).floor() as isize)
            .clamp(0, self.width as isize - 1) as usize;
        let row = (((p.y - self.origin.y) / self.resolution).floor() as isize)
            .clamp(0, self.height as isize - 1) as usize;
        (col, row)
    }

    /// Marks all cells overlapping world-space `Box2D` as occupied.
    pub fn mark_box(&mut self, bx: Box2D) {
        let grid_bounds = self.bounds();
        if bx.bounds.max_x < grid_bounds.min_x
            || bx.bounds.min_x > grid_bounds.max_x
            || bx.bounds.max_y < grid_bounds.min_y
            || bx.bounds.min_y > grid_bounds.max_y
        {
            return;
        }
        let min_col = (((bx.bounds.min_x - self.origin.x) / self.resolution).floor() as isize)
            .clamp(0, self.width as isize - 1) as usize;
        let max_col = (((bx.bounds.max_x - self.origin.x) / self.resolution).floor() as isize)
            .clamp(0, self.width as isize - 1) as usize;
        let min_row = (((bx.bounds.min_y - self.origin.y) / self.resolution).floor() as isize)
            .clamp(0, self.height as isize - 1) as usize;
        let max_row = (((bx.bounds.max_y - self.origin.y) / self.resolution).floor() as isize)
            .clamp(0, self.height as isize - 1) as usize;
        for row in min_row..=max_row {
            for col in min_col..=max_col {
                self.cells[row * self.width + col] = true;
            }
        }
        self.inflated_radius = None;
    }

    /// World-space origin `(min_x, min_y)` of cell `(0, 0)`.
    #[inline]
    #[must_use]
    pub fn origin(&self) -> Vec2 {
        self.origin
    }

    /// World-space bounding box covered by this occupancy grid.
    #[must_use]
    pub fn bounds(&self) -> Bounds2D {
        Bounds2D::new(
            self.origin.x,
            self.origin.y,
            self.origin.x + self.width as f64 * self.resolution,
            self.origin.y + self.height as f64 * self.resolution,
        )
    }

    /// Grid cell resolution in meters.
    #[inline]
    #[must_use]
    pub fn resolution(&self) -> f64 {
        self.resolution
    }

    /// Grid dimensions `(width, height)` in cells.
    #[inline]
    #[must_use]
    pub fn dimensions(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// Raw row-major occupancy slice (`true` = occupied).
    #[inline]
    #[must_use]
    pub fn raw_cells(&self) -> &[bool] {
        &self.cells
    }

    /// Radius for which the cached pre-inflated layer is currently valid, if any.
    #[inline]
    #[must_use]
    pub fn inflated_radius(&self) -> Option<f64> {
        self.inflated_radius
    }

    /// Returns the world-space center of cell `(col, row)`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn cell_center(&self, col: usize, row: usize) -> Option<Vec2> {
        if col < self.width && row < self.height {
            Some(Vec2::new(
                self.origin.x + (col as f64 + 0.5) * self.resolution,
                self.origin.y + (row as f64 + 0.5) * self.resolution,
            ))
        } else {
            None
        }
    }

    /// Converts world coordinates to grid cell `(col, row)`, returning `None` if out of bounds
    /// or non-finite.
    #[inline]
    #[must_use]
    pub fn world_to_cell(&self, p: Vec2) -> Option<(usize, usize)> {
        if !p.is_finite() {
            return None;
        }
        let fx = (p.x - self.origin.x) / self.resolution;
        let fy = (p.y - self.origin.y) / self.resolution;
        if !fx.is_finite() || !fy.is_finite() || fx < 0.0 || fy < 0.0 {
            return None;
        }
        let col = fx.floor() as usize;
        let row = fy.floor() as usize;
        if col < self.width && row < self.height {
            Some((col, row))
        } else {
            None
        }
    }

    /// Returns `true` if raw cell `(col, row)` is occupied, or `out_of_bounds_occupied` if out of range.
    #[inline]
    #[must_use]
    pub fn is_cell_occupied(&self, col: usize, row: usize) -> bool {
        if col < self.width && row < self.height {
            self.cells[row * self.width + col]
        } else {
            self.out_of_bounds_occupied
        }
    }

    #[inline]
    fn is_within_bounds_margin(&self, p: Vec2, radius: f64) -> bool {
        if !self.out_of_bounds_occupied {
            return true;
        }
        self.bounds()
            .shrunk(radius)
            .is_some_and(|inner| inner.contains(p))
    }
}

impl CollisionMap for OccupancyGrid2D {
    fn is_point_free(&self, p: Vec2, radius: f64) -> bool {
        if !p.is_finite() || !radius.is_finite() || radius < 0.0 {
            return false;
        }
        if !self.is_within_bounds_margin(p, radius) {
            return false;
        }

        // Fast path if an exact matching pre-inflated layer is available.
        if let Some(cached_r) = self.inflated_radius {
            if (cached_r - radius).abs() <= 1e-9 {
                if let Some((c, r)) = self.world_to_cell(p) {
                    return !self.inflated_cells[r * self.width + c];
                }
                if self.out_of_bounds_occupied || !self.bounds().expanded(radius).contains(p) {
                    return !self.out_of_bounds_occupied;
                }
            }
        }

        // Dynamic radius check over all in-bounds cells within the bounding box of disk `(p, radius)`.
        let min_col =
            (((p.x - radius - self.origin.x) / self.resolution).ceil() as isize - 1).max(0);
        let max_col = (((p.x + radius - self.origin.x) / self.resolution).floor() as isize)
            .min(self.width as isize - 1);
        let min_row =
            (((p.y - radius - self.origin.y) / self.resolution).ceil() as isize - 1).max(0);
        let max_row = (((p.y + radius - self.origin.y) / self.resolution).floor() as isize)
            .min(self.height as isize - 1);
        let r_sq = radius * radius;

        for row in min_row..=max_row {
            for col in min_col..=max_col {
                if self.cells[row as usize * self.width + col as usize] {
                    let cx0 = self.origin.x + col as f64 * self.resolution;
                    let cy0 = self.origin.y + row as f64 * self.resolution;
                    let cell_box =
                        Box2D::new(cx0, cy0, cx0 + self.resolution, cy0 + self.resolution);
                    if cell_box.distance_sq_to_point(p) <= r_sq {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn is_segment_free(&self, a: Vec2, b: Vec2, radius: f64) -> bool {
        if !a.is_finite() || !b.is_finite() || !radius.is_finite() || radius < 0.0 {
            return false;
        }
        let dist = a.distance(b);
        let step = 0.5 * self.resolution;
        let num_steps = ((dist / step).ceil() as usize).max(1);
        for i in 0..=num_steps {
            let t = i as f64 / num_steps as f64;
            if !self.is_point_free(a.lerp(b, t), radius) {
                return false;
            }
        }
        true
    }

    fn bounds(&self) -> Option<Bounds2D> {
        Some(OccupancyGrid2D::bounds(self))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_u8_threshold_boundaries() {
        // 3x2 grid (width=3, height=2), threshold = 50.
        let data = [0u8, 49, 50, 51, 100, 255];
        let grid = OccupancyGrid2D::from_u8(Vec2::new(0.0, 0.0), 1.0, 3, 2, &data, 50);
        assert_eq!(grid.dimensions(), (3, 2));
        assert!((grid.resolution() - 1.0).abs() < 1e-12);
        assert_eq!(grid.origin(), Vec2::new(0.0, 0.0));
        assert_eq!(grid.cell_center(1, 0), Some(Vec2::new(1.5, 0.5)));
        assert_eq!(grid.cell_center(5, 0), None);

        assert!(!grid.is_cell_occupied(0, 0)); // 0 < 50
        assert!(!grid.is_cell_occupied(1, 0)); // 49 < 50
        assert!(grid.is_cell_occupied(2, 0)); // 50 >= 50
        assert!(grid.is_cell_occupied(0, 1)); // 51 >= 50
        assert!(grid.is_cell_occupied(1, 1)); // 100 >= 50
        assert!(grid.is_cell_occupied(2, 1)); // 255 >= 50
    }

    #[test]
    fn out_of_bounds_occupied_false_vs_true() {
        let mut grid = OccupancyGrid2D::new_empty(Vec2::new(0.0, 0.0), 1.0, 10, 10);
        grid.set_cell(0, 0, true); // border obstacle at [0, 1] x [0, 1]

        // Default: out_of_bounds_occupied == true.
        assert!(!grid.is_point_free(Vec2::new(-5.0, 5.0), 0.5));
        assert!(!grid.is_point_free(Vec2::new(0.2, 5.0), 0.5)); // disk crosses left wall
        assert!(grid.is_cell_occupied(99, 99));

        // With out_of_bounds_occupied(false): far outside is free, but halo near occupied border
        // cell (0,0) still collides for both dynamic and pre-inflated queries!
        let open_dyn = grid.clone().with_out_of_bounds_occupied(false);
        let open_inf = open_dyn.clone().with_precomputed_inflation(1.0);

        assert!(!open_dyn.is_cell_occupied(99, 99));
        for g in [&open_dyn, &open_inf] {
            assert!(g.is_point_free(Vec2::new(-5.0, 5.0), 1.0));
            assert!(g.is_point_free(Vec2::new(15.0, 15.0), 1.0));
            assert!(g.is_point_free(Vec2::new(0.2, 5.0), 1.0));
            // (-0.5, 0.5) is 0.5m from occupied cell (0,0) <= radius 1.0 -> colliding!
            assert!(!g.is_point_free(Vec2::new(-0.5, 0.5), 1.0));
        }
    }

    #[test]
    fn mark_box_outside_grid_does_not_panic_or_mark_cells() {
        let mut grid = OccupancyGrid2D::new_empty(Vec2::new(10.0, 20.0), 1.0, 10, 10);
        // Boxes completely outside on all 4 sides.
        grid.mark_box(Box2D::new(-10.0, 20.0, 5.0, 30.0));
        grid.mark_box(Box2D::new(25.0, 20.0, 35.0, 30.0));
        grid.mark_box(Box2D::new(10.0, 0.0, 20.0, 15.0));
        grid.mark_box(Box2D::new(10.0, 35.0, 20.0, 45.0));

        for r in 0..10 {
            for c in 0..10 {
                assert!(!grid.is_cell_occupied(c, r));
            }
        }

        // Out-of-bounds set_cell also does not panic.
        grid.set_cell(100, 100, true);
    }

    #[test]
    fn dynamic_and_preinflated_agree_at_all_cell_centers() {
        let mut grid = OccupancyGrid2D::new_empty(Vec2::new(-4.0, -2.0), 0.5, 24, 20);
        grid.mark_box(Box2D::new(0.0, 1.0, 2.5, 3.0));
        grid.set_cell(18, 12, true);
        grid.set_cell(5, 16, true);

        let mut scratch = Vec::new();
        for &radius in &[0.0, 0.5, 1.0, 1.75] {
            let preinflated = grid.clone().with_precomputed_inflation(radius);
            grid.precompute_inflation_into(radius, &mut scratch);
            assert_eq!(scratch.len(), 24 * 20);

            for row in 0..20 {
                for col in 0..24 {
                    let center = Vec2::new(
                        -4.0 + (col as f64 + 0.5) * 0.5,
                        -2.0 + (row as f64 + 0.5) * 0.5,
                    );
                    let dyn_free = grid.is_point_free(center, radius);
                    let pre_free = preinflated.is_point_free(center, radius);
                    assert_eq!(
                        dyn_free, pre_free,
                        "Dynamic vs pre-inflated mismatch at cell ({col}, {row}) for r={radius}"
                    );
                    if grid.is_within_bounds_margin(center, radius) {
                        assert_eq!(!scratch[row * 24 + col], pre_free);
                    }
                }
            }
            assert_eq!(scratch, preinflated.inflated_cells);
        }

        // Querying pre-inflated grid with a different radius falls back cleanly to dynamic check.
        let pre1 = grid.clone().with_precomputed_inflation(1.0);
        let probe = Vec2::new(3.75, 2.25);
        assert_eq!(
            pre1.is_point_free(probe, 2.0),
            grid.is_point_free(probe, 2.0)
        );
    }

    #[test]
    fn clear_and_reinflate_reuse_buffers_and_invalidate_correctly() {
        let mut grid = OccupancyGrid2D::new_empty(Vec2::new(0.0, 0.0), 1.0, 10, 10)
            .with_precomputed_inflation(1.0);
        assert_eq!(grid.inflated_radius(), Some(1.0));
        assert!(grid.is_point_free(Vec2::new(5.5, 5.5), 1.0));

        grid.set_cell(5, 5, true);
        assert_eq!(grid.inflated_radius(), None);
        assert!(!grid.is_point_free(Vec2::new(5.5, 5.5), 1.0));
        assert!(!grid.is_point_free(Vec2::new(6.5, 5.5), 1.0));

        grid.precompute_inflation(1.0);
        assert_eq!(grid.inflated_radius(), Some(1.0));
        grid.clear();
        assert_eq!(grid.inflated_radius(), None);
        assert!(grid.raw_cells().iter().all(|&c| !c));
        assert!(grid.is_point_free(Vec2::new(5.5, 5.5), 1.0));
    }

    #[test]
    fn raytrace_ray_clears_free_cells_marks_hit_and_handles_out_of_bounds_and_nan() {
        let mut grid = OccupancyGrid2D::new_empty(Vec2::new(0.0, 0.0), 1.0, 10, 10);
        // Pre-populate stale obstacles along row y = 5.
        for col in 1..8 {
            grid.set_cell(col, 5, true);
        }

        // Trace ray from (0.5, 5.5) to hit at (6.5, 5.5): clears cols 0..6, marks col 6, leaves col 7 untouched.
        grid.raytrace_ray(Vec2::new(0.5, 5.5), Vec2::new(6.5, 5.5), true, true);
        for col in 0..6 {
            assert!(
                !grid.is_cell_occupied(col, 5),
                "Cell ({col}, 5) should be cleared"
            );
        }
        assert!(
            grid.is_cell_occupied(6, 5),
            "Hit cell (6, 5) should be occupied"
        );
        assert!(
            grid.is_cell_occupied(7, 5),
            "Occluded cell (7, 5) should remain occupied"
        );

        // Free-only ray extending far outside the grid clips safely and clears remaining cells.
        grid.raytrace_ray(Vec2::new(0.5, 5.5), Vec2::new(1e9, 5.5), false, true);
        for col in 0..10 {
            assert!(!grid.is_cell_occupied(col, 5));
        }

        // Non-finite ray endpoints never panic.
        grid.raytrace_ray(Vec2::new(f64::NAN, 5.5), Vec2::new(5.5, 5.5), true, true);
        grid.raytrace_ray(
            Vec2::new(0.5, 5.5),
            Vec2::new(f64::INFINITY, 5.5),
            true,
            true,
        );
    }

    #[test]
    fn world_to_cell_boundaries_and_nan_safety() {
        let grid = OccupancyGrid2D::new_empty(Vec2::new(1.0, 2.0), 0.5, 4, 6);
        assert_eq!(grid.bounds(), Bounds2D::new(1.0, 2.0, 3.0, 5.0));
        assert_eq!(
            CollisionMap::bounds(&grid),
            Some(Bounds2D::new(1.0, 2.0, 3.0, 5.0))
        );
        assert_eq!(grid.world_to_cell(Vec2::new(1.0, 2.0)), Some((0, 0)));
        assert_eq!(grid.world_to_cell(Vec2::new(2.99, 4.99)), Some((3, 5)));
        assert_eq!(grid.world_to_cell(Vec2::new(3.0, 2.5)), None);
        assert_eq!(grid.world_to_cell(Vec2::new(0.99, 2.5)), None);
        assert_eq!(grid.world_to_cell(Vec2::new(f64::NAN, 2.5)), None);
        assert_eq!(grid.world_to_cell(Vec2::new(1.5, f64::INFINITY)), None);
        assert!(!grid.is_point_free(Vec2::new(f64::NAN, 2.5), 0.5));
        assert!(!grid.is_segment_free(Vec2::new(1.5, 2.5), Vec2::new(f64::NAN, 2.5), 0.5));
    }

    #[test]
    fn log_odds_bayesian_updates_clamp_threshold_and_clear() {
        let cfg = LogOddsConfig {
            l_occ: 0.85,
            l_free: -0.45,
            l_min: -3.0,
            l_max: 3.0,
            occupied_threshold: 1.0,
        };
        let mut grid =
            OccupancyGrid2D::new_empty(Vec2::new(0.0, 0.0), 1.0, 10, 10).with_log_odds(cfg);
        assert_eq!(grid.log_odds_config(), Some(cfg));
        assert!((grid.cell_log_odds(5, 5) - 0.0).abs() < 1e-6);
        assert!((grid.cell_probability(5, 5) - 0.5).abs() < 1e-6);

        // Single spurious hit (0.85 < 1.0) must NOT mark the cell occupied.
        grid.raytrace_log_odds(Vec2::new(0.5, 5.5), Vec2::new(5.5, 5.5), true);
        assert!(!grid.is_cell_occupied(5, 5));
        assert!(grid.cell_probability(5, 5) > 0.65);
        assert!(grid.cell_probability(2, 5) < 0.45);

        // Second consistent hit pushes log-odds to 1.70 >= 1.0 -> occupied.
        grid.raytrace_log_odds(Vec2::new(0.5, 5.5), Vec2::new(5.5, 5.5), true);
        assert!(grid.is_cell_occupied(5, 5));

        // Repeated hits saturate cleanly at l_max.
        for _ in 0..10 {
            grid.raytrace_log_odds(Vec2::new(0.5, 5.5), Vec2::new(5.5, 5.5), true);
        }
        assert!((grid.cell_log_odds(5, 5) - cfg.l_max).abs() < 1e-6);

        // Free rays seeing past the obstacle erode it back below threshold.
        for _ in 0..10 {
            grid.raytrace_log_odds(Vec2::new(0.5, 5.5), Vec2::new(9.5, 5.5), false);
        }
        assert!(!grid.is_cell_occupied(5, 5));
        assert!(grid.cell_log_odds(5, 5) < 0.0);

        // clear() resets log-odds to 0.0 while keeping log-odds enabled.
        grid.clear();
        assert_eq!(grid.log_odds_config(), Some(cfg));
        assert!((grid.cell_log_odds(5, 5) - 0.0).abs() < 1e-6);
        assert!(!grid.is_cell_occupied(5, 5));
    }
}
