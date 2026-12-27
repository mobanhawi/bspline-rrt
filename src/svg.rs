//! Zero-dependency SVG visualization exporter (`feature = "svg"`).
//!
//! Renders workspaces, geometric [`ObstacleSet`]s, [`OccupancyGrid2D`] cells (including
//! probabilistic log-odds shading), cubic and quintic B-splines, multi-gear cusp maneuvers,
//! waypoints, and oriented [`VehicleFootprint`] outlines into standalone SVG documents.
//! Fully compatible with `#![no_std]` + `alloc`.

use alloc::string::String;
use core::fmt::Write;

use crate::geometry::{Bounds2D, Pose2D, Vec2};
use crate::map::{ObstacleSet, OccupancyGrid2D};
use crate::plan::{CubicBSpline, MotionDirection, MultiGearPlan, PlanResult, QuinticBSpline};
use crate::vehicle::VehicleFootprint;

/// Configuration for [`SvgRenderer`].
#[derive(Debug, Clone)]
pub struct SvgConfig {
    /// Canvas width in SVG pixels.
    pub width_px: f64,
    /// Canvas height in SVG pixels.
    pub height_px: f64,
    /// Inner margin around workspace bounds in pixels.
    pub padding_px: f64,
    /// Number of samples used to polyline-approximate each B-spline curve.
    pub spline_samples: usize,
    /// Background fill color (CSS color string).
    pub background: &'static str,
    /// Draw pruned control waypoints when adding a [`PlanResult`].
    pub show_waypoints: bool,
    /// Draw subtle dashed raw RRT waypoints when adding a [`PlanResult`].
    pub show_raw_waypoints: bool,
}

impl Default for SvgConfig {
    fn default() -> Self {
        Self {
            width_px: 800.0,
            height_px: 560.0,
            padding_px: 24.0,
            spline_samples: 200,
            background: "#f8fafc",
            show_waypoints: true,
            show_raw_waypoints: false,
        }
    }
}

/// Incremental builder for standalone 2D motion-planning SVG visualizations.
///
/// World coordinates use standard right-handed robotics axes (`+X` right, `+Y` up) and are
/// aspect-ratio-preserved into the SVG viewport (`+Y` down).
#[derive(Debug, Clone)]
pub struct SvgRenderer {
    bounds: Bounds2D,
    config: SvgConfig,
    scale: f64,
    offset_x: f64,
    offset_y: f64,
    body: String,
}

impl SvgRenderer {
    /// Creates a new SVG canvas framed to `bounds`.
    #[must_use]
    pub fn new(bounds: Bounds2D, config: SvgConfig) -> Self {
        let usable_w = (config.width_px - 2.0 * config.padding_px).max(1.0);
        let usable_h = (config.height_px - 2.0 * config.padding_px).max(1.0);
        let world_w = bounds.width().max(1e-6);
        let world_h = bounds.height().max(1e-6);
        let scale = (usable_w / world_w).min(usable_h / world_h);
        let drawn_w = world_w * scale;
        let drawn_h = world_h * scale;
        let offset_x = config.padding_px + 0.5 * (usable_w - drawn_w);
        let offset_y = config.padding_px + 0.5 * (usable_h - drawn_h);

        let mut body = String::with_capacity(2048);
        let _ = writeln!(
            body,
            "  <rect x=\"0\" y=\"0\" width=\"{:.2}\" height=\"{:.2}\" fill=\"{}\"/>",
            config.width_px, config.height_px, config.background
        );
        let _ = writeln!(
            body,
            "  <rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"#ffffff\" stroke=\"#cbd5e1\" stroke-width=\"1.5\"/>",
            offset_x, offset_y, drawn_w, drawn_h
        );

        Self {
            bounds,
            config,
            scale,
            offset_x,
            offset_y,
            body,
        }
    }

    #[inline]
    fn to_svg(&self, p: Vec2) -> (f64, f64) {
        let sx = self.offset_x + (p.x - self.bounds.min_x) * self.scale;
        let sy = self.offset_y + (self.bounds.max_y - p.y) * self.scale;
        (sx, sy)
    }

    /// Renders all boxes, circles, and polygons in `obstacles`.
    pub fn add_obstacle_set(&mut self, obstacles: &ObstacleSet) -> &mut Self {
        self.body.push_str(
            "  <g fill=\"#334155\" fill-opacity=\"0.85\" stroke=\"#0f172a\" stroke-width=\"1\">\n",
        );
        for bx in &obstacles.boxes {
            let (x0, y0) = self.to_svg(Vec2::new(bx.bounds.min_x, bx.bounds.max_y));
            let w = bx.bounds.width() * self.scale;
            let h = bx.bounds.height() * self.scale;
            let _ = writeln!(
                self.body,
                "    <rect x=\"{x0:.2}\" y=\"{y0:.2}\" width=\"{w:.2}\" height=\"{h:.2}\"/>"
            );
        }
        for c in &obstacles.circles {
            let (cx, cy) = self.to_svg(c.center);
            let r = c.radius * self.scale;
            let _ = writeln!(
                self.body,
                "    <circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{r:.2}\"/>"
            );
        }
        for poly in &obstacles.polygons {
            if poly.vertices().is_empty() {
                continue;
            }
            self.body.push_str("    <polygon points=\"");
            for (i, &v) in poly.vertices().iter().enumerate() {
                let (sx, sy) = self.to_svg(v);
                if i > 0 {
                    self.body.push(' ');
                }
                let _ = write!(self.body, "{sx:.2},{sy:.2}");
            }
            self.body.push_str("\"/>\n");
        }
        self.body.push_str("  </g>\n");
        self
    }

    /// Renders occupied cells of `grid` (with opacity proportional to Bayesian probability when
    /// log-odds tracking is enabled).
    pub fn add_occupancy_grid(&mut self, grid: &OccupancyGrid2D) -> &mut Self {
        let (w, h) = grid.dimensions();
        let res = grid.resolution();
        let cell_px = (res * self.scale).max(0.5);
        let has_lo = grid.log_odds_config().is_some();

        self.body.push_str("  <g fill=\"#1e293b\">\n");
        for row in 0..h {
            for col in 0..w {
                if !grid.is_cell_occupied(col, row) {
                    continue;
                }
                let wx = grid.origin().x + col as f64 * res;
                let wy_top = grid.origin().y + (row + 1) as f64 * res;
                let (sx, sy) = self.to_svg(Vec2::new(wx, wy_top));
                if has_lo {
                    let opacity = grid.cell_probability(col, row).clamp(0.25, 0.95);
                    let _ = writeln!(
                        self.body,
                        "    <rect x=\"{sx:.2}\" y=\"{sy:.2}\" width=\"{cell_px:.2}\" height=\"{cell_px:.2}\" fill-opacity=\"{opacity:.2}\"/>"
                    );
                } else {
                    let _ = writeln!(
                        self.body,
                        "    <rect x=\"{sx:.2}\" y=\"{sy:.2}\" width=\"{cell_px:.2}\" height=\"{cell_px:.2}\" fill-opacity=\"0.85\"/>"
                    );
                }
            }
        }
        self.body.push_str("  </g>\n");
        self
    }

    /// Renders a polyline through world-space points.
    pub fn add_polyline(
        &mut self,
        points: &[Vec2],
        stroke: &str,
        stroke_width: f64,
        dashed: bool,
    ) -> &mut Self {
        if points.len() < 2 {
            return self;
        }
        self.body.push_str("  <polyline fill=\"none\" stroke=\"");
        self.body.push_str(stroke);
        let _ = write!(
            self.body,
            "\" stroke-width=\"{stroke_width:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\""
        );
        if dashed {
            self.body.push_str(" stroke-dasharray=\"5,4\"");
        }
        self.body.push_str(" points=\"");
        for (i, &p) in points.iter().enumerate() {
            let (sx, sy) = self.to_svg(p);
            if i > 0 {
                self.body.push(' ');
            }
            let _ = write!(self.body, "{sx:.2},{sy:.2}");
        }
        self.body.push_str("\"/>\n");
        self
    }

    /// Renders a [`CubicBSpline`] curve.
    pub fn add_cubic_spline(
        &mut self,
        spline: &CubicBSpline,
        stroke: &str,
        stroke_width: f64,
    ) -> &mut Self {
        let samples = self.config.spline_samples.max(8);
        self.body.push_str("  <polyline fill=\"none\" stroke=\"");
        self.body.push_str(stroke);
        let _ = write!(
            self.body,
            "\" stroke-width=\"{stroke_width:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\" points=\""
        );
        for i in 0..=samples {
            let u = i as f64 / samples as f64;
            let (sx, sy) = self.to_svg(spline.position(u));
            if i > 0 {
                self.body.push(' ');
            }
            let _ = write!(self.body, "{sx:.2},{sy:.2}");
        }
        self.body.push_str("\"/>\n");
        self
    }

    /// Renders a [`QuinticBSpline`] curve.
    pub fn add_quintic_spline(
        &mut self,
        spline: &QuinticBSpline,
        stroke: &str,
        stroke_width: f64,
    ) -> &mut Self {
        let samples = self.config.spline_samples.max(8);
        self.body.push_str("  <polyline fill=\"none\" stroke=\"");
        self.body.push_str(stroke);
        let _ = write!(
            self.body,
            "\" stroke-width=\"{stroke_width:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\" points=\""
        );
        for i in 0..=samples {
            let u = i as f64 / samples as f64;
            let (sx, sy) = self.to_svg(spline.position(u));
            if i > 0 {
                self.body.push(' ');
            }
            let _ = write!(self.body, "{sx:.2},{sy:.2}");
        }
        self.body.push_str("\"/>\n");
        self
    }

    /// Renders waypoint markers as circles.
    pub fn add_waypoints(&mut self, waypoints: &[Vec2], fill: &str, radius_px: f64) -> &mut Self {
        let _ = writeln!(self.body, "  <g fill=\"{fill}\">");
        for &p in waypoints {
            let (sx, sy) = self.to_svg(p);
            let _ = writeln!(
                self.body,
                "    <circle cx=\"{sx:.2}\" cy=\"{sy:.2}\" r=\"{radius_px:.2}\"/>"
            );
        }
        self.body.push_str("  </g>\n");
        self
    }

    /// Renders an oriented [`VehicleFootprint`] outline at `pose`.
    pub fn add_vehicle_footprint(
        &mut self,
        pose: Pose2D,
        footprint: &VehicleFootprint,
        stroke: &str,
    ) -> &mut Self {
        match *footprint {
            VehicleFootprint::SingleCircle { radius } => {
                let (cx, cy) = self.to_svg(pose.position());
                let r = radius * self.scale;
                let _ = writeln!(
                    self.body,
                    "  <circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{r:.2}\" fill=\"{stroke}\" fill-opacity=\"0.15\" stroke=\"{stroke}\" stroke-width=\"1.5\"/>"
                );
            }
            VehicleFootprint::MultiCircle { circles, count } => {
                let _ = writeln!(
                    self.body,
                    "  <g fill=\"{stroke}\" fill-opacity=\"0.15\" stroke=\"{stroke}\" stroke-width=\"1.2\">"
                );
                for disk in &circles[..count] {
                    let world_c = disk.world_center(pose);
                    let (cx, cy) = self.to_svg(world_c);
                    let r = disk.radius * self.scale;
                    let _ = writeln!(
                        self.body,
                        "    <circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{r:.2}\"/>"
                    );
                }
                self.body.push_str("  </g>\n");
            }
            VehicleFootprint::OrientedBox { .. } => {
                if let Some(corners) = footprint.oriented_box_corners(pose) {
                    let _ = write!(
                        self.body,
                        "  <polygon fill=\"{stroke}\" fill-opacity=\"0.15\" stroke=\"{stroke}\" stroke-width=\"1.5\" points=\""
                    );
                    for (i, &c) in corners.iter().enumerate() {
                        let (sx, sy) = self.to_svg(c);
                        if i > 0 {
                            self.body.push(' ');
                        }
                        let _ = write!(self.body, "{sx:.2},{sy:.2}");
                    }
                    self.body.push_str("\"/>\n");
                }
            }
        }
        self
    }

    /// Renders a pose marker (dot + heading vector).
    pub fn add_pose_marker(&mut self, pose: Pose2D, color: &str, arrow_len_m: f64) -> &mut Self {
        let (x0, y0) = self.to_svg(pose.position());
        let tip = pose.position() + Vec2::from_angle(pose.theta) * arrow_len_m;
        let (x1, y1) = self.to_svg(tip);
        let _ = writeln!(
            self.body,
            "  <g stroke=\"{color}\" fill=\"{color}\">\n    <line x1=\"{x0:.2}\" y1=\"{y0:.2}\" x2=\"{x1:.2}\" y2=\"{y1:.2}\" stroke-width=\"2.5\"/>\n    <circle cx=\"{x0:.2}\" cy=\"{y0:.2}\" r=\"4.5\"/>\n  </g>"
        );
        self
    }

    /// Renders a [`PlanResult`] (optional raw/pruned waypoints, `C^2` spline, start/goal markers).
    pub fn add_plan_result(&mut self, plan: &PlanResult) -> &mut Self {
        if self.config.show_raw_waypoints {
            self.add_polyline(&plan.raw_waypoints, "#94a3b8", 1.2, true);
        }
        if self.config.show_waypoints {
            self.add_polyline(&plan.waypoints, "#64748b", 1.2, true);
            self.add_waypoints(&plan.waypoints, "#475569", 3.0);
        }
        self.add_cubic_spline(&plan.spline, "#2563eb", 3.0);
        let arrow = (self.bounds.width().min(self.bounds.height()) * 0.05).max(1.0);
        self.add_pose_marker(
            Pose2D::new(
                plan.spline.position(0.0).x,
                plan.spline.position(0.0).y,
                plan.spline.heading(0.0),
            ),
            "#16a34a",
            arrow,
        );
        self.add_pose_marker(
            Pose2D::new(
                plan.spline.position(1.0).x,
                plan.spline.position(1.0).y,
                plan.spline.heading(1.0),
            ),
            "#dc2626",
            arrow,
        );
        self
    }

    /// Renders a [`MultiGearPlan`]: forward legs in blue, reverse legs in orange, and cusp
    /// gear-change stops as purple diamonds.
    pub fn add_multi_gear_plan(&mut self, plan: &MultiGearPlan) -> &mut Self {
        for seg in &plan.segments {
            let color = match seg.direction {
                MotionDirection::Forward => "#2563eb",
                MotionDirection::Reverse => "#ea580c",
            };
            self.add_cubic_spline(&seg.spline, color, 3.0);
        }
        for &cusp in &plan.cusp_poses {
            let (cx, cy) = self.to_svg(cusp.position());
            let r = 6.0;
            let _ = writeln!(
                self.body,
                "  <polygon fill=\"#9333ea\" stroke=\"#ffffff\" stroke-width=\"1.5\" points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\"/>",
                cx,
                cy - r,
                cx + r,
                cy,
                cx,
                cy + r,
                cx - r,
                cy
            );
        }
        if let (Some(first), Some(last)) = (plan.segments.first(), plan.segments.last()) {
            let arrow = (self.bounds.width().min(self.bounds.height()) * 0.05).max(1.0);
            self.add_pose_marker(first.vehicle_pose(0.0), "#16a34a", arrow);
            self.add_pose_marker(last.vehicle_pose(1.0), "#dc2626", arrow);
        }
        self
    }

    /// Adds a title banner along the top edge of the SVG canvas.
    pub fn add_title(&mut self, title: &str) -> &mut Self {
        let cx = 0.5 * self.config.width_px;
        let y = (self.config.padding_px * 0.68).max(16.0);
        let _ = write!(
            self.body,
            "  <text x=\"{cx:.2}\" y=\"{y:.2}\" text-anchor=\"middle\" font-family=\"system-ui,-apple-system,sans-serif\" font-size=\"15\" font-weight=\"600\" fill=\"#0f172a\">"
        );
        push_xml_escaped(&mut self.body, title);
        self.body.push_str("</text>\n");
        self
    }

    /// Adds a compact color-swatch legend along the bottom edge of the SVG canvas.
    /// Each item is `(label, css_color)`.
    pub fn add_legend(&mut self, items: &[(&str, &str)]) -> &mut Self {
        if items.is_empty() {
            return self;
        }
        let y = self.config.height_px - (self.config.padding_px * 0.32).max(8.0);
        let spacing = (self.config.width_px - 2.0 * self.config.padding_px) / items.len() as f64;
        self.body.push_str("  <g font-family=\"system-ui,-apple-system,sans-serif\" font-size=\"12\" fill=\"#334155\">\n");
        for (i, &(label, color)) in items.iter().enumerate() {
            let x = self.config.padding_px + i as f64 * spacing + 4.0;
            let _ = write!(
                self.body,
                "    <rect x=\"{x:.2}\" y=\"{:.2}\" width=\"12\" height=\"4\" rx=\"2\" fill=\"{color}\"/>\n    <text x=\"{:.2}\" y=\"{y:.2}\">",
                y - 6.0,
                x + 17.0
            );
            push_xml_escaped(&mut self.body, label);
            self.body.push_str("</text>\n");
        }
        self.body.push_str("  </g>\n");
        self
    }

    /// Finalizes and returns the complete standalone `<svg>...</svg>` XML string.
    #[must_use]
    pub fn finish(self) -> String {
        let mut out = String::with_capacity(self.body.len() + 160);
        let _ = writeln!(
            out,
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {:.2} {:.2}\" width=\"{:.0}\" height=\"{:.0}\">",
            self.config.width_px, self.config.height_px, self.config.width_px, self.config.height_px
        );
        out.push_str(&self.body);
        out.push_str("</svg>\n");
        out
    }
}

fn push_xml_escaped(out: &mut String, text: &str) {
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
}

/// Convenience helper rendering an [`ObstacleSet`] and [`PlanResult`] into a standalone SVG string.
#[must_use]
pub fn render_plan_svg(bounds: Bounds2D, obstacles: &ObstacleSet, plan: &PlanResult) -> String {
    let mut renderer = SvgRenderer::new(bounds, SvgConfig::default());
    renderer.add_obstacle_set(obstacles).add_plan_result(plan);
    renderer.finish()
}

/// Convenience helper rendering an [`ObstacleSet`] and [`MultiGearPlan`] into a standalone SVG string.
#[must_use]
pub fn render_multi_gear_svg(
    bounds: Bounds2D,
    obstacles: &ObstacleSet,
    plan: &MultiGearPlan,
) -> String {
    let mut renderer = SvgRenderer::new(bounds, SvgConfig::default());
    renderer
        .add_obstacle_set(obstacles)
        .add_multi_gear_plan(plan);
    renderer.finish()
}
