//! Zero-dependency JSON telemetry exporter (`feature = "json"`).
//!
//! Serializes [`PlanResult`], [`Trajectory`], [`MultiGearPlan`], and [`MultiGearTrajectory`]
//! into deterministic RFC-8259 JSON strings for logging, SIL/HIL replay, and web viewers without
//! external dependencies. Fully compatible with `#![no_std]` + `alloc`.

use alloc::string::String;
use core::fmt::Write;

use crate::geometry::{Pose2D, Vec2};
use crate::plan::{MotionDirection, MultiGearPlan, MultiGearTrajectory, PlanResult, Trajectory};

#[inline]
fn write_f64(out: &mut String, v: f64) {
    if v.is_finite() {
        let _ = write!(out, "{v:.6}");
    } else {
        out.push_str("null");
    }
}

fn write_vec2(out: &mut String, p: Vec2) {
    out.push_str("{\"x\":");
    write_f64(out, p.x);
    out.push_str(",\"y\":");
    write_f64(out, p.y);
    out.push('}');
}

fn write_pose(out: &mut String, p: Pose2D) {
    out.push_str("{\"x\":");
    write_f64(out, p.x);
    out.push_str(",\"y\":");
    write_f64(out, p.y);
    out.push_str(",\"theta\":");
    write_f64(out, p.theta);
    out.push('}');
}

/// Serializes a [`PlanResult`] (including sampled spline poses, waypoints, and statistics)
/// to a JSON string.
#[must_use]
pub fn plan_result_to_json(plan: &PlanResult, spline_samples: usize) -> String {
    let n = spline_samples.max(2);
    let mut out = String::with_capacity(n * 80 + 512);
    out.push_str("{\"stats\":{\"iterations\":");
    let _ = write!(out, "{}", plan.stats.iterations);
    out.push_str(",\"first_solution_iteration\":");
    let _ = write!(out, "{}", plan.stats.first_solution_iteration);
    out.push_str(",\"solutions_found\":");
    let _ = write!(out, "{}", plan.stats.solutions_found);
    out.push_str(",\"start_tree_nodes\":");
    let _ = write!(out, "{}", plan.stats.start_tree_nodes);
    out.push_str(",\"goal_tree_nodes\":");
    let _ = write!(out, "{}", plan.stats.goal_tree_nodes);
    out.push_str(",\"rewired_nodes\":");
    let _ = write!(out, "{}", plan.stats.rewired_nodes);
    out.push_str(",\"raw_waypoint_count\":");
    let _ = write!(out, "{}", plan.raw_waypoints.len());
    out.push_str(",\"pruned_waypoint_count\":");
    let _ = write!(out, "{}", plan.waypoints.len());
    out.push_str(",\"raw_polyline_length\":");
    write_f64(&mut out, plan.stats.raw_polyline_length);
    out.push_str(",\"pruned_arc_length\":");
    write_f64(&mut out, plan.stats.pruned_arc_length);
    out.push_str(",\"max_curvature\":");
    write_f64(&mut out, plan.stats.max_curvature);
    out.push_str("},\"waypoints\":[");
    for (i, &wp) in plan.waypoints.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_vec2(&mut out, wp);
    }
    out.push_str("],\"samples\":[");
    for (i, s) in plan.spline.sample(n).iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"u\":");
        write_f64(&mut out, s.u);
        out.push_str(",\"s\":");
        write_f64(&mut out, s.s);
        out.push_str(",\"x\":");
        write_f64(&mut out, s.position.x);
        out.push_str(",\"y\":");
        write_f64(&mut out, s.position.y);
        out.push_str(",\"theta\":");
        write_f64(&mut out, s.heading);
        out.push_str(",\"curvature\":");
        write_f64(&mut out, s.curvature);
        out.push('}');
    }
    out.push_str("]}");
    out
}

/// Serializes a time-parameterized [`Trajectory`] to a JSON string.
#[must_use]
pub fn trajectory_to_json(trajectory: &Trajectory) -> String {
    let pts = trajectory.points();
    let mut out = String::with_capacity(pts.len() * 128 + 160);
    out.push_str("{\"total_time\":");
    write_f64(&mut out, trajectory.total_time());
    out.push_str(",\"total_length\":");
    write_f64(&mut out, trajectory.total_length());
    out.push_str(",\"max_speed\":");
    write_f64(&mut out, trajectory.max_speed());
    out.push_str(",\"max_abs_lat_accel\":");
    write_f64(&mut out, trajectory.max_abs_lat_accel());
    out.push_str(",\"points\":[");
    for (i, pt) in pts.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"t\":");
        write_f64(&mut out, pt.t);
        out.push_str(",\"s\":");
        write_f64(&mut out, pt.s);
        out.push_str(",\"x\":");
        write_f64(&mut out, pt.position.x);
        out.push_str(",\"y\":");
        write_f64(&mut out, pt.position.y);
        out.push_str(",\"theta\":");
        write_f64(&mut out, pt.heading);
        out.push_str(",\"curvature\":");
        write_f64(&mut out, pt.curvature);
        out.push_str(",\"steering_angle\":");
        write_f64(&mut out, pt.steering_angle);
        out.push_str(",\"speed\":");
        write_f64(&mut out, pt.speed);
        out.push_str(",\"lon_accel\":");
        write_f64(&mut out, pt.lon_accel);
        out.push_str(",\"lat_accel\":");
        write_f64(&mut out, pt.lat_accel);
        out.push('}');
    }
    out.push_str("]}");
    out
}

/// Serializes a [`MultiGearPlan`] (segments, gear directions, cusp poses, and sampled poses)
/// to a JSON string.
#[must_use]
pub fn multi_gear_plan_to_json(plan: &MultiGearPlan, samples_per_segment: usize) -> String {
    let n = samples_per_segment.max(2);
    let mut out = String::with_capacity(plan.segments.len() * n * 80 + 256);
    out.push_str("{\"total_arc_length\":");
    write_f64(&mut out, plan.total_arc_length);
    out.push_str(",\"max_curvature\":");
    write_f64(&mut out, plan.max_curvature());
    out.push_str(",\"cusp_poses\":[");
    for (i, &p) in plan.cusp_poses.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_pose(&mut out, p);
    }
    out.push_str("],\"segments\":[");
    for (si, seg) in plan.segments.iter().enumerate() {
        if si > 0 {
            out.push(',');
        }
        let dir = match seg.direction {
            MotionDirection::Forward => "forward",
            MotionDirection::Reverse => "reverse",
        };
        out.push_str("{\"direction\":\"");
        out.push_str(dir);
        out.push_str("\",\"arc_length\":");
        write_f64(&mut out, seg.arc_length);
        out.push_str(",\"max_curvature\":");
        write_f64(&mut out, seg.max_curvature);
        out.push_str(",\"samples\":[");
        for i in 0..=n {
            if i > 0 {
                out.push(',');
            }
            let u = i as f64 / n as f64;
            write_pose(&mut out, seg.vehicle_pose(u));
        }
        out.push_str("]}");
    }
    out.push_str("]}");
    out
}

/// Serializes a [`MultiGearTrajectory`] to a JSON string.
#[must_use]
pub fn multi_gear_trajectory_to_json(trajectory: &MultiGearTrajectory) -> String {
    let pts = trajectory.points();
    let mut out = String::with_capacity(pts.len() * 140 + 160);
    out.push_str("{\"total_time\":");
    write_f64(&mut out, trajectory.total_time());
    out.push_str(",\"total_length\":");
    write_f64(&mut out, trajectory.total_length());
    out.push_str(",\"cusp_times\":[");
    for (i, &t) in trajectory.cusp_times().iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_f64(&mut out, t);
    }
    out.push_str("],\"points\":[");
    for (i, pt) in pts.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let dir = match pt.direction {
            MotionDirection::Forward => "forward",
            MotionDirection::Reverse => "reverse",
        };
        out.push_str("{\"t\":");
        write_f64(&mut out, pt.t);
        out.push_str(",\"s\":");
        write_f64(&mut out, pt.s);
        out.push_str(",\"direction\":\"");
        out.push_str(dir);
        out.push_str("\",\"x\":");
        write_f64(&mut out, pt.position.x);
        out.push_str(",\"y\":");
        write_f64(&mut out, pt.position.y);
        out.push_str(",\"theta\":");
        write_f64(&mut out, pt.heading);
        out.push_str(",\"signed_speed\":");
        write_f64(&mut out, pt.signed_speed);
        out.push_str(",\"steering_angle\":");
        write_f64(&mut out, pt.steering_angle);
        out.push_str(",\"lat_accel\":");
        write_f64(&mut out, pt.lat_accel);
        out.push('}');
    }
    out.push_str("]}");
    out
}
