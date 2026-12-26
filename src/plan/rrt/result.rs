//! Planning output types, diagnostics, and error definitions.

use alloc::vec::Vec;
use core::fmt;

use crate::geometry::Vec2;
use crate::plan::bspline::CubicBSpline;

/// Errors returned when planning fails or inputs are invalid.
#[derive(Debug, Clone, PartialEq)]
pub enum PlanError {
    /// Configuration parameters are invalid.
    InvalidConfig(&'static str),
    /// Start pose collides with an obstacle or lies outside workspace bounds.
    StartInCollision,
    /// Goal pose collides with an obstacle or lies outside workspace bounds.
    GoalInCollision,
    /// No feasible curvature-bounded path was found within `max_iterations`.
    MaxIterationsReached {
        /// Total iterations executed before terminating.
        iterations: usize,
        /// Number of nodes in the start tree `tau_s`.
        start_tree_nodes: usize,
        /// Number of nodes in the goal tree `tau_g`.
        goal_tree_nodes: usize,
    },
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlanError::InvalidConfig(msg) => write!(f, "Invalid planner configuration: {msg}"),
            PlanError::StartInCollision => write!(f, "Start pose is in collision"),
            PlanError::GoalInCollision => write!(f, "Goal pose is in collision"),
            PlanError::MaxIterationsReached {
                iterations,
                start_tree_nodes,
                goal_tree_nodes,
            } => write!(
                f,
                "Failed to find a feasible path after {iterations} iterations (trees: {start_tree_nodes} / {goal_tree_nodes} nodes)"
            ),
        }
    }
}

impl core::error::Error for PlanError {}

/// Diagnostics and metrics from a planning run.
#[derive(Debug, Clone)]
pub struct PlanStats {
    /// Total RRT iterations executed.
    pub iterations: usize,
    /// Iteration on which the first feasible path was found.
    pub first_solution_iteration: usize,
    /// Number of solutions found (greater than 1 when `anytime_iterations > 0`).
    pub solutions_found: usize,
    /// Number of nodes in the start tree `tau_s`.
    pub start_tree_nodes: usize,
    /// Number of nodes in the goal tree `tau_g`.
    pub goal_tree_nodes: usize,
    /// Number of nonholonomic RRT* subtree rewirings accepted during search.
    pub rewired_nodes: usize,
    /// Unpruned polyline length of the final chosen path (meters).
    pub raw_polyline_length: f64,
    /// Pruned B-spline arc length (meters).
    pub pruned_arc_length: f64,
    /// Peak absolute curvature measured along the final global `C^2` B-spline (1/m).
    pub max_curvature: f64,
}

/// Successful output of [`super::BSplineRrtPlanner::plan`].
#[derive(Debug, Clone)]
pub struct PlanResult {
    /// Raw waypoints before `Prune` shortcutting (from start to goal).
    pub raw_waypoints: Vec<Vec2>,
    /// Shortcutter-pruned waypoints (from start to goal).
    pub waypoints: Vec<Vec2>,
    /// Final single global `C^2` cubic B-spline generated via midpoint insertion.
    pub spline: CubicBSpline,
    /// Planning diagnostics.
    pub stats: PlanStats,
}

impl PlanResult {
    /// Upgrades the pruned waypoint chain into a `C^4`-continuous clamped quintic B-spline
    /// ([`crate::plan::bspline::QuinticBSpline`]) with continuous curvature derivative `dk/ds`
    /// and zero terminal curvature & steering velocity.
    #[must_use]
    pub fn to_quintic_spline(&self) -> crate::plan::bspline::QuinticBSpline {
        crate::plan::bspline::QuinticBSpline::from_waypoints(&self.waypoints)
    }
}

/// Internal candidate solution tracked during anytime search.
pub(super) struct CandidateSolution {
    pub(super) cost: f64,
    pub(super) raw_waypoints: Vec<Vec2>,
    pub(super) waypoints: Vec<Vec2>,
    pub(super) spline: CubicBSpline,
}

impl CandidateSolution {
    /// Converts this candidate into the final [`PlanResult`] with full diagnostics.
    pub(super) fn finalize(
        self,
        iterations: usize,
        first_solution_iteration: usize,
        solutions_found: usize,
        start_tree_nodes: usize,
        goal_tree_nodes: usize,
        rewired_nodes: usize,
    ) -> PlanResult {
        let raw_polyline_length: f64 = self
            .raw_waypoints
            .windows(2)
            .map(|w| w[0].distance(w[1]))
            .sum();
        let eval_samples = (self.waypoints.len() * 40).max(200);
        let pruned_arc_length = self.spline.arc_length(eval_samples);
        let max_curvature = self.spline.max_curvature(eval_samples);

        PlanResult {
            raw_waypoints: self.raw_waypoints,
            waypoints: self.waypoints,
            spline: self.spline,
            stats: PlanStats {
                iterations,
                first_solution_iteration,
                solutions_found,
                start_tree_nodes,
                goal_tree_nodes,
                rewired_nodes,
                raw_polyline_length,
                pruned_arc_length,
                max_curvature,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::string::ToString;

    use super::*;

    #[test]
    fn plan_error_display_messages_are_descriptive() {
        let e1 = PlanError::InvalidConfig("bad param");
        assert!(e1.to_string().contains("bad param"));

        let e2 = PlanError::StartInCollision;
        assert!(e2.to_string().contains("Start"));

        let e3 = PlanError::GoalInCollision;
        assert!(e3.to_string().contains("Goal"));

        let e4 = PlanError::MaxIterationsReached {
            iterations: 500,
            start_tree_nodes: 40,
            goal_tree_nodes: 35,
        };
        let msg = e4.to_string();
        assert!(msg.contains("500") && msg.contains("40") && msg.contains("35"));
    }
}
