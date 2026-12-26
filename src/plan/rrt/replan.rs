//! Incremental replanning session (ERRT waypoint cache + RRT-X-style subtree pruning)
//! for dynamic environments where maps update continuously from live LIDAR/sensor feeds.

use alloc::vec::Vec;
use core::f64::consts::PI;

use crate::geometry::{wrap_angle, Pose2D, Vec2};
use crate::map::CollisionMap;
use crate::plan::SplineCollisionExt;
use crate::rng::Rng;

use super::config::PlannerConfig;
use super::result::{CandidateSolution, PlanError, PlanResult};
use super::sampler::Sampler;
use super::tree::SearchTree;
use super::PlanContext;

/// Output of [`ReplanSession::replan`] including subtree survival and repair diagnostics.
#[derive(Debug, Clone)]
pub struct ReplanResult {
    /// Updated collision-free, `C^2`, curvature-bounded path.
    pub plan: PlanResult,
    /// `true` if the previous planned B-spline remained completely collision-free in the updated
    /// map and was returned immediately with zero tree regrowth.
    pub reused_existing_plan: bool,
    /// Number of nodes from `tree_s` that survived map invalidation pruning.
    pub survived_start_nodes: usize,
    /// Number of nodes from `tree_g` that survived map invalidation pruning.
    pub survived_goal_nodes: usize,
    /// Number of invalidated nodes pruned from `tree_s`.
    pub pruned_start_nodes: usize,
    /// Number of invalidated nodes pruned from `tree_g`.
    pub pruned_goal_nodes: usize,
}

/// Stateful incremental replanning session retaining bidirectional B-spline RRT search trees
/// and an ERRT waypoint cache across live map updates.
#[derive(Debug, Clone)]
pub struct ReplanSession {
    config: PlannerConfig,
    start: Pose2D,
    goal: Pose2D,
    tree_s: Option<SearchTree>,
    tree_g: Option<SearchTree>,
    waypoint_cache: Vec<Vec2>,
    last_plan: Option<PlanResult>,
    waypoint_cache_bias: f64,
    replan_epoch: u64,
}

impl ReplanSession {
    /// Creates a new incremental replanning session for `(start, goal)`.
    #[must_use]
    pub fn new(config: PlannerConfig, start: Pose2D, goal: Pose2D) -> Self {
        Self {
            config,
            start,
            goal,
            tree_s: None,
            tree_g: None,
            waypoint_cache: Vec::new(),
            last_plan: None,
            waypoint_cache_bias: 0.15,
            replan_epoch: 0,
        }
    }

    /// Configures the ERRT waypoint-cache sampling probability in `[0.0, 0.5]` (default: `0.15`).
    #[must_use]
    pub fn with_waypoint_cache_bias(mut self, probability: f64) -> Self {
        self.waypoint_cache_bias = probability.clamp(0.0, 0.5);
        self
    }

    /// Returns the most recent valid plan, if any.
    #[inline]
    #[must_use]
    pub fn last_plan(&self) -> Option<&PlanResult> {
        self.last_plan.as_ref()
    }

    /// Updates the vehicle's current start pose (e.g., receding-horizon execution as the robot
    /// advances), resetting `tree_s` while preserving the surviving `tree_g` and ERRT waypoint cache.
    pub fn update_start(&mut self, new_start: Pose2D) {
        self.start = new_start;
        self.tree_s = None;
        self.last_plan = None;
    }

    /// Updates the target goal pose, resetting `tree_g` while preserving `tree_s` and waypoint cache.
    pub fn update_goal(&mut self, new_goal: Pose2D) {
        self.goal = new_goal;
        self.tree_g = None;
        self.last_plan = None;
    }

    /// Plans the initial path and caches both search trees and solution waypoints for future
    /// incremental replans.
    ///
    /// # Errors
    /// Returns [`PlanError`] if configuration or endpoints are invalid or search fails.
    pub fn plan_initial(&mut self, map: &dyn CollisionMap) -> Result<PlanResult, PlanError> {
        self.tree_s = None;
        self.tree_g = None;
        self.last_plan = None;
        let res = self.replan(map)?;
        Ok(res.plan)
    }

    /// Incrementally validates or repairs the current plan against an updated `map`:
    ///
    /// 1. **Fast path**: if a previous plan exists and its `C^2` spline remains completely
    ///    collision-free in `map`, returns immediately (`reused_existing_plan = true`).
    /// 2. **Subtree pruning**: prunes only edges/subtrees of `tree_s` and `tree_g` invalidated by
    ///    new obstacles, compacting surviving nodes and rebuilding the synchronized KD-trees.
    /// 3. **Warm-started bidirectional repair**: attempts to join surviving tree tips immediately,
    ///    then grows from the surviving trees with ERRT waypoint-cache bias.
    ///
    /// # Errors
    /// Returns [`PlanError`] if endpoints collide in the new map or no repair path is found within
    /// `config.max_iterations`.
    pub fn replan(&mut self, map: &dyn CollisionMap) -> Result<ReplanResult, PlanError> {
        self.config.validate()?;
        let ctx = PlanContext::new(&self.config, map);

        if !self.config.bounds.contains(self.start.position())
            || !map.is_pose_footprint_free(self.start, ctx.footprint)
        {
            return Err(PlanError::StartInCollision);
        }
        if !self.config.bounds.contains(self.goal.position())
            || !map.is_pose_footprint_free(self.goal, ctx.footprint)
        {
            return Err(PlanError::GoalInCollision);
        }

        // 1. Fast-path check: reuse the existing spline directly if still collision-free.
        if let Some(prev) = &self.last_plan {
            let verify_samples = (prev.waypoints.len() * 32).max(400);
            if map.is_spline_footprint_free(&prev.spline, ctx.footprint, verify_samples) {
                let s_nodes = self.tree_s.as_ref().map_or(0, SearchTree::len);
                let g_nodes = self.tree_g.as_ref().map_or(0, SearchTree::len);
                let mut reused_plan = prev.clone();
                reused_plan.stats.iterations = 0;
                return Ok(ReplanResult {
                    plan: reused_plan,
                    reused_existing_plan: true,
                    survived_start_nodes: s_nodes,
                    survived_goal_nodes: g_nodes,
                    pruned_start_nodes: 0,
                    pruned_goal_nodes: 0,
                });
            }
        }

        // 2. Prune invalidated subtrees from surviving start/goal trees (or initialize fresh).
        let (mut tree_s, survived_start_nodes, pruned_start_nodes) = match self.tree_s.take() {
            Some(mut ts) => {
                let (s, p) = ts.prune_invalid(|tree, parent, child| {
                    ctx.is_existing_tree_edge_valid(tree, parent, child)
                });
                (ts, s, p)
            }
            None => (SearchTree::init(self.start, false, &ctx), 0, 0),
        };

        let goal_reversed = Pose2D::new(self.goal.x, self.goal.y, wrap_angle(self.goal.theta + PI));
        let (mut tree_g, survived_goal_nodes, pruned_goal_nodes) = match self.tree_g.take() {
            Some(mut tg) => {
                let (s, p) = tg.prune_invalid(|tree, parent, child| {
                    ctx.is_existing_tree_edge_valid(tree, parent, child)
                });
                (tg, s, p)
            }
            None => (SearchTree::init(goal_reversed, true, &ctx), 0, 0),
        };

        // 3. Warm-started search from surviving trees with ERRT waypoint cache.
        self.replan_epoch = self.replan_epoch.wrapping_add(1);
        let mut rng = Rng::from_seed(
            self.config
                .seed
                .wrapping_add(self.replan_epoch.wrapping_mul(0x9E37_79B9)),
        );

        let mut best: Option<CandidateSolution> = None;
        let mut first_solution_iter: Option<usize> = None;
        let mut solutions_found = 0usize;
        let mut rewired_nodes = 0usize;

        // Check immediate reconnect between surviving start nodes and goal tree before growing.
        let sample_check_count = tree_s.len().min(16);
        let step = (tree_s.len() / sample_check_count.max(1)).max(1);
        for s_idx in (0..tree_s.len()).step_by(step) {
            if !tree_s.node(s_idx).expandable {
                continue;
            }
            if let Some(g_idx) = ctx.try_join(&tree_s, s_idx, &tree_g) {
                if let Some(candidate) =
                    ctx.build_candidate_solution(&tree_s, s_idx, &tree_g, g_idx)
                {
                    solutions_found += 1;
                    first_solution_iter = Some(0);
                    if best.as_ref().is_none_or(|b| candidate.cost < b.cost) {
                        best = Some(candidate);
                    }
                    if self.config.anytime_iterations == 0 {
                        break;
                    }
                }
            }
        }

        let sampler = Sampler::new(&ctx, self.start.position(), self.goal.position());
        let mut expand_start = true;
        let mut total_iters = 0usize;

        while !(first_solution_iter.is_some() && self.config.anytime_iterations == 0) {
            if let Some(first_it) = first_solution_iter {
                if total_iters >= first_it + self.config.anytime_iterations {
                    break;
                }
            } else if total_iters >= self.config.max_iterations {
                self.tree_s = Some(tree_s);
                self.tree_g = Some(tree_g);
                return Err(PlanError::MaxIterationsReached {
                    iterations: total_iters,
                    start_tree_nodes: self.tree_s.as_ref().map_or(0, SearchTree::len),
                    goal_tree_nodes: self.tree_g.as_ref().map_or(0, SearchTree::len),
                });
            }

            total_iters += 1;

            // ERRT waypoint-cache bias: occasionally sample near cached waypoints from prior plan.
            let q_rand = if !self.waypoint_cache.is_empty()
                && best.is_none()
                && rng.next_f64() < self.waypoint_cache_bias
            {
                let wp_idx = (rng.next_u64() as usize) % self.waypoint_cache.len();
                let wp = self.waypoint_cache[wp_idx];
                let jitter = self.config.d_min;
                let px = (wp.x + rng.next_normal() * jitter)
                    .clamp(self.config.bounds.min_x, self.config.bounds.max_x);
                let py = (wp.y + rng.next_normal() * jitter)
                    .clamp(self.config.bounds.min_y, self.config.bounds.max_y);
                Pose2D::new(px, py, rng.range_f64(-PI, PI))
            } else {
                let best_cost_opt = best.as_ref().map(|c| c.cost);
                sampler.sample(&mut rng, best_cost_opt)
            };

            let (active, other) = if expand_start {
                (&mut tree_s, &tree_g)
            } else {
                (&mut tree_g, &tree_s)
            };

            let Some((near_idx, _)) = active.kdtree().nearest_pose(
                q_rand,
                self.config.heading_weight,
                self.config.wrap_heading_metric,
            ) else {
                expand_start = !expand_start;
                continue;
            };

            let Some(new_pose) = ctx.new_node(active, near_idx, q_rand, &mut rng) else {
                expand_start = !expand_start;
                continue;
            };

            let chosen_parent = if self.config.enable_local_parent_optimization {
                ctx.choose_best_parent(active, near_idx, new_pose.position())
            } else {
                near_idx
            };

            let Some(mut last_added) = ctx.extend_tree(active, chosen_parent, new_pose.position())
            else {
                expand_start = !expand_start;
                continue;
            };

            rewired_nodes += ctx.rewire_neighbors(active, last_added);

            let mut joined_other = ctx.try_join(active, last_added, other);
            if joined_other.is_none() {
                let (advanced_idx, greedy_join) =
                    ctx.greedy_connect(active, last_added, other, &mut rng);
                last_added = advanced_idx;
                joined_other = greedy_join;
            }

            if let Some(other_idx) = joined_other {
                let (s_idx, g_idx) = if expand_start {
                    (last_added, other_idx)
                } else {
                    (other_idx, last_added)
                };
                if let Some(candidate) =
                    ctx.build_candidate_solution(&tree_s, s_idx, &tree_g, g_idx)
                {
                    solutions_found += 1;
                    if first_solution_iter.is_none() {
                        first_solution_iter = Some(total_iters);
                    }
                    if best.as_ref().is_none_or(|b| candidate.cost < b.cost) {
                        best = Some(candidate);
                    }
                    if self.config.anytime_iterations == 0 {
                        break;
                    }
                }
            }

            expand_start = !expand_start;
        }

        let Some(best_cand) = best else {
            let s_nodes = tree_s.len();
            let g_nodes = tree_g.len();
            self.tree_s = Some(tree_s);
            self.tree_g = Some(tree_g);
            return Err(PlanError::MaxIterationsReached {
                iterations: total_iters,
                start_tree_nodes: s_nodes,
                goal_tree_nodes: g_nodes,
            });
        };

        let plan = best_cand.finalize(
            total_iters,
            first_solution_iter.unwrap_or(total_iters),
            solutions_found,
            tree_s.len(),
            tree_g.len(),
            rewired_nodes,
        );

        self.waypoint_cache = plan.waypoints.clone();
        self.last_plan = Some(plan.clone());
        self.tree_s = Some(tree_s);
        self.tree_g = Some(tree_g);

        Ok(ReplanResult {
            plan,
            reused_existing_plan: false,
            survived_start_nodes,
            survived_goal_nodes,
            pruned_start_nodes,
            pruned_goal_nodes,
        })
    }
}
