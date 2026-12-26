//! Bidirectional B-Spline Parameterization RRT motion planner
//! (Algorithm 1 of Elbanhawi, Simic & Jazar, IEEE T-ITS 2015) with configurable
//! modern enhancements:
//! - Strict global curvature bound vs. exact paper Eq. (6) toggle
//! - Actual cubic B-spline arc collision verification
//! - Wrapped and weighted heading metric
//! - 2D KD-tree spatial indexing
//! - Narrow-passage bridge-test sampling
//! - Greedy multi-step `Join` and local parent cost optimization
//! - Anytime Informed RRT* ellipsoidal refinement and multi-pass shortcutting

mod config;
mod prune;
mod replan;
mod result;
mod sampler;
mod tree;

pub use config::PlannerConfig;
pub use replan::{ReplanResult, ReplanSession};
pub use result::{PlanError, PlanResult, PlanStats};

use core::f64::consts::PI;

use crate::geometry::{interior_angle, wrap_angle, Pose2D, Vec2};
use crate::map::CollisionMap;
use crate::plan::bspline::{CubicBSpline, TurnArcClamping};
use crate::plan::curvature::{peak_curvature, segment_peak_curvature, solve_min_interior_angle};
use crate::plan::SplineCollisionExt;
use crate::rng::Rng;

use prune::prune_waypoints;
use result::CandidateSolution;
use sampler::Sampler;
use tree::SearchTree;

/// Shared immutable context for a single [`BSplineRrtPlanner::plan`] invocation.
struct PlanContext<'a> {
    config: &'a PlannerConfig,
    map: &'a dyn CollisionMap,
    radius: f64,
    footprint: &'a crate::vehicle::VehicleFootprint,
    k_max: f64,
}

impl<'a> PlanContext<'a> {
    fn new(config: &'a PlannerConfig, map: &'a dyn CollisionMap) -> Self {
        Self {
            config,
            map,
            radius: config.vehicle.collision_radius,
            footprint: &config.vehicle.footprint,
            k_max: config.vehicle.max_curvature(),
        }
    }

    /// Verifies that an existing tree edge `parent_idx -> child_idx` (and its turning arc, if any)
    /// remains collision-free in `self.map` during incremental replanning.
    fn is_existing_tree_edge_valid(
        &self,
        tree: &SearchTree,
        parent_idx: usize,
        child_idx: usize,
    ) -> bool {
        let parent_node = tree.node(parent_idx);
        let parent_pos = parent_node.pose.position();
        let child_pos = tree.node(child_idx).pose.position();
        if !self.is_tree_edge_free(tree, parent_pos, child_pos) {
            return false;
        }
        if self.config.check_spline_arc_collision && parent_node.parent.is_some() {
            let grand_parent = tree.parent_pos(parent_idx);
            if !self.is_tree_turn_arc_free(
                tree,
                grand_parent,
                parent_pos,
                child_pos,
                parent_node.parent == Some(0),
                false,
            ) {
                return false;
            }
        }
        true
    }

    /// Checks a straight rear-axle edge `a -> b` with the vehicle oriented at `vehicle_heading`.
    #[inline]
    fn is_directed_segment_free(&self, a: Vec2, b: Vec2, vehicle_heading: f64) -> bool {
        self.map
            .is_segment_footprint_free(a, b, vehicle_heading, self.footprint)
    }

    /// Checks a tree edge `from -> to`, accounting for goal-tree backward growth so asymmetric
    /// vehicle footprints always face true forward travel direction.
    #[inline]
    fn is_tree_edge_free(&self, tree: &SearchTree, from: Vec2, to: Vec2) -> bool {
        let heading = if tree.is_goal_tree() {
            (from - to).angle()
        } else {
            (to - from).angle()
        };
        self.is_directed_segment_free(from, to, heading)
    }

    /// Checks a turning corner `(parent_pos, corner_pos, child_pos)` in `tree`, reversing point
    /// order and clamping flags on the goal tree so asymmetric footprints sweep forward.
    #[inline]
    fn is_tree_turn_arc_free(
        &self,
        tree: &SearchTree,
        parent_pos: Vec2,
        corner_pos: Vec2,
        child_pos: Vec2,
        clamp_parent_side: bool,
        clamp_child_side: bool,
    ) -> bool {
        let samples = self.config.spline_arc_samples_per_span;
        if tree.is_goal_tree() {
            self.map.is_clamped_turn_arc_footprint_free(
                child_pos,
                corner_pos,
                parent_pos,
                TurnArcClamping::from_flags(clamp_child_side, clamp_parent_side),
                self.footprint,
                samples,
            )
        } else {
            self.map.is_clamped_turn_arc_footprint_free(
                parent_pos,
                corner_pos,
                child_pos,
                TurnArcClamping::from_flags(clamp_parent_side, clamp_child_side),
                self.footprint,
                samples,
            )
        }
    }

    /// `New_Node(q_rand, q_near)` from Section III-A & Fig. 7:
    /// clamps step length to `[d_min, d_max]` and projects onto the reachable curvature cone
    /// by solving `k_peak(L, r, alpha_min) = k_max` when `q_rand` lies outside the cone.
    fn new_node(
        &self,
        tree: &SearchTree,
        near_idx: usize,
        q_rand: Pose2D,
        rng: &mut Rng,
    ) -> Option<Pose2D> {
        let near = tree.node(near_idx).pose;
        let near_pos = near.position();
        let parent_pos = tree.parent_pos(near_idx);

        let incoming_vec = near_pos - parent_pos;
        let l_in = incoming_vec.norm();
        if l_in <= 1e-9 {
            return None;
        }
        let fwd_dir = incoming_vec / l_in;
        let back_dir = -fwd_dir;

        let raw = q_rand.position() - near_pos;
        let raw_len = raw.norm();
        let (desired_dir, l_out) = if raw_len <= 1e-9 {
            (fwd_dir, self.config.d_min)
        } else {
            (
                raw / raw_len,
                raw_len.clamp(self.config.d_min, self.config.d_max),
            )
        };

        let r = l_out / l_in;
        let alpha = interior_angle(back_dir, desired_dir);
        let k_peak = peak_curvature(l_in, r, alpha, self.config.curvature_mode);

        let final_dir = if k_peak <= self.k_max {
            desired_dir
        } else {
            // Project onto the boundary of the continuous reachable cone (Fig. 7).
            let alpha_min =
                solve_min_interior_angle(l_in, r, self.k_max, self.config.curvature_mode);
            let max_deflection = (PI - alpha_min).max(0.0);
            let cross = fwd_dir.cross(desired_dir);
            let sign = if cross > 1e-12 {
                1.0
            } else if cross < -1e-12 {
                -1.0
            } else if rng.next_f64() < 0.5 {
                1.0
            } else {
                -1.0
            };
            fwd_dir.rotate(sign * max_deflection)
        };

        let new_pos = near_pos + final_dir * l_out;
        if !self.config.bounds.contains(new_pos) {
            return None;
        }
        Some(Pose2D::new(new_pos.x, new_pos.y, final_dir.angle()))
    }

    fn choose_best_parent(&self, tree: &SearchTree, default_parent: usize, new_pos: Vec2) -> usize {
        let mut best_parent = default_parent;
        let mut best_cost = tree.node(default_parent).cost
            + tree.node(default_parent).pose.position().distance(new_pos);

        let candidates = tree.kdtree().within_radius(new_pos, self.config.d_max);
        for (cand_idx, dist) in candidates.into_iter().take(8) {
            if cand_idx == default_parent || dist < self.config.d_min {
                continue;
            }
            let cand_node = tree.node(cand_idx);
            if !cand_node.expandable {
                continue;
            }
            let cand_cost = cand_node.cost + dist;
            if cand_cost >= best_cost {
                continue;
            }
            let cand_pos = cand_node.pose.position();
            let cand_parent = tree.parent_pos(cand_idx);
            let k =
                segment_peak_curvature(cand_parent, cand_pos, new_pos, self.config.curvature_mode);
            if k <= self.k_max
                && self.is_tree_edge_free(tree, cand_pos, new_pos)
                && (!self.config.check_spline_arc_collision
                    || cand_node.parent.is_none()
                    || self.is_tree_turn_arc_free(
                        tree,
                        cand_parent,
                        cand_pos,
                        new_pos,
                        cand_node.parent == Some(0),
                        false,
                    ))
            {
                best_parent = cand_idx;
                best_cost = cand_cost;
            }
        }
        best_parent
    }

    fn extend_tree(
        &self,
        tree: &mut SearchTree,
        parent_idx: usize,
        new_pos: Vec2,
    ) -> Option<usize> {
        let parent_node = tree.node(parent_idx);
        let parent_pos = parent_node.pose.position();
        let has_parent = parent_node.parent.is_some();

        let dist = parent_pos.distance(new_pos);
        if dist < self.config.d_min * 0.999 {
            return None;
        }
        let grand_parent = tree.parent_pos(parent_idx);
        let k = segment_peak_curvature(
            grand_parent,
            parent_pos,
            new_pos,
            self.config.curvature_mode,
        );
        if k > self.k_max + 1e-9 {
            return None;
        }
        if !self.is_tree_edge_free(tree, parent_pos, new_pos) {
            return None;
        }
        if self.config.check_spline_arc_collision
            && has_parent
            && !self.is_tree_turn_arc_free(
                tree,
                grand_parent,
                parent_pos,
                new_pos,
                parent_node.parent == Some(0),
                false,
            )
        {
            return None;
        }
        let heading = (new_pos - parent_pos).angle();
        Some(tree.add_node(Pose2D::new(new_pos.x, new_pos.y, heading), parent_idx))
    }

    /// Nonholonomic Bi-RRT* subtree rewiring around newly added `new_idx`:
    /// re-parents nearby nodes to `new_idx` whenever doing so strictly reduces cumulative cost
    /// AND preserves curvature and collision feasibility for both the new incoming edge at
    /// `new_idx` and EVERY existing outgoing child edge of the rewired node.
    fn rewire_neighbors(&self, tree: &mut SearchTree, new_idx: usize) -> usize {
        if !self.config.enable_rewiring || self.config.rewire_max_neighbors == 0 {
            return 0;
        }
        let new_node = tree.node(new_idx);
        let new_pos = new_node.pose.position();
        let new_cost = new_node.cost;
        let new_has_parent = new_node.parent.is_some();
        let new_parent_is_root = new_node.parent == Some(0);
        let new_parent_pos = tree.parent_pos(new_idx);

        let candidates = tree.kdtree().within_radius(new_pos, self.config.d_max);
        let mut rewired = 0usize;

        for (cand_idx, dist) in candidates
            .into_iter()
            .take(self.config.rewire_max_neighbors)
        {
            if cand_idx == new_idx || tree.is_protected(cand_idx) || dist < self.config.d_min {
                continue;
            }
            if tree.node(cand_idx).parent == Some(new_idx) {
                continue;
            }
            // Strict cost improvement simultaneously guarantees cycle-freedom because costs
            // increase strictly along every root-to-node chain.
            let proposed_cost = new_cost + dist;
            if proposed_cost + 1e-6 >= tree.node(cand_idx).cost {
                continue;
            }

            let cand_pos = tree.node(cand_idx).pose.position();

            // 1. Incoming corner at `new_idx`: (parent(new_idx), new_idx, cand_idx).
            if segment_peak_curvature(
                new_parent_pos,
                new_pos,
                cand_pos,
                self.config.curvature_mode,
            ) > self.k_max
            {
                continue;
            }

            // 2. Straight edge collision check for `new_idx -> cand_idx`.
            if !self.is_tree_edge_free(tree, new_pos, cand_pos) {
                continue;
            }

            // 3. Turn-arc collision check at `new_idx` (if `new_idx` has a real parent).
            if self.config.check_spline_arc_collision
                && new_has_parent
                && !self.is_tree_turn_arc_free(
                    tree,
                    new_parent_pos,
                    new_pos,
                    cand_pos,
                    new_parent_is_root,
                    false,
                )
            {
                continue;
            }

            // 4. Nonholonomic child-edge feasibility check: EVERY existing outgoing child of
            // `cand_idx` sees a new incoming leg `new_pos -> cand_pos`.
            let children_feasible = tree.children(cand_idx).iter().all(|&child_idx| {
                let child_pos = tree.node(child_idx).pose.position();
                if segment_peak_curvature(new_pos, cand_pos, child_pos, self.config.curvature_mode)
                    > self.k_max
                {
                    return false;
                }
                if self.config.check_spline_arc_collision
                    && !self.is_tree_turn_arc_free(
                        tree,
                        new_pos,
                        cand_pos,
                        child_pos,
                        new_idx == 0,
                        false,
                    )
                {
                    return false;
                }
                true
            });

            if children_feasible {
                tree.rewire_node(cand_idx, new_idx);
                rewired += 1;
            }
        }
        rewired
    }

    /// Checks whether `idx_a` in `tree_a` can directly `Join` `idx_b` in `tree_b`
    /// with collision freedom and curvature feasibility on BOTH sides (Section III-A).
    fn can_join_nodes(
        &self,
        tree_a: &SearchTree,
        idx_a: usize,
        tree_b: &SearchTree,
        idx_b: usize,
    ) -> bool {
        let node_a = tree_a.node(idx_a);
        let node_b = tree_b.node(idx_b);
        let pos_a = node_a.pose.position();
        let pos_b = node_b.pose.position();
        if pos_a.distance(pos_b) < self.config.d_min {
            return false;
        }

        let parent_a = tree_a.parent_pos(idx_a);
        let parent_b = tree_b.parent_pos(idx_b);

        // Curvature check on tree_a side: (parent_a, pos_a, pos_b).
        if segment_peak_curvature(parent_a, pos_a, pos_b, self.config.curvature_mode) > self.k_max {
            return false;
        }

        // Curvature check on tree_b side: (pos_a, pos_b, parent_b).
        if segment_peak_curvature(pos_a, pos_b, parent_b, self.config.curvature_mode) > self.k_max {
            return false;
        }

        // Straight bridge collision check in true start-to-goal travel direction.
        let bridge_heading = if tree_a.is_goal_tree() {
            (pos_a - pos_b).angle()
        } else {
            (pos_b - pos_a).angle()
        };
        if !self.is_directed_segment_free(pos_a, pos_b, bridge_heading) {
            return false;
        }

        // Optional actual cubic B-spline corner arc collision checks on both sides,
        // using exact boundary clamping and forward vehicle orientation.
        if self.config.check_spline_arc_collision {
            if node_a.parent.is_some()
                && !self.is_tree_turn_arc_free(
                    tree_a,
                    parent_a,
                    pos_a,
                    pos_b,
                    node_a.parent == Some(0),
                    node_b.parent.is_none(),
                )
            {
                return false;
            }
            if node_b.parent.is_some()
                && !self.is_tree_turn_arc_free(
                    tree_b,
                    parent_b,
                    pos_b,
                    pos_a,
                    node_b.parent == Some(0),
                    node_a.parent.is_none(),
                )
            {
                return false;
            }
        }
        true
    }

    fn try_join(&self, tree_a: &SearchTree, idx_a: usize, tree_b: &SearchTree) -> Option<usize> {
        let pos_a = tree_a.node(idx_a).pose.position();
        let candidates = tree_b
            .kdtree()
            .k_nearest_euclidean(pos_a, self.config.join_k_nearest.max(1));
        candidates
            .into_iter()
            .map(|(cand_b, _)| cand_b)
            .find(|&cand_b| self.can_join_nodes(tree_a, idx_a, tree_b, cand_b))
    }

    /// Performs optional greedy RRT-Connect steps from `last_added` toward the nearest node in `other`.
    /// Returns `(final_active_idx, joined_other_idx)`.
    fn greedy_connect(
        &self,
        active: &mut SearchTree,
        mut last_added: usize,
        other: &SearchTree,
        rng: &mut Rng,
    ) -> (usize, Option<usize>) {
        if self.config.greedy_connect_steps == 0 {
            return (last_added, None);
        }
        let target_candidates = other
            .kdtree()
            .k_nearest_euclidean(active.node(last_added).pose.position(), 1);
        let Some(&(target_idx, _)) = target_candidates.first() else {
            return (last_added, None);
        };

        let target_pos = other.node(target_idx).pose.position();
        let target_pose = Pose2D::new(
            target_pos.x,
            target_pos.y,
            (target_pos - active.node(last_added).pose.position()).angle(),
        );

        for _ in 0..self.config.greedy_connect_steps {
            let dist = active.node(last_added).pose.position().distance(target_pos);
            if dist < self.config.d_min {
                break;
            }
            let Some(step_pose) = self.new_node(active, last_added, target_pose, rng) else {
                break;
            };
            let Some(step_idx) = self.extend_tree(active, last_added, step_pose.position()) else {
                break;
            };
            last_added = step_idx;
            if let Some(other_idx) = self.try_join(active, last_added, other) {
                return (last_added, Some(other_idx));
            }
        }
        (last_added, None)
    }

    fn build_candidate_solution(
        &self,
        tree_s: &SearchTree,
        s_idx: usize,
        tree_g: &SearchTree,
        g_idx: usize,
    ) -> Option<CandidateSolution> {
        let mut raw = tree_s.path_from_root(s_idx);
        let mut goal_part = tree_g.path_from_root(g_idx);
        goal_part.reverse();
        raw.extend(goal_part);

        let pruned = prune_waypoints(
            self,
            &raw,
            tree_s.has_heading_anchor(),
            tree_g.has_heading_anchor(),
        );

        let spline = CubicBSpline::from_waypoints(&pruned);

        // Final full-curve safety check when spline-arc collision checking is enabled.
        // Dense sampling ensures negligible chord sagitta even on long pruned spans.
        let verify_samples = (pruned.len() * 32).max(400);
        if self.config.check_spline_arc_collision
            && !self
                .map
                .is_spline_footprint_free(&spline, self.footprint, verify_samples)
        {
            // Fall back to raw waypoints if pruning introduced a tiny grazing collision.
            let raw_spline = CubicBSpline::from_waypoints(&raw);
            let raw_samples = (raw.len() * 32).max(400);
            if !self
                .map
                .is_spline_footprint_free(&raw_spline, self.footprint, raw_samples)
            {
                return None;
            }
            let cost = self.evaluate_cost(&raw_spline);
            return Some(CandidateSolution {
                cost,
                raw_waypoints: raw.clone(),
                waypoints: raw,
                spline: raw_spline,
            });
        }

        let cost = self.evaluate_cost(&spline);
        Some(CandidateSolution {
            cost,
            raw_waypoints: raw,
            waypoints: pruned,
            spline,
        })
    }

    fn evaluate_cost(&self, spline: &CubicBSpline) -> f64 {
        let len = spline.arc_length(160);
        if self.config.curvature_cost_weight > 0.0 {
            len + self.config.curvature_cost_weight * spline.curvature_energy(160)
        } else {
            len
        }
    }
}

/// Randomized Bidirectional B-Spline Parameterization Motion Planner.
#[derive(Debug, Clone)]
pub struct BSplineRrtPlanner {
    config: PlannerConfig,
}

impl BSplineRrtPlanner {
    /// Creates a new planner with the given configuration.
    #[must_use]
    pub fn new(config: PlannerConfig) -> Self {
        Self { config }
    }

    /// Returns a reference to the planner configuration.
    #[inline]
    #[must_use]
    pub fn config(&self) -> &PlannerConfig {
        &self.config
    }

    /// Plans a collision-free, `C^2`-continuous, curvature-bounded cubic B-spline path
    /// from `start` to `goal`.
    ///
    /// # Errors
    /// Returns [`PlanError::InvalidConfig`] if the configuration is invalid,
    /// [`PlanError::StartInCollision`] or [`PlanError::GoalInCollision`] if an endpoint
    /// is out of bounds or colliding, or [`PlanError::MaxIterationsReached`] if no
    /// feasible path is found within [`PlannerConfig::max_iterations`].
    pub fn plan(
        &self,
        start: Pose2D,
        goal: Pose2D,
        map: &dyn CollisionMap,
    ) -> Result<PlanResult, PlanError> {
        self.config.validate()?;

        let ctx = PlanContext::new(&self.config, map);

        if !self.config.bounds.contains(start.position())
            || !map.is_pose_footprint_free(start, ctx.footprint)
        {
            return Err(PlanError::StartInCollision);
        }
        if !self.config.bounds.contains(goal.position())
            || !map.is_pose_footprint_free(goal, ctx.footprint)
        {
            return Err(PlanError::GoalInCollision);
        }

        let mut rng = Rng::from_seed(self.config.seed);

        let mut tree_s = SearchTree::init(start, false, &ctx);
        // Goal tree grows backward from goal, so its root heading is flipped by pi.
        let goal_reversed = Pose2D::new(goal.x, goal.y, wrap_angle(goal.theta + PI));
        let mut tree_g = SearchTree::init(goal_reversed, true, &ctx);

        let mut best: Option<CandidateSolution> = None;
        let mut first_solution_iter: Option<usize> = None;
        let mut solutions_found = 0usize;
        let mut rewired_nodes = 0usize;

        // Fast path: check if initial start and goal tree tips can connect immediately.
        let s_tip = tree_s.tip_index();
        let g_tip = tree_g.tip_index();
        if ctx.can_join_nodes(&tree_s, s_tip, &tree_g, g_tip) {
            if let Some(candidate) = ctx.build_candidate_solution(&tree_s, s_tip, &tree_g, g_tip) {
                solutions_found += 1;
                first_solution_iter = Some(0);
                if self.config.anytime_iterations == 0 {
                    return Ok(candidate.finalize(
                        0,
                        0,
                        solutions_found,
                        tree_s.len(),
                        tree_g.len(),
                        rewired_nodes,
                    ));
                }
                best = Some(candidate);
            }
        }

        let sampler = Sampler::new(&ctx, start.position(), goal.position());
        let mut expand_start = true;
        let mut total_iters = 0usize;

        loop {
            // Termination check.
            if let Some(first_it) = first_solution_iter {
                if total_iters >= first_it + self.config.anytime_iterations {
                    break;
                }
            } else if total_iters >= self.config.max_iterations {
                return Err(PlanError::MaxIterationsReached {
                    iterations: total_iters,
                    start_tree_nodes: tree_s.len(),
                    goal_tree_nodes: tree_g.len(),
                });
            }

            total_iters += 1;

            // Sample q_rand (Informed ellipse during anytime phase, or Bridge Test / Uniform).
            // Since curvature energy >= 0, `arc_length <= cost`, so `best.cost` defines an
            // admissible informed ellipse for both pure-length and curvature-weighted objectives.
            let best_cost_opt = best.as_ref().map(|c| c.cost);
            let q_rand = sampler.sample(&mut rng, best_cost_opt);

            let (active, other) = if expand_start {
                (&mut tree_s, &tree_g)
            } else {
                (&mut tree_g, &tree_s)
            };

            // Nearest_Neighbour (Equation 7 via exact KD-tree).
            let Some((near_idx, _)) = active.kdtree().nearest_pose(
                q_rand,
                self.config.heading_weight,
                self.config.wrap_heading_metric,
            ) else {
                expand_start = !expand_start;
                continue;
            };

            // New_Node: clamp step to [d_min, d_max] and project onto reachable curvature cone.
            let Some(new_pose) = ctx.new_node(active, near_idx, q_rand, &mut rng) else {
                expand_start = !expand_start;
                continue;
            };

            // Optional RRT*-style local parent selection minimizing cumulative cost.
            let chosen_parent = if self.config.enable_local_parent_optimization {
                ctx.choose_best_parent(active, near_idx, new_pose.position())
            } else {
                near_idx
            };

            // Extend: verify feasibility and collision freedom.
            let Some(mut last_added) = ctx.extend_tree(active, chosen_parent, new_pose.position())
            else {
                expand_start = !expand_start;
                continue;
            };

            // Nonholonomic Bi-RRT* subtree rewiring around the newly added node.
            rewired_nodes += ctx.rewire_neighbors(active, last_added);

            // Join: attempt to connect to k-nearest nodes in the opposite tree,
            // with optional RRT-Connect greedy multi-step advance.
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
                    let improved = best.as_ref().is_none_or(|b| candidate.cost < b.cost);
                    if improved {
                        best = Some(candidate);
                    }
                    if self.config.anytime_iterations == 0 {
                        break;
                    }
                }
            }

            // Swap(tau_s, tau_g)
            expand_start = !expand_start;
        }

        let best = best.ok_or(PlanError::MaxIterationsReached {
            iterations: total_iters,
            start_tree_nodes: tree_s.len(),
            goal_tree_nodes: tree_g.len(),
        })?;

        Ok(best.finalize(
            total_iters,
            first_solution_iter.unwrap_or(total_iters),
            solutions_found,
            tree_s.len(),
            tree_g.len(),
            rewired_nodes,
        ))
    }
}
