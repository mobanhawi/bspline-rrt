//! Internal RRT search tree with synchronized 2D KD-tree spatial indexing
//! and child adjacency lists supporting full nonholonomic Bi-RRT* subtree rewiring.

use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;

use crate::geometry::{wrap_angle, Pose2D, Vec2};
use crate::kdtree::KdTree2D;

use super::PlanContext;

/// A single node stored inside a [`SearchTree`].
#[derive(Debug, Clone)]
pub(super) struct TreeNode {
    pub(super) pose: Pose2D,
    pub(super) parent: Option<usize>,
    /// Direct child node indices (maintained for nonholonomic RRT* subtree rewiring).
    children: Vec<usize>,
    /// Virtual incoming parent position used only when `parent.is_none()`.
    virtual_parent: Vec2,
    /// Cumulative Euclidean cost from the tree root.
    pub(super) cost: f64,
    /// Whether this node is eligible for nearest-neighbor selection and branching.
    pub(super) expandable: bool,
}

/// RRT search tree pairing an arena of [`TreeNode`]s with a [`KdTree2D`] index.
#[derive(Debug, Clone)]
pub(super) struct SearchTree {
    nodes: Vec<TreeNode>,
    kdtree: KdTree2D,
    /// True if node 1 is a boundary-heading anchor whose edge `0 -> 1` enforces exact heading.
    has_heading_anchor: bool,
    /// True if this tree grows backward from the goal pose (tree edges point opposite to forward travel).
    is_goal_tree: bool,
}

impl SearchTree {
    /// Initializes a search tree at `root`, optionally placing a fixed-heading anchor node.
    pub(super) fn init(root: Pose2D, is_goal_tree: bool, ctx: &PlanContext<'_>) -> Self {
        let mut tree = Self {
            nodes: Vec::with_capacity(256),
            kdtree: KdTree2D::new(),
            has_heading_anchor: false,
            is_goal_tree,
        };
        let heading = root.heading_vec();
        let virtual_parent = root.position() - heading * ctx.config.d_max;
        let vehicle_heading = if is_goal_tree {
            wrap_angle(root.theta + core::f64::consts::PI)
        } else {
            root.theta
        };

        if ctx.config.enforce_boundary_headings {
            // Try placing the fixed-heading anchor node at d_min (or shorter fallback).
            let d_anchor = ctx.config.d_min;
            let candidates = [d_anchor, 0.75 * d_anchor, 0.5 * d_anchor];
            for &dist in &candidates {
                if dist <= 1e-6 {
                    continue;
                }
                let anchor_pos = root.position() + heading * dist;
                if ctx.config.bounds.contains(anchor_pos)
                    && ctx.is_directed_segment_free(root.position(), anchor_pos, vehicle_heading)
                {
                    tree.nodes.push(TreeNode {
                        pose: root,
                        parent: None,
                        children: vec![1],
                        virtual_parent,
                        cost: 0.0,
                        expandable: false,
                    });
                    let anchor_pose = Pose2D::new(anchor_pos.x, anchor_pos.y, root.theta);
                    tree.nodes.push(TreeNode {
                        pose: anchor_pose,
                        parent: Some(0),
                        children: Vec::new(),
                        virtual_parent: root.position(),
                        cost: dist,
                        expandable: true,
                    });
                    tree.kdtree.insert(anchor_pos, anchor_pose.theta, 1);
                    tree.has_heading_anchor = true;
                    return tree;
                }
            }
        }

        // Fallback (or enforce_boundary_headings == false): branch directly from root.
        tree.nodes.push(TreeNode {
            pose: root,
            parent: None,
            children: Vec::new(),
            virtual_parent,
            cost: 0.0,
            expandable: true,
        });
        tree.kdtree.insert(root.position(), root.theta, 0);
        tree
    }

    /// Number of nodes currently stored in this tree.
    #[inline]
    pub(super) fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Index of the most recently added node (guaranteed valid because `init` inserts >= 1 node).
    #[inline]
    pub(super) fn tip_index(&self) -> usize {
        self.nodes.len() - 1
    }

    /// Returns `true` if the tree starts with a protected boundary-heading anchor edge.
    #[inline]
    pub(super) fn has_heading_anchor(&self) -> bool {
        self.has_heading_anchor
    }

    /// Returns `true` if `idx` is the root or a protected boundary-heading anchor node
    /// that must never be rewired to a different parent.
    #[inline]
    pub(super) fn is_protected(&self, idx: usize) -> bool {
        idx == 0 || (self.has_heading_anchor && idx == 1)
    }

    /// Returns `true` if this tree grows backward from the goal pose.
    #[inline]
    pub(super) fn is_goal_tree(&self) -> bool {
        self.is_goal_tree
    }

    /// Returns a reference to node `idx`.
    #[inline]
    pub(super) fn node(&self, idx: usize) -> &TreeNode {
        &self.nodes[idx]
    }

    /// Returns the direct children of node `idx`.
    #[inline]
    pub(super) fn children(&self, idx: usize) -> &[usize] {
        &self.nodes[idx].children
    }

    /// Returns a reference to the spatial KD-tree index.
    #[inline]
    pub(super) fn kdtree(&self) -> &KdTree2D {
        &self.kdtree
    }

    /// Appends a new child node attached to `parent` and indexes it in the KD-tree.
    #[inline]
    pub(super) fn add_node(&mut self, pose: Pose2D, parent: usize) -> usize {
        let p_pos = self.nodes[parent].pose.position();
        let cost = self.nodes[parent].cost + p_pos.distance(pose.position());
        let id = self.nodes.len();
        self.nodes.push(TreeNode {
            pose,
            parent: Some(parent),
            children: Vec::new(),
            virtual_parent: p_pos,
            cost,
            expandable: true,
        });
        self.nodes[parent].children.push(id);
        self.kdtree.insert(pose.position(), pose.theta, id);
        id
    }

    /// Rewires `child_idx` to attach to `new_parent_idx`, updating its incoming heading,
    /// parent/child adjacency lists, KD-tree heading, and propagating the cost reduction
    /// iteratively to every descendant in `child_idx`'s subtree.
    pub(super) fn rewire_node(&mut self, child_idx: usize, new_parent_idx: usize) {
        if self.is_protected(child_idx) || child_idx == new_parent_idx {
            return;
        }
        let old_parent = self.nodes[child_idx].parent;
        if old_parent == Some(new_parent_idx) {
            return;
        }

        if let Some(op) = old_parent {
            self.nodes[op].children.retain(|&c| c != child_idx);
        }

        let new_parent_pos = self.nodes[new_parent_idx].pose.position();
        let child_pos = self.nodes[child_idx].pose.position();
        let new_heading = wrap_angle((child_pos - new_parent_pos).angle());
        let new_cost = self.nodes[new_parent_idx].cost + new_parent_pos.distance(child_pos);
        let cost_delta = new_cost - self.nodes[child_idx].cost;

        self.nodes[child_idx].parent = Some(new_parent_idx);
        self.nodes[child_idx].virtual_parent = new_parent_pos;
        self.nodes[child_idx].pose.theta = new_heading;
        self.nodes[child_idx].cost = new_cost;
        self.nodes[new_parent_idx].children.push(child_idx);

        self.kdtree
            .update_heading(child_pos, child_idx, new_heading);

        // Iteratively propagate `cost_delta` through the entire descendant subtree.
        let mut stack: Vec<usize> = self.nodes[child_idx].children.clone();
        while let Some(desc) = stack.pop() {
            self.nodes[desc].cost += cost_delta;
            stack.extend_from_slice(&self.nodes[desc].children);
        }
    }

    /// Incrementally prunes every subtree rooted at an edge that fails `edge_valid(self, parent, child)`
    /// (used during ERRT / RRT-X dynamic replanning when new obstacles appear).
    ///
    /// Preserves root `0`, compacts surviving connected nodes, updates parent/child adjacency lists,
    /// rebuilds the synchronized [`KdTree2D`], and returns `(survived_nodes, pruned_nodes)`.
    pub(super) fn prune_invalid<F>(&mut self, mut edge_valid: F) -> (usize, usize)
    where
        F: FnMut(&Self, usize, usize) -> bool,
    {
        let old_len = self.nodes.len();
        if old_len <= 1 {
            return (old_len, 0);
        }

        // BFS from root `0`, accepting each child only if its incoming edge and arc remain valid.
        let mut keep = vec![false; old_len];
        keep[0] = true;
        let mut queue = VecDeque::with_capacity(old_len);
        queue.push_back(0usize);

        while let Some(u) = queue.pop_front() {
            let children_len = self.nodes[u].children.len();
            for c_i in 0..children_len {
                let v = self.nodes[u].children[c_i];
                if !keep[v] && edge_valid(self, u, v) {
                    keep[v] = true;
                    queue.push_back(v);
                }
            }
        }

        let mut old_to_new = vec![None; old_len];
        let mut new_nodes = Vec::with_capacity(old_len);
        for (old_idx, &kept) in keep.iter().enumerate() {
            if kept {
                old_to_new[old_idx] = Some(new_nodes.len());
                new_nodes.push(self.nodes[old_idx].clone());
            }
        }

        let survived = new_nodes.len();
        let pruned = old_len - survived;
        let anchor_survived =
            self.has_heading_anchor && old_to_new.get(1).copied().flatten() == Some(1);
        self.has_heading_anchor = anchor_survived;

        let mut new_kdtree = KdTree2D::new();
        for (new_idx, node) in new_nodes.iter_mut().enumerate() {
            node.parent = node.parent.and_then(|p| old_to_new[p]);
            node.children.clear();
            if new_idx == 0 {
                node.expandable = !anchor_survived;
            }
        }
        for child_idx in 1..survived {
            if let Some(p) = new_nodes[child_idx].parent {
                new_nodes[p].children.push(child_idx);
            }
        }
        for (idx, node) in new_nodes.iter().enumerate() {
            if node.expandable {
                new_kdtree.insert(node.pose.position(), node.pose.theta, idx);
            }
        }
        new_kdtree.rebuild();

        self.nodes = new_nodes;
        self.kdtree = new_kdtree;
        (survived, pruned)
    }

    /// Returns the incoming parent position of `idx` (or virtual parent if `idx` is root).
    #[inline]
    pub(super) fn parent_pos(&self, idx: usize) -> Vec2 {
        match self.nodes[idx].parent {
            Some(p) => self.nodes[p].pose.position(),
            None => self.nodes[idx].virtual_parent,
        }
    }

    /// Traces waypoints from root (`0`) down to `idx`.
    pub(super) fn path_from_root(&self, mut idx: usize) -> Vec<Vec2> {
        let mut pts = Vec::new();
        loop {
            pts.push(self.nodes[idx].pose.position());
            match self.nodes[idx].parent {
                Some(p) => idx = p,
                None => break,
            }
        }
        pts.reverse();
        pts
    }
}

#[cfg(test)]
mod tests {
    use crate::geometry::Bounds2D;
    use crate::map::{Box2D, ObstacleSet};
    use crate::plan::rrt::PlannerConfig;
    use crate::vehicle::BicycleModel;

    use super::*;

    #[test]
    fn init_places_heading_anchor_when_free_and_falls_back_when_blocked() {
        let bounds = Bounds2D::new(0.0, 0.0, 30.0, 30.0);
        let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);
        let mut cfg = PlannerConfig::new(vehicle, bounds);
        cfg.d_min = 2.0;
        cfg.enforce_boundary_headings = true;

        // Open space -> anchor placed at d_min ahead of root.
        let open = ObstacleSet::new().with_bounds(bounds);
        let ctx_open = PlanContext::new(&cfg, &open);
        let root = Pose2D::new(5.0, 15.0, 0.0);
        let mut tree = SearchTree::init(root, false, &ctx_open);
        assert!(tree.has_heading_anchor());
        assert_eq!(tree.len(), 2);
        assert_eq!(tree.tip_index(), 1);
        assert!(!tree.node(0).expandable);
        assert!(tree.node(1).expandable);
        assert!(tree.node(1).pose.position().distance(Vec2::new(7.0, 15.0)) < 1e-12);

        let child = tree.add_node(Pose2D::new(10.0, 15.0, 0.0), 1);
        assert_eq!(
            tree.path_from_root(child),
            vec![
                Vec2::new(5.0, 15.0),
                Vec2::new(7.0, 15.0),
                Vec2::new(10.0, 15.0)
            ]
        );
        assert_eq!(tree.parent_pos(child), Vec2::new(7.0, 15.0));

        // Obstacle immediately ahead blocks even 0.5*d_min -> falls back to root-only tree.
        let mut blocked = ObstacleSet::new().with_bounds(bounds);
        blocked.add_box(Box2D::new(6.1, 13.0, 8.0, 17.0));
        let ctx_blocked = PlanContext::new(&cfg, &blocked);
        let tree_fb = SearchTree::init(root, false, &ctx_blocked);
        assert!(!tree_fb.has_heading_anchor());
        assert_eq!(tree_fb.len(), 1);
        assert!(tree_fb.node(0).expandable);

        // enforce_boundary_headings = false -> root-only tree even in open space.
        cfg.enforce_boundary_headings = false;
        let ctx_no_anchor = PlanContext::new(&cfg, &open);
        let tree_na = SearchTree::init(root, false, &ctx_no_anchor);
        assert!(!tree_na.has_heading_anchor());
        assert_eq!(tree_na.len(), 1);

        // Even if checker has no workspace bounds, anchor must not be placed outside config.bounds.
        cfg.enforce_boundary_headings = true;
        let unbounded_checker = ObstacleSet::new();
        let ctx_unbounded = PlanContext::new(&cfg, &unbounded_checker);
        let edge_root = Pose2D::new(29.8, 15.0, 0.0);
        let tree_edge = SearchTree::init(edge_root, false, &ctx_unbounded);
        assert!(!tree_edge.has_heading_anchor());
        assert_eq!(tree_edge.len(), 1);
    }

    #[test]
    fn rewire_updates_parent_children_heading_and_propagates_subtree_costs() {
        let bounds = Bounds2D::new(0.0, 0.0, 40.0, 40.0);
        let open = ObstacleSet::new().with_bounds(bounds);
        let vehicle = BicycleModel::from_max_curvature(0.4, 2.5, 1.0);
        let mut cfg = PlannerConfig::new(vehicle, bounds);
        cfg.d_min = 2.0;
        let ctx = PlanContext::new(&cfg, &open);

        let mut tree = SearchTree::init(Pose2D::new(5.0, 5.0, 0.0), false, &ctx);
        // Node 1 is anchor at (7, 5), cost = 2.
        // Build a detour: 1 -> 2(10, 9) -> 3(15, 9) -> 4(19, 9)
        let n2 = tree.add_node(Pose2D::new(10.0, 9.0, 0.9), 1);
        let n3 = tree.add_node(Pose2D::new(15.0, 9.0, 0.0), n2);
        let n4 = tree.add_node(Pose2D::new(19.0, 9.0, 0.0), n3);

        // Shorter direct branch: 1 -> 5(11, 6)
        let n5 = tree.add_node(Pose2D::new(11.0, 6.0, 0.2), 1);

        let old_cost_n3 = tree.node(n3).cost;
        let old_cost_n4 = tree.node(n4).cost;

        // Rewire n3 to parent n5.
        tree.rewire_node(n3, n5);

        assert_eq!(tree.node(n3).parent, Some(n5));
        assert!(!tree.children(n2).contains(&n3));
        assert!(tree.children(n5).contains(&n3));
        assert!(tree.node(n3).cost < old_cost_n3);
        let expected_n3 = tree.node(n5).cost + Vec2::new(11.0, 6.0).distance(Vec2::new(15.0, 9.0));
        assert!((tree.node(n3).cost - expected_n3).abs() < 1e-12);
        // Descendant n4 cost must drop by the exact same delta.
        let delta = expected_n3 - old_cost_n3;
        assert!((tree.node(n4).cost - (old_cost_n4 + delta)).abs() < 1e-12);
        assert_eq!(
            tree.path_from_root(n4),
            vec![
                Vec2::new(5.0, 5.0),
                Vec2::new(7.0, 5.0),
                Vec2::new(11.0, 6.0),
                Vec2::new(15.0, 9.0),
                Vec2::new(19.0, 9.0),
            ]
        );
    }
}
