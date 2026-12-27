//! 2D KD-tree spatial index supporting exact nearest-neighbor queries under the
//! position + heading metric (Equation 7) as well as Euclidean `k`-NN and radius searches.

use alloc::vec::Vec;

#[cfg(all(not(feature = "std"), not(test)))]
use crate::math::FloatExt;

use crate::geometry::{angle_diff, point_to_segment_dist_sq, Pose2D, Vec2};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Axis {
    X,
    Y,
}

impl Axis {
    #[inline]
    fn from_depth(depth: usize) -> Self {
        if depth.is_multiple_of(2) {
            Self::X
        } else {
            Self::Y
        }
    }

    #[inline]
    fn next(self) -> Self {
        match self {
            Self::X => Self::Y,
            Self::Y => Self::X,
        }
    }

    #[inline]
    fn coord(self, p: Vec2) -> f64 {
        match self {
            Self::X => p.x,
            Self::Y => p.y,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct KdEntry {
    pos: Vec2,
    theta: f64,
    id: usize,
}

#[derive(Debug, Clone)]
struct KdNode {
    entry: KdEntry,
    axis: Axis,
    left: Option<usize>,
    right: Option<usize>,
}

impl KdNode {
    /// Returns `(signed_plane_diff, near_child, far_child)` relative to `target`.
    #[inline]
    fn split_children(&self, target: Vec2) -> (f64, Option<usize>, Option<usize>) {
        let diff = self.axis.coord(target) - self.axis.coord(self.entry.pos);
        if diff < 0.0 {
            (diff, self.left, self.right)
        } else {
            (diff, self.right, self.left)
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct PoseQuery {
    target: Pose2D,
    heading_weight: f64,
    wrap_heading: bool,
}

impl PoseQuery {
    #[inline]
    fn cost(&self, entry: &KdEntry) -> f64 {
        let pos_dist = entry.pos.distance(self.target.position());
        let d_theta = if self.wrap_heading {
            angle_diff(self.target.theta, entry.theta).abs()
        } else {
            (self.target.theta - entry.theta).abs()
        };
        pos_dist + self.heading_weight * d_theta
    }
}

/// Dynamic 2D KD-tree with periodic automatic rebalancing to preserve `O(log N)` queries.
#[derive(Debug, Clone)]
pub struct KdTree2D {
    nodes: Vec<KdNode>,
    root: Option<usize>,
    next_rebuild: usize,
}

impl Default for KdTree2D {
    fn default() -> Self {
        Self::new()
    }
}

impl KdTree2D {
    const INITIAL_REBUILD_THRESHOLD: usize = 64;

    /// Creates an empty 2D KD-tree.
    #[must_use]
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            root: None,
            next_rebuild: Self::INITIAL_REBUILD_THRESHOLD,
        }
    }

    /// Builds a balanced 2D KD-tree from a slice of 2D positions in `O(N log N)` time.
    ///
    /// Non-finite points are ignored safely. Each finite point is assigned its original slice
    /// index as its `id` and a heading of `0.0`.
    #[must_use]
    pub fn from_points(points: &[Vec2]) -> Self {
        let mut entries: Vec<KdEntry> = points
            .iter()
            .enumerate()
            .filter_map(|(id, &pos)| {
                pos.is_finite().then_some(KdEntry {
                    pos,
                    theta: 0.0,
                    id,
                })
            })
            .collect();
        let n = entries.len();
        let mut tree = Self {
            nodes: Vec::with_capacity(n),
            root: None,
            next_rebuild: (n * 2).max(Self::INITIAL_REBUILD_THRESHOLD),
        };
        tree.root = tree.build_balanced(&mut entries, 0);
        tree
    }

    /// Number of indexed points.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` if the tree is empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Inserts a node pose with its external `id` into the KD-tree.
    pub fn insert(&mut self, pos: Vec2, theta: f64, id: usize) {
        let entry = KdEntry { pos, theta, id };
        let new_idx = self.nodes.len();
        let Some(mut curr) = self.root else {
            self.nodes.push(KdNode {
                entry,
                axis: Axis::X,
                left: None,
                right: None,
            });
            self.root = Some(0);
            return;
        };

        loop {
            let axis = self.nodes[curr].axis;
            let go_left = axis.coord(pos) < axis.coord(self.nodes[curr].entry.pos);
            let next_axis = axis.next();
            let child_slot = if go_left {
                self.nodes[curr].left
            } else {
                self.nodes[curr].right
            };
            match child_slot {
                Some(child) => curr = child,
                None => {
                    self.nodes.push(KdNode {
                        entry,
                        axis: next_axis,
                        left: None,
                        right: None,
                    });
                    if go_left {
                        self.nodes[curr].left = Some(new_idx);
                    } else {
                        self.nodes[curr].right = Some(new_idx);
                    }
                    break;
                }
            }
        }

        if self.nodes.len() >= self.next_rebuild {
            self.rebuild();
            self.next_rebuild = (self.nodes.len() * 2).max(Self::INITIAL_REBUILD_THRESHOLD);
        }
    }

    /// Updates the stored heading `theta` for an existing entry `(pos, id)` in place
    /// (used when nonholonomic RRT* rewiring changes a node's incoming edge direction).
    ///
    /// Returns `true` if the matching entry was found and updated.
    pub fn update_heading(&mut self, pos: Vec2, id: usize, new_theta: f64) -> bool {
        let Some(root) = self.root else {
            return false;
        };
        self.update_heading_rec(root, pos, id, new_theta)
    }

    fn update_heading_rec(&mut self, idx: usize, pos: Vec2, id: usize, new_theta: f64) -> bool {
        if self.nodes[idx].entry.id == id {
            self.nodes[idx].entry.theta = new_theta;
            return true;
        }
        let (diff, first, second) = self.nodes[idx].split_children(pos);
        if let Some(child) = first {
            if self.update_heading_rec(child, pos, id, new_theta) {
                return true;
            }
        }
        if diff.abs() <= 1e-12 {
            if let Some(child) = second {
                return self.update_heading_rec(child, pos, id, new_theta);
            }
        }
        false
    }

    /// Rebuilds the KD-tree into a perfectly balanced tree.
    pub fn rebuild(&mut self) {
        if self.nodes.len() <= 2 {
            return;
        }
        let mut entries: Vec<KdEntry> = self.nodes.iter().map(|n| n.entry).collect();
        self.nodes.clear();
        self.root = self.build_balanced(&mut entries, 0);
    }

    fn build_balanced(&mut self, slice: &mut [KdEntry], depth: usize) -> Option<usize> {
        if slice.is_empty() {
            return None;
        }
        let axis = Axis::from_depth(depth);
        let mid = slice.len() / 2;
        slice.select_nth_unstable_by(mid, |a, b| axis.coord(a.pos).total_cmp(&axis.coord(b.pos)));

        let entry = slice[mid];
        let idx = self.nodes.len();
        self.nodes.push(KdNode {
            entry,
            axis,
            left: None,
            right: None,
        });

        let (left_slice, right_with_mid) = slice.split_at_mut(mid);
        let right_slice = &mut right_with_mid[1..];
        let left = self.build_balanced(left_slice, depth + 1);
        let right = self.build_balanced(right_slice, depth + 1);
        self.nodes[idx].left = left;
        self.nodes[idx].right = right;
        Some(idx)
    }

    /// Finds the exact nearest node minimizing the paper's Equation (7) metric:
    /// `metric = ||pos - target.pos|| + heading_weight * d_theta`
    ///
    /// Because `|coord - split_coord| <= ||pos - target.pos|| <= metric`, pruning any
    /// half-space with `plane_dist >= best_cost` is 100% exact.
    #[must_use]
    pub fn nearest_pose(
        &self,
        target: Pose2D,
        heading_weight: f64,
        wrap_heading: bool,
    ) -> Option<(usize, f64)> {
        let root = self.root?;
        let query = PoseQuery {
            target,
            heading_weight,
            wrap_heading,
        };
        let mut best = (0usize, f64::INFINITY);
        self.search_nearest_pose(root, &query, &mut best);
        Some(best)
    }

    fn search_nearest_pose(&self, idx: usize, query: &PoseQuery, best: &mut (usize, f64)) {
        let node = &self.nodes[idx];
        let cost = query.cost(&node.entry);
        if cost < best.1 {
            *best = (node.entry.id, cost);
        }

        let (diff, first, second) = node.split_children(query.target.position());
        if let Some(child) = first {
            self.search_nearest_pose(child, query, best);
        }
        if diff.abs() < best.1 {
            if let Some(child) = second {
                self.search_nearest_pose(child, query, best);
            }
        }
    }

    /// Finds up to `k` nearest nodes by Euclidean distance, sorted from nearest to farthest.
    #[must_use]
    pub fn k_nearest_euclidean(&self, target: Vec2, k: usize) -> Vec<(usize, f64)> {
        if k == 0 {
            return Vec::new();
        }
        let Some(root) = self.root else {
            return Vec::new();
        };
        let mut results: Vec<(usize, f64)> = Vec::with_capacity(k + 1);
        self.search_k_nearest(root, target, k, &mut results);
        results
            .into_iter()
            .map(|(id, d_sq)| (id, d_sq.sqrt()))
            .collect()
    }

    fn search_k_nearest(
        &self,
        idx: usize,
        target: Vec2,
        k: usize,
        results: &mut Vec<(usize, f64)>,
    ) {
        let node = &self.nodes[idx];
        let d_sq = node.entry.pos.distance_sq(target);
        if results.len() < k || results.last().is_some_and(|&(_, worst)| d_sq < worst) {
            let pos = results
                .binary_search_by(|a| a.1.total_cmp(&d_sq))
                .unwrap_or_else(|e| e);
            results.insert(pos, (node.entry.id, d_sq));
            if results.len() > k {
                results.pop();
            }
        }

        let (diff, first, second) = node.split_children(target);
        if let Some(child) = first {
            self.search_k_nearest(child, target, k, results);
        }
        let worst_sq = if results.len() < k {
            f64::INFINITY
        } else {
            results.last().map_or(f64::INFINITY, |&(_, d)| d)
        };
        if diff * diff < worst_sq {
            if let Some(child) = second {
                self.search_k_nearest(child, target, k, results);
            }
        }
    }

    /// Returns all nodes within Euclidean `radius` of `target`, sorted nearest-first.
    #[must_use]
    pub fn within_radius(&self, target: Vec2, radius: f64) -> Vec<(usize, f64)> {
        if radius < 0.0 || radius.is_nan() {
            return Vec::new();
        }
        let mut results = Vec::new();
        if let Some(root) = self.root {
            self.search_radius(root, target, radius * radius, &mut results);
        }
        results.sort_by(|a, b| a.1.total_cmp(&b.1));
        results
            .into_iter()
            .map(|(id, d_sq)| (id, d_sq.sqrt()))
            .collect()
    }

    fn search_radius(&self, idx: usize, target: Vec2, r_sq: f64, results: &mut Vec<(usize, f64)>) {
        let node = &self.nodes[idx];
        let d_sq = node.entry.pos.distance_sq(target);
        if d_sq <= r_sq {
            results.push((node.entry.id, d_sq));
        }

        let (diff, first, second) = node.split_children(target);
        if let Some(child) = first {
            self.search_radius(child, target, r_sq, results);
        }
        if diff * diff <= r_sq {
            if let Some(child) = second {
                self.search_radius(child, target, r_sq, results);
            }
        }
    }

    /// Returns `true` if any indexed point lies within Euclidean `radius` of `target`.
    ///
    /// Executes with zero heap allocations and short-circuits on the first hit.
    #[must_use]
    pub fn any_within_radius(&self, target: Vec2, radius: f64) -> bool {
        if !target.is_finite() || !radius.is_finite() || radius < 0.0 {
            return false;
        }
        let Some(root) = self.root else {
            return false;
        };
        self.search_any_radius(root, target, radius * radius)
    }

    fn search_any_radius(&self, idx: usize, target: Vec2, r_sq: f64) -> bool {
        let node = &self.nodes[idx];
        if node.entry.pos.distance_sq(target) <= r_sq {
            return true;
        }

        let (diff, first, second) = node.split_children(target);
        if let Some(child) = first {
            if self.search_any_radius(child, target, r_sq) {
                return true;
            }
        }
        if diff * diff <= r_sq {
            if let Some(child) = second {
                return self.search_any_radius(child, target, r_sq);
            }
        }
        false
    }

    /// Returns `true` if any indexed point lies within Euclidean `radius` of line segment `a -> b`.
    ///
    /// Executes with zero heap allocations and short-circuits on the first hit.
    #[must_use]
    pub fn any_within_segment(&self, a: Vec2, b: Vec2, radius: f64) -> bool {
        if !a.is_finite() || !b.is_finite() || !radius.is_finite() || radius < 0.0 {
            return false;
        }
        let Some(root) = self.root else {
            return false;
        };
        let min_x = a.x.min(b.x) - radius;
        let max_x = a.x.max(b.x) + radius;
        let min_y = a.y.min(b.y) - radius;
        let max_y = a.y.max(b.y) + radius;
        self.search_any_segment(root, a, b, radius * radius, (min_x, max_x, min_y, max_y))
    }

    fn search_any_segment(
        &self,
        idx: usize,
        a: Vec2,
        b: Vec2,
        r_sq: f64,
        seg_aabb: (f64, f64, f64, f64),
    ) -> bool {
        let node = &self.nodes[idx];
        if point_to_segment_dist_sq(node.entry.pos, a, b) <= r_sq {
            return true;
        }

        let split = node.axis.coord(node.entry.pos);
        let (seg_min, seg_max) = match node.axis {
            Axis::X => (seg_aabb.0, seg_aabb.1),
            Axis::Y => (seg_aabb.2, seg_aabb.3),
        };
        let seg_mid = 0.5 * (seg_min + seg_max);
        let (first_dir_left, can_left, can_right) =
            (seg_mid < split, seg_min <= split, seg_max >= split);

        if first_dir_left {
            if can_left {
                if let Some(child) = node.left {
                    if self.search_any_segment(child, a, b, r_sq, seg_aabb) {
                        return true;
                    }
                }
            }
            if can_right {
                if let Some(child) = node.right {
                    return self.search_any_segment(child, a, b, r_sq, seg_aabb);
                }
            }
        } else {
            if can_right {
                if let Some(child) = node.right {
                    if self.search_any_segment(child, a, b, r_sq, seg_aabb) {
                        return true;
                    }
                }
            }
            if can_left {
                if let Some(child) = node.left {
                    return self.search_any_segment(child, a, b, r_sq, seg_aabb);
                }
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use core::f64::consts::PI;

    use crate::rng::Rng;

    use super::*;

    #[test]
    fn default_and_empty_tree_queries() {
        let mut tree = KdTree2D::default();
        assert!(tree.is_empty());
        assert_eq!(tree.len(), 0);
        assert!(tree
            .nearest_pose(Pose2D::new(0.0, 0.0, 0.0), 1.0, true)
            .is_none());
        assert!(tree.k_nearest_euclidean(Vec2::new(0.0, 0.0), 5).is_empty());
        assert!(tree.within_radius(Vec2::new(0.0, 0.0), 10.0).is_empty());
        tree.rebuild();
        assert!(tree.is_empty());
    }

    #[test]
    fn single_node_tree_queries() {
        let mut tree = KdTree2D::new();
        tree.insert(Vec2::new(3.0, 4.0), 0.5, 42);
        assert!(!tree.is_empty());
        assert_eq!(tree.len(), 1);

        let (id, cost) = tree
            .nearest_pose(Pose2D::new(0.0, 0.0, 0.5), 1.0, true)
            .unwrap();
        assert_eq!(id, 42);
        assert!((cost - 5.0).abs() < 1e-12);

        assert!(tree.k_nearest_euclidean(Vec2::new(0.0, 0.0), 0).is_empty());
        assert_eq!(
            tree.k_nearest_euclidean(Vec2::new(0.0, 0.0), 5),
            vec![(42, 5.0)]
        );

        assert_eq!(
            tree.within_radius(Vec2::new(0.0, 0.0), 5.0),
            vec![(42, 5.0)]
        );
        assert!(tree.within_radius(Vec2::new(0.0, 0.0), 4.99).is_empty());
        assert!(tree.within_radius(Vec2::new(3.0, 4.0), -1.0).is_empty());
        assert!(tree.within_radius(Vec2::new(3.0, 4.0), f64::NAN).is_empty());
    }

    #[test]
    fn duplicate_coordinates_before_and_after_rebuild() {
        let mut tree = KdTree2D::new();
        let dup = Vec2::new(5.0, 5.0);
        let headings = [-2.5, -1.0, 0.0, 0.25, 1.5, PI];
        for (i, &theta) in headings.iter().enumerate() {
            tree.insert(dup, theta, i);
        }
        // Also insert surrounding points so rebuild exercises splits across duplicates.
        for i in 0..80 {
            tree.insert(Vec2::new((i % 10) as f64, (i / 10) as f64), 0.0, 100 + i);
        }

        for rebuild_phase in 0..2 {
            if rebuild_phase == 1 {
                tree.rebuild();
            }
            // Query at the duplicate location with target heading 0.25 -> must select id 3.
            let (id, cost) = tree
                .nearest_pose(Pose2D::new(5.0, 5.0, 0.25), 2.0, true)
                .unwrap();
            assert_eq!(id, 3);
            assert!(cost < 1e-12);

            // Radius 0.0 must return all 7 points at (5.0, 5.0) (6 duplicates + grid point (5,5)).
            let at_zero = tree.within_radius(dup, 0.0);
            assert_eq!(at_zero.len(), 7);
            for &(_, d) in &at_zero {
                assert!(d < 1e-12);
            }

            // k_nearest with k = 4 must return 4 points at distance 0.0.
            let knn = tree.k_nearest_euclidean(dup, 4);
            assert_eq!(knn.len(), 4);
            for &(_, d) in &knn {
                assert!(d < 1e-12);
            }
        }
    }

    #[test]
    fn within_radius_and_rebalance_thresholds_match_brute_force() {
        let mut rng = Rng::from_seed(2025);
        let mut tree = KdTree2D::new();
        let mut pts: Vec<(Vec2, f64, usize)> = Vec::new();

        // Insert > 512 points, crossing multiple auto-rebalance thresholds (64, 128, 256, 512).
        let checkpoints = [1usize, 63, 64, 65, 128, 256, 257, 512, 600];
        for i in 0..600 {
            let p = Vec2::new(rng.range_f64(-40.0, 40.0), rng.range_f64(-40.0, 40.0));
            let th = rng.range_f64(-PI, PI);
            tree.insert(p, th, i);
            pts.push((p, th, i));

            if checkpoints.contains(&(i + 1)) {
                assert_eq!(tree.len(), i + 1);
                for _ in 0..10 {
                    let q = Vec2::new(rng.range_f64(-45.0, 45.0), rng.range_f64(-45.0, 45.0));
                    let r = rng.range_f64(0.0, 20.0);
                    let got = tree.within_radius(q, r);
                    let mut expected: Vec<(usize, f64)> = pts
                        .iter()
                        .filter_map(|&(pos, _, id)| {
                            let d = pos.distance(q);
                            (d <= r + 1e-12).then_some((id, d))
                        })
                        .collect();
                    // Filter strictly by d_sq <= r*r to match exact predicate.
                    expected.retain(|&(id, _)| pts[id].0.distance_sq(q) <= r * r);
                    expected.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

                    let mut got_sorted = got.clone();
                    got_sorted.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

                    assert_eq!(
                        got.len(),
                        expected.len(),
                        "within_radius count mismatch at N={}",
                        i + 1
                    );
                    for (a, b) in got_sorted.iter().zip(expected.iter()) {
                        assert_eq!(a.0, b.0);
                        assert!((a.1 - b.1).abs() < 1e-10);
                    }
                }
            }
        }
    }

    #[test]
    fn from_points_and_zero_alloc_radius_and_segment_queries_match_brute_force() {
        let mut rng = Rng::from_seed(54321);
        let mut pts = Vec::with_capacity(250);
        for _ in 0..248 {
            pts.push(Vec2::new(
                rng.range_f64(-30.0, 30.0),
                rng.range_f64(-30.0, 30.0),
            ));
        }
        // Include malformed non-finite points to verify safe filtering.
        pts.push(Vec2::new(f64::NAN, 1.0));
        pts.push(Vec2::new(2.0, f64::INFINITY));

        let tree = KdTree2D::from_points(&pts);
        assert_eq!(tree.len(), 248);

        let finite_pts: Vec<Vec2> = pts.into_iter().filter(|p| p.is_finite()).collect();
        for _ in 0..100 {
            let q = Vec2::new(rng.range_f64(-35.0, 35.0), rng.range_f64(-35.0, 35.0));
            let r = rng.range_f64(0.0, 6.0);
            let expected_pt = finite_pts.iter().any(|&p| p.distance_sq(q) <= r * r);
            assert_eq!(tree.any_within_radius(q, r), expected_pt);

            let a = Vec2::new(rng.range_f64(-35.0, 35.0), rng.range_f64(-35.0, 35.0));
            let b = Vec2::new(rng.range_f64(-35.0, 35.0), rng.range_f64(-35.0, 35.0));
            let expected_seg = finite_pts
                .iter()
                .any(|&p| point_to_segment_dist_sq(p, a, b) <= r * r);
            assert_eq!(tree.any_within_segment(a, b, r), expected_seg);
        }

        // Edge cases: non-finite queries / negative radius.
        assert!(!tree.any_within_radius(Vec2::new(f64::NAN, 0.0), 5.0));
        assert!(!tree.any_within_radius(Vec2::new(0.0, 0.0), -1.0));
        assert!(!tree.any_within_segment(Vec2::new(f64::NAN, 0.0), Vec2::new(1.0, 0.0), 5.0));
        assert!(!tree.any_within_segment(Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), -0.5));
    }
}
