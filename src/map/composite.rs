//! Composite map backend for fusing multiple heterogeneous [`CollisionMap`] implementations.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;

use crate::geometry::{Bounds2D, Vec2};

use super::CollisionMap;

/// Combines multiple [`CollisionMap`] backends (for example, a live LIDAR
/// [`super::OccupancyGrid2D`] fused with static geometric [`super::ObstacleSet`] keep-out zones
/// or a [`super::PointObstacleMap`] from radar/depth perception).
#[derive(Default)]
pub struct CompositeMap {
    maps: Vec<Box<dyn CollisionMap>>,
}

impl fmt::Debug for CompositeMap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompositeMap")
            .field("num_maps", &self.maps.len())
            .finish()
    }
}

impl CompositeMap {
    /// Creates an empty composite map.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a map layer to the composite map (builder style).
    #[must_use]
    pub fn with_map<M: CollisionMap + 'static>(mut self, map: M) -> Self {
        self.maps.push(Box::new(map));
        self
    }

    /// Backwards-compatible builder alias for [`Self::with_map`].
    #[must_use]
    pub fn with_checker<M: CollisionMap + 'static>(self, map: M) -> Self {
        self.with_map(map)
    }

    /// Pushes a map layer onto the composite map.
    pub fn push<M: CollisionMap + 'static>(&mut self, map: M) -> &mut Self {
        self.maps.push(Box::new(map));
        self
    }

    /// Returns the number of child map layers.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.maps.len()
    }

    /// Returns `true` if no child map layers are registered.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.maps.is_empty()
    }
}

impl CollisionMap for CompositeMap {
    fn is_point_free(&self, p: Vec2, radius: f64) -> bool {
        if !p.is_finite() || !radius.is_finite() || radius < 0.0 {
            return false;
        }
        self.maps.iter().all(|m| m.is_point_free(p, radius))
    }

    fn is_segment_free(&self, a: Vec2, b: Vec2, radius: f64) -> bool {
        if !a.is_finite() || !b.is_finite() || !radius.is_finite() || radius < 0.0 {
            return false;
        }
        self.maps.iter().all(|m| m.is_segment_free(a, b, radius))
    }

    /// Returns the bounding union of all bounded child map layers, or `None` if all layers
    /// are unbounded.
    fn bounds(&self) -> Option<Bounds2D> {
        self.maps
            .iter()
            .filter_map(|m| m.bounds())
            .reduce(Bounds2D::union)
    }
}

#[cfg(test)]
mod tests {
    use alloc::format;

    use crate::map::{Box2D, Circle2D, ObstacleSet};

    use super::*;

    #[test]
    fn empty_composite_map_treats_space_as_free() {
        let empty = CompositeMap::new();
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.bounds(), None);
        assert!(empty.is_point_free(Vec2::new(0.0, 0.0), 1.0));
        assert!(empty.is_segment_free(Vec2::new(-100.0, 0.0), Vec2::new(100.0, 0.0), 2.0));
        assert!(format!("{empty:?}").contains("num_maps: 0"));
    }

    #[test]
    fn composite_map_unions_child_obstacles_and_bounds() {
        let mut obs_a = ObstacleSet::new().with_bounds(Bounds2D::new(0.0, 0.0, 15.0, 15.0));
        obs_a.add_box(Box2D::new(0.0, 0.0, 4.0, 4.0));

        let mut obs_b = ObstacleSet::new().with_bounds(Bounds2D::new(-5.0, 0.0, 20.0, 18.0));
        obs_b.add_circle(Circle2D::new(Vec2::new(10.0, 10.0), 2.0));

        let mut composite = CompositeMap::new().with_map(obs_a);
        composite.push(obs_b);
        assert!(!composite.is_empty());
        assert_eq!(composite.len(), 2);
        assert_eq!(
            composite.bounds(),
            Some(Bounds2D::new(-5.0, 0.0, 20.0, 18.0))
        );

        assert!(!composite.is_point_free(Vec2::new(2.0, 2.0), 0.5));
        assert!(!composite.is_point_free(Vec2::new(10.0, 10.0), 0.5));
        assert!(composite.is_point_free(Vec2::new(6.0, 6.0), 0.5));

        assert!(!composite.is_segment_free(Vec2::new(6.0, 10.0), Vec2::new(14.0, 10.0), 0.5));
        assert!(composite.is_segment_free(Vec2::new(6.0, 1.0), Vec2::new(6.0, 14.0), 0.5));
    }
}
