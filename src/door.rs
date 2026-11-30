//! Doors: quasi-static obstacles a robot can open.

use glam::{DQuat, DVec2, DVec3};
use robot_navigation::Splat;
use serde::{Deserialize, Serialize};

use crate::{CatalogObject, Level, Mission, MissionError};

/// A hinged door: where it hinges, how it lies closed, and how it lay in
/// the scan.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Door {
    /// The scan's object id.
    pub id: u64,
    /// The floor it is on.
    pub floor: usize,
    /// The hinge (m).
    pub hinge: DVec2,
    /// From the hinge along the closed door: across the doorway (unit).
    pub closed_dir: DVec2,
    /// From the hinge along the door as scanned (unit).
    pub scanned_dir: DVec2,
    /// Width of the leaf (m).
    pub width_m: f64,
}

impl Door {
    /// Signed angle from closed to as scanned (rad).
    #[must_use]
    pub fn swing_rad(&self) -> f64 {
        self.closed_dir
            .perp_dot(self.scanned_dir)
            .atan2(self.closed_dir.dot(self.scanned_dir))
    }

    /// Direction of the leaf, `open` from 0 (closed) to 1 (as scanned).
    #[must_use]
    pub fn leaf_dir(&self, open: f64) -> DVec2 {
        DVec2::from_angle(self.swing_rad() * open).rotate(self.closed_dir)
    }

    /// The doorway: hinge to the far jamb (m).
    #[must_use]
    pub fn doorway(&self) -> (DVec2, DVec2) {
        (self.hinge, self.hinge + self.closed_dir * self.width_m)
    }

    /// Where the handle is with the door `open` (0 closed, 1 as scanned),
    /// `height_m` above the floor at `floor_z` (m).
    #[must_use]
    pub fn handle(&self, open: f64, floor_z: f64, height_m: f64) -> DVec3 {
        (self.hinge + self.leaf_dir(open) * (self.width_m - 0.08)).extend(floor_z + height_m)
    }

    /// Moves a splat of the scanned leaf to the leaf `open` (0 closed, 1 as
    /// scanned): a turn about the hinge.
    #[must_use]
    pub fn move_splat(&self, s: &Splat, open: f64) -> Splat {
        let q = DQuat::from_rotation_z(-self.swing_rad() * (1.0 - open));
        let h = self.hinge.extend(0.0);
        Splat {
            mean: h + q * (s.mean - h),
            rotation: (q * s.rotation).normalize(),
            ..*s
        }
    }

    /// The four ways a leaf scanned as `object` can close: hinged at
    /// either end, swung a quarter turn either way. Each is a door whose
    /// closed leaf crosses a different line.
    #[must_use]
    pub fn candidates(object: &CatalogObject, floor: usize) -> Vec<Self> {
        let (mn, mx) = (object.min, object.max);
        let along_x = mx.x - mn.x > mx.y - mn.y;
        let ends = if along_x {
            let y = 0.5 * (mn.y + mx.y);
            [DVec2::new(mn.x, y), DVec2::new(mx.x, y)]
        } else {
            let x = 0.5 * (mn.x + mx.x);
            [DVec2::new(x, mn.y), DVec2::new(x, mx.y)]
        };
        let width_m = ends[0].distance(ends[1]);
        let mut out = Vec::new();
        for hinge in 0..2 {
            let scanned_dir = (ends[1 - hinge] - ends[hinge]) / width_m;
            for turn in [1.0, -1.0] {
                out.push(Self {
                    id: object.id,
                    floor,
                    hinge: ends[hinge],
                    closed_dir: DVec2::from_angle(turn * std::f64::consts::FRAC_PI_2)
                        .rotate(scanned_dir),
                    scanned_dir,
                    width_m,
                });
            }
        }
        out
    }
}

/// Where a path first crosses a segment: the index of the path segment and
/// the crossing point.
#[must_use]
pub fn first_crossing(path: &[DVec3], a: DVec2, b: DVec2) -> Option<(usize, DVec2)> {
    path.windows(2).enumerate().find_map(|(i, w)| {
        let (p, r) = (w[0].truncate(), w[1].truncate() - w[0].truncate());
        let s = b - a;
        let den = r.perp_dot(s);
        if den.abs() < 1e-12 {
            return None;
        }
        let t = (a - p).perp_dot(s) / den;
        let u = (a - p).perp_dot(r) / den;
        ((0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u)).then(|| (i, p + r * t))
    })
}

impl Mission {
    /// How the door scanned as `object` closes: of the four candidate
    /// leaves ([`Door::candidates`]), the one that cuts off the most of its
    /// floor when closed, if it cuts off at least `min_cells` cells (a leaf
    /// swung into a wall or into a room cuts off nothing). `rest` is every
    /// splat but the leaf's, `leaf` the leaf's as scanned.
    ///
    /// # Errors
    ///
    /// [`MissionError::Invalid`] if a floor has no walkable surface.
    pub fn door_closing(
        &self,
        object: &CatalogObject,
        rest: &[Splat],
        leaf: &[Splat],
        min_cells: usize,
    ) -> Result<Option<Door>, MissionError> {
        let floor = self.building.floor_of(object.min.z);
        let open = self.reachable(floor).iter().filter(|r| **r).count();
        let mut best: Option<(usize, Door)> = None;
        for door in Door::candidates(object, floor) {
            let mut splats = rest.to_vec();
            splats.extend(leaf.iter().map(|s| door.move_splat(s, 0.0)));
            let level: Level = self.regrow(floor, &splats)?;
            let reach = self.reachable_on(&level).iter().filter(|r| **r).count();
            let lost = open.saturating_sub(reach);
            if lost >= min_cells && best.as_ref().is_none_or(|b| lost > b.0) {
                best = Some((lost, door));
            }
        }
        Ok(best.map(|b| b.1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn door() -> Door {
        Door {
            id: 1,
            floor: 0,
            hinge: DVec2::ZERO,
            closed_dir: DVec2::X,
            scanned_dir: DVec2::Y,
            width_m: 0.9,
        }
    }

    #[test]
    fn a_quarter_turn_from_closed_to_scanned() {
        let d = door();
        assert!((d.swing_rad() - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
        assert!(d.leaf_dir(0.0).distance(DVec2::X) < 1e-12);
        assert!(d.leaf_dir(1.0).distance(DVec2::Y) < 1e-12);
        // A splat on the scanned leaf goes across the doorway when closed.
        let s = Splat {
            mean: DVec3::new(0.0, 0.5, 1.0),
            scale: DVec3::splat(0.01),
            rotation: DQuat::IDENTITY,
            opacity: 1.0,
            colour: [0.5; 3],
        };
        let c = d.move_splat(&s, 0.0);
        assert!(c.mean.distance(DVec3::new(0.5, 0.0, 1.0)) < 1e-9);
        assert!(d.move_splat(&s, 1.0).mean.distance(s.mean) < 1e-9);
    }

    #[test]
    fn crossings() {
        let path = [DVec3::new(0.45, -1.0, 0.0), DVec3::new(0.45, 1.0, 0.0)];
        let (a, b) = door().doorway();
        let (i, p) = first_crossing(&path, a, b).unwrap();
        assert_eq!(i, 0);
        assert!(p.distance(DVec2::new(0.45, 0.0)) < 1e-9);
        assert!(first_crossing(&path, DVec2::new(1.0, 0.0), DVec2::new(2.0, 0.0)).is_none());
    }
}
