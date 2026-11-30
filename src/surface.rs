//! The surface a legged robot can walk on, grown over a scan's splats.

use std::collections::VecDeque;

use glam::{DVec2, DVec3};
use robot_navigation::{HeightField, Splat};

/// How [`walkable_surface`] reads the splats and grows the surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceParams {
    /// Cell size (m).
    pub resolution_m: f64,
    /// Largest rise between neighbouring cells: a stair riser, not a wall
    /// or a table (m).
    pub max_step_m: f64,
    /// Things up to this high above the surface are stepped over (m).
    pub step_over_m: f64,
    /// Head room the robot needs above the surface (m).
    pub clearance_m: f64,
    /// Half the robot's width: cells this close to the edge of the walkable
    /// surface are left out (m).
    pub half_width_m: f64,
    /// Half-size of the mean filter that turns steps into a ramp (cells).
    pub smooth_cells: usize,
    /// A splat is a floor or a tread when its thin axis is this close to
    /// vertical (cosine).
    pub up_cos: f64,
}

impl SurfaceParams {
    /// For a quadruped about 0.45 m tall that steps 0.22 m (a Unitree Go2),
    /// on a 5 cm grid.
    #[must_use]
    pub fn quadruped() -> Self {
        Self {
            resolution_m: 0.05,
            max_step_m: 0.25,
            step_over_m: 0.22,
            clearance_m: 0.48,
            half_width_m: 0.18,
            smooth_cells: 4,
            up_cos: 0.8,
        }
    }
}

/// Where [`walkable_surface`] starts growing, and where it may go.
pub struct Seed<'a> {
    /// The seed cell is searched for in this box (xy, m).
    pub min: DVec2,
    /// Box corner, maximum (m).
    pub max: DVec2,
    /// Height of the level to start on (m).
    pub z: f64,
    /// Whether the surface grown from this seed may include height `z` at
    /// `xy`.
    pub allow: &'a dyn Fn(DVec2, f64) -> bool,
}

impl std::fmt::Debug for Seed<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Seed")
            .field("min", &self.min)
            .field("max", &self.max)
            .field("z", &self.z)
            .finish_non_exhaustive()
    }
}

/// Height added to cells off the walkable surface: far too steep to enter.
pub(crate) const OFF_SURFACE_M: f64 = 20.0;

/// Grows the walkable surface from `seeds`, in order, over the up-facing
/// splats of a scan (floors, treads), as a robot would walk it.
///
/// Each column of the grid gets the heights of its up-facing splats (the
/// thin axis of a flat Gaussian is its surface normal), clustered into
/// levels; a level is walkable when nothing lies between `step_over_m`
/// and `clearance_m` above it. From each seed a breadth-first search steps
/// to the walkable level of each unclaimed neighbour within `max_step_m`
/// of the current height that the seed's `allow` accepts. Cells keep the
/// level that reached them first, so floors stacked above one another are
/// told apart by the path that reaches them; seed a flight of stairs at
/// its first tread before the floor it starts from, or the floor beneath
/// the stairs claims their columns. Columns the sampling missed are
/// filled from their neighbours when nothing stands in them.
///
/// The surface is then smoothed (steps become a ramp) and every cell not
/// reached, or within `half_width_m` of one, is raised by 20 m.
#[must_use]
pub fn walkable_surface(
    splats: &[Splat],
    origin: DVec2,
    nx: usize,
    ny: usize,
    params: &SurfaceParams,
    seeds: &[Seed<'_>],
) -> HeightField {
    SurfaceGrid::new(splats, origin, nx, ny, params).grow(seeds)
}

/// A scan read into columns once: each column's walkable levels and the
/// heights of all its splats. [`SurfaceGrid::grow`] is
/// [`walkable_surface`] without reading the splats again.
pub struct SurfaceGrid {
    origin: DVec2,
    nx: usize,
    ny: usize,
    params: SurfaceParams,
    levels: Vec<Vec<f64>>,
    all: Vec<Vec<f64>>,
}

impl std::fmt::Debug for SurfaceGrid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SurfaceGrid")
            .field("origin", &self.origin)
            .field("nx", &self.nx)
            .field("ny", &self.ny)
            .finish_non_exhaustive()
    }
}

impl SurfaceGrid {
    /// Reads `splats` into an `nx` x `ny` grid of columns from `origin`.
    #[must_use]
    pub fn new(
        splats: &[Splat],
        origin: DVec2,
        nx: usize,
        ny: usize,
        params: &SurfaceParams,
    ) -> Self {
        let res = params.resolution_m;
        let cell = |p: DVec3| -> Option<usize> {
            let (fx, fy) = ((p.x - origin.x) / res, (p.y - origin.y) / res);
            (fx >= 0.0 && fy >= 0.0 && (fx as usize) < nx && (fy as usize) < ny)
                .then(|| fy as usize * nx + fx as usize)
        };
        let mut all: Vec<Vec<f64>> = vec![Vec::new(); nx * ny];
        let mut up: Vec<Vec<f64>> = vec![Vec::new(); nx * ny];
        for s in splats.iter().filter(|s| s.opacity > 0.3) {
            let Some(c) = cell(s.mean) else { continue };
            all[c].push(s.mean.z);
            let thin = if s.scale.x <= s.scale.y && s.scale.x <= s.scale.z {
                DVec3::X
            } else if s.scale.y <= s.scale.z {
                DVec3::Y
            } else {
                DVec3::Z
            };
            if (s.rotation * thin).z > params.up_cos {
                up[c].push(s.mean.z);
            }
        }
        for v in all.iter_mut().chain(up.iter_mut()) {
            v.sort_by(f64::total_cmp);
        }
        // Walkable levels per column.
        let levels: Vec<Vec<f64>> = up
            .iter()
            .zip(&all)
            .map(|(ups, alls)| {
                let mut out = Vec::new();
                let mut i = 0;
                while i < ups.len() {
                    let mut j = i + 1;
                    while j < ups.len() && ups[j] - ups[j - 1] < 0.06 {
                        j += 1;
                    }
                    if j > i {
                        let z = ups[i..j].iter().sum::<f64>() / (j - i) as f64;
                        let lo = alls.partition_point(|v| *v <= z + params.step_over_m);
                        let hi = alls.partition_point(|v| *v < z + params.clearance_m);
                        if lo >= hi {
                            out.push(z);
                        }
                    }
                    i = j;
                }
                out
            })
            .collect();
        Self {
            origin,
            nx,
            ny,
            params: *params,
            levels,
            all,
        }
    }

    fn pos(&self, i: usize) -> DVec2 {
        self.origin
            + DVec2::new((i % self.nx) as f64 + 0.5, (i / self.nx) as f64 + 0.5)
                * self.params.resolution_m
    }

    /// Breadth-first growth from each seed in turn into the unclaimed
    /// cells of `z` (NaN where unclaimed).
    fn reach(&self, seeds: &[Seed<'_>], z: &mut [f64]) {
        let (nx, ny, params, levels) = (self.nx, self.ny, &self.params, &self.levels);
        let pos = |i: usize| self.pos(i);
        for seed in seeds {
            // The seed cell: in the seed's box, a free walkable level nearest
            // its height, within 0.1 m.
            let first = (0..nx * ny)
                .filter(|i| z[*i].is_nan())
                .filter(|i| {
                    let p = pos(*i);
                    p.cmpge(seed.min).all() && p.cmple(seed.max).all()
                })
                .flat_map(|i| levels[i].iter().map(move |l| (i, *l)))
                .filter(|(i, l)| (l - seed.z).abs() < 0.1 && (seed.allow)(pos(*i), *l))
                .min_by(|a, b| (a.1 - seed.z).abs().total_cmp(&(b.1 - seed.z).abs()));
            let Some((c0, l0)) = first else { continue };
            z[c0] = l0;
            let mut queue = VecDeque::from([c0]);
            while let Some(c) = queue.pop_front() {
                let (cx, cy) = ((c % nx) as i64, (c / nx) as i64);
                for (dx, dy) in [
                    (1, 0),
                    (-1, 0),
                    (0, 1),
                    (0, -1),
                    (1, 1),
                    (1, -1),
                    (-1, 1),
                    (-1, -1),
                ] {
                    let (x, y) = (cx + dx, cy + dy);
                    if x < 0 || y < 0 || x >= nx as i64 || y >= ny as i64 {
                        continue;
                    }
                    let n = y as usize * nx + x as usize;
                    if !z[n].is_nan() {
                        continue;
                    }
                    let here = z[c];
                    if let Some(l) = levels[n]
                        .iter()
                        .filter(|l| {
                            (**l - here).abs() <= params.max_step_m && (seed.allow)(pos(n), **l)
                        })
                        .min_by(|a, b| (*a - here).abs().total_cmp(&(*b - here).abs()))
                    {
                        z[n] = *l;
                        queue.push_back(n);
                    }
                }
            }
        }
    }

    /// Grows the surface from `seeds`; see [`walkable_surface`].
    #[must_use]
    pub fn grow(&self, seeds: &[Seed<'_>]) -> HeightField {
        let (nx, ny, params, origin) = (self.nx, self.ny, &self.params, self.origin);
        let (res, all) = (params.resolution_m, &self.all);
        let mut z = vec![f64::NAN; nx * ny];
        self.reach(seeds, &mut z);
        // Fill holes left by sparse sampling: an empty cell (nothing in its
        // column between step and head height) with at least five reached
        // neighbours takes their mean height.
        for _ in 0..3 {
            let mut fill = Vec::new();
            for i in 0..nx * ny {
                if !z[i].is_nan() {
                    continue;
                }
                let (cx, cy) = ((i % nx) as i64, (i / nx) as i64);
                let near: Vec<f64> = (-1..=1)
                    .flat_map(|dy| (-1..=1).map(move |dx| (dx, dy)))
                    .filter(|d| *d != (0, 0))
                    .filter_map(|(dx, dy)| {
                        let (x, y) = (cx + dx, cy + dy);
                        (x >= 0 && y >= 0 && x < nx as i64 && y < ny as i64)
                            .then(|| z[y as usize * nx + x as usize])
                            .filter(|v| !v.is_nan())
                    })
                    .collect();
                if near.len() < 5 {
                    continue;
                }
                let h = near.iter().sum::<f64>() / near.len() as f64;
                let col = &all[i];
                let lo = col.partition_point(|v| *v <= h + params.step_over_m);
                let hi = col.partition_point(|v| *v < h + params.clearance_m);
                if lo >= hi {
                    fill.push((i, h));
                }
            }
            if fill.is_empty() {
                break;
            }
            for (i, h) in fill {
                z[i] = h;
            }
        }
        // Steps to a ramp: mean over the reached cells of a window that are
        // within 0.6 m of the cell's height.
        let k = params.smooth_cells as i64;
        let smooth: Vec<f64> = (0..nx * ny)
            .map(|i| {
                if z[i].is_nan() {
                    return f64::NAN;
                }
                let (cx, cy) = ((i % nx) as i64, (i / nx) as i64);
                let (mut sum, mut n) = (0.0, 0.0);
                for y in (cy - k).max(0)..=(cy + k).min(ny as i64 - 1) {
                    for x in (cx - k).max(0)..=(cx + k).min(nx as i64 - 1) {
                        let v = z[y as usize * nx + x as usize];
                        // Only the same surface: not the floor below a
                        // stair's top tread.
                        if !v.is_nan() && (v - z[i]).abs() < 0.6 {
                            sum += v;
                            n += 1.0;
                        }
                    }
                }
                sum / n
            })
            .collect();
        // Off the surface, or too close to its edge for the robot's body.
        let top = seeds.iter().map(|s| s.z).fold(f64::NEG_INFINITY, f64::max);
        let r = (params.half_width_m / res).ceil() as i64;
        let heights: Vec<f64> = (0..nx * ny)
            .map(|i| {
                let (cx, cy) = ((i % nx) as i64, (i / nx) as i64);
                let near_edge = (-r..=r).any(|dy| {
                    (-r..=r).any(|dx| {
                        let (x, y) = (cx + dx, cy + dy);
                        (dx * dx + dy * dy) as f64 * res * res <= params.half_width_m.powi(2)
                            && (x < 0
                                || y < 0
                                || x >= nx as i64
                                || y >= ny as i64
                                || smooth[y as usize * nx + x as usize].is_nan())
                    })
                });
                if near_edge {
                    top + OFF_SURFACE_M
                } else {
                    smooth[i]
                }
            })
            .collect();
        HeightField::new(origin, res, nx, ny, heights).expect("grid dimensions are valid")
    }

    /// The first tread of the flight of stairs in the box `min`..`max`
    /// rising from a floor at `floor_z`: of the cells one step above the
    /// floor, the one from which the surface, kept in the box and off the
    /// floor, climbs highest. A pile of boxes beside the stairs is a step
    /// up too, but leads nowhere. Returns the cell and its height.
    #[must_use]
    pub fn stairs_seed(&self, min: DVec2, max: DVec2, floor_z: f64) -> Option<(DVec2, f64)> {
        let inside = |p: DVec2| {
            p.x > min.x - 0.1 && p.x < max.x + 0.1 && p.y > min.y - 0.1 && p.y < max.y + 0.1
        };
        let allow = move |p: DVec2, z: f64| inside(p) && z > floor_z + 0.1;
        let mut best: Option<(f64, DVec2, f64)> = None;
        for i in (0..self.nx * self.ny)
            .filter(|i| (i % self.nx).is_multiple_of(2) && (i / self.nx).is_multiple_of(2))
        {
            let p = self.pos(i);
            if !inside(p) {
                continue;
            }
            for l in self.levels[i]
                .iter()
                .filter(|l| **l > floor_z + 0.1 && **l < floor_z + 0.3)
            {
                let mut z = vec![f64::NAN; self.nx * self.ny];
                let half = DVec2::splat(0.01);
                self.reach(
                    &[Seed {
                        min: p - half,
                        max: p + half,
                        z: *l,
                        allow: &allow,
                    }],
                    &mut z,
                );
                let top = z
                    .iter()
                    .filter(|v| !v.is_nan())
                    .fold(f64::NEG_INFINITY, |a, b| a.max(*b));
                if best.is_none_or(|b| top > b.0 + 0.05) {
                    best = Some((top, p, *l));
                }
            }
        }
        best.map(|(_, p, l)| (p, l))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DQuat;

    fn disc(x: f64, y: f64, z: f64, up: bool) -> Splat {
        Splat {
            mean: DVec3::new(x, y, z),
            scale: DVec3::new(0.015, 0.015, 0.002),
            rotation: if up {
                DQuat::IDENTITY
            } else {
                DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2)
            },
            opacity: 0.95,
            colour: [0.5; 3],
        }
    }

    /// A floor at z = 0 for y < 1, a flight of 0.17 m steps up to 1.02 m
    /// for 1 <= y < 2.68, and an upper floor at 1.02 m beyond; a table top
    /// at 0.3 m over part of the floor; a second floor at 2.5 m over the
    /// lower floor.
    fn scene() -> Vec<Splat> {
        let mut s = Vec::new();
        for i in 0..40 {
            for j in 0..80 {
                let (x, y) = (0.02 + 0.025 * f64::from(i), 0.02 + 0.05 * f64::from(j));
                let z = if y < 1.0 {
                    0.0
                } else if y < 2.68 {
                    0.17 * (((y - 1.0) / 0.28).floor() + 1.0)
                } else {
                    1.02
                };
                s.push(disc(x, y, z, true));
                s.push(disc(x, y + 0.025, z, true));
                if y < 1.0 {
                    s.push(disc(x, y, 2.5, true));
                    s.push(disc(x, y + 0.025, 2.5, true));
                }
            }
        }
        for i in 0..8 {
            for j in 0..8 {
                s.push(disc(
                    0.6 + 0.025 * f64::from(i),
                    0.3 + 0.025 * f64::from(j),
                    0.3,
                    true,
                ));
            }
        }
        s
    }

    #[test]
    fn climbs_the_stairs_and_keeps_to_the_lower_floor() {
        let p = SurfaceParams {
            half_width_m: 0.0,
            smooth_cells: 0,
            ..SurfaceParams::quadruped()
        };
        let seed = Seed {
            min: DVec2::new(0.4, 0.4),
            max: DVec2::new(0.6, 0.6),
            z: 0.0,
            allow: &|_, _| true,
        };
        let f = walkable_surface(&scene(), DVec2::ZERO, 20, 80, &p, &[seed]);
        let h = |x: f64, y: f64| f.height_at(DVec2::new(x, y)).unwrap();
        // The lower floor, not the floor above it.
        assert!(h(0.2, 0.5).abs() < 0.05);
        // Up the stairs to the upper floor.
        assert!((h(0.5, 3.5) - 1.02).abs() < 0.05);
        // Under a 0.3 m table there is no head room: off the surface.
        assert!(h(0.68, 0.38) > 10.0);
    }

    #[test]
    fn allow_keeps_the_search_on_one_floor() {
        let p = SurfaceParams {
            half_width_m: 0.0,
            smooth_cells: 0,
            ..SurfaceParams::quadruped()
        };
        let seed = Seed {
            min: DVec2::new(0.4, 0.4),
            max: DVec2::new(0.6, 0.6),
            z: 0.0,
            allow: &|_, z| z < 0.4,
        };
        let f = walkable_surface(&scene(), DVec2::ZERO, 20, 80, &p, &[seed]);
        assert!(f.height_at(DVec2::new(0.5, 3.5)).unwrap() > 10.0);
    }
}
