//! Multi-floor plans: legs on each floor's walkable surface, joined at the
//! stairs.

use std::sync::Arc;

use glam::{DVec2, DVec3};
use robot_foresight::ForecastSet;
use robot_navigation::{
    HeightField, Splat, TerrainAstar, TerrainObjective, TerrainProblem, TerrainSpaceTimeAstar,
    TerrainVehicle, TimedTerrainPath, TimedTerrainProblem,
};
use serde::{Deserialize, Serialize};

use crate::surface::OFF_SURFACE_M;
use crate::{
    floor_name, parse_command, Building, Command, MissionError, Seed, SurfaceGrid, SurfaceParams,
    Target,
};

/// One floor's walkable surface, with the stairs that go up from it.
#[derive(Clone, Debug)]
pub struct Level {
    /// The floor.
    pub floor: usize,
    /// Its surface; off-surface cells are raised by 20 m.
    pub field: HeightField,
    /// A point on the floor the surface was grown from (m).
    pub seed: DVec2,
}

/// One leg of a mission, on one level.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Leg {
    /// "to the stairs and up to the first floor".
    pub description: String,
    /// The level it is planned on.
    pub floor: usize,
    /// Timed path, continuing the previous leg's clock.
    pub path: TimedTerrainPath,
}

/// A planned mission.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MissionPlan {
    /// What was asked.
    pub command: Command,
    /// What it resolved to.
    pub target: Target,
    /// The legs, in order.
    pub legs: Vec<Leg>,
}

impl MissionPlan {
    /// When the last leg ends (s).
    #[must_use]
    pub fn end_s(&self) -> f64 {
        self.legs
            .last()
            .and_then(|l| l.path.times_s.last().copied())
            .unwrap_or(0.0)
    }

    /// Position at time `t_s`, and the leg it is on.
    #[must_use]
    pub fn position_at(&self, t_s: f64) -> Option<(DVec3, usize)> {
        for (i, leg) in self.legs.iter().enumerate() {
            let (times, points) = (&leg.path.times_s, &leg.path.points);
            let last = *times.last()?;
            if t_s <= last || i + 1 == self.legs.len() {
                if t_s <= times[0] {
                    return Some((points[0], i));
                }
                if t_s >= last {
                    return Some((*points.last()?, i));
                }
                let k = times.windows(2).position(|w| t_s <= w[1])?;
                let u = (t_s - times[k]) / (times[k + 1] - times[k]).max(1e-9);
                return Some((points[k].lerp(points[k + 1], u), i));
            }
        }
        None
    }
}

/// A building, its levels, and a planner to move between them.
#[derive(Debug)]
pub struct Mission {
    /// Floors, rooms and stairs.
    pub building: Building,
    /// One walkable surface per floor, stairs going up included.
    pub levels: Vec<Level>,
    /// The robot, as a ground vehicle.
    pub vehicle: TerrainVehicle,
    /// The planner for each leg.
    pub planner: TerrainSpaceTimeAstar,
}

fn walkable(field: &HeightField, ix: usize, iy: usize, floor_z: f64) -> bool {
    field.node_height(ix, iy) < floor_z + 0.5 * OFF_SURFACE_M
}

impl Mission {
    /// Grows one walkable surface per floor over `splats`, on a grid of
    /// `nx` x `ny` cells from `origin`: seeded on the floor's largest
    /// patch, kept within 0.4 m of the floor except on stairs going up
    /// from it.
    ///
    /// # Errors
    ///
    /// [`MissionError::Invalid`] if a floor has no walkable surface.
    pub fn new(
        building: Building,
        splats: &[Splat],
        origin: DVec2,
        nx: usize,
        ny: usize,
        params: &SurfaceParams,
        vehicle: TerrainVehicle,
    ) -> Result<Self, MissionError> {
        let grid = SurfaceGrid::new(splats, origin, nx, ny, params);
        let mut levels = Vec::new();
        for floor in &building.floors {
            let on_floor = |_: DVec2, z: f64| (z - floor.z_m).abs() < 0.4;
            // Stairs going up: grown first, from the first tread, kept off
            // the floor beneath them.
            let up: Vec<_> = building
                .stairs
                .iter()
                .filter(|s| s.lower == floor.index)
                .collect();
            let stair_allow: Vec<Box<dyn Fn(DVec2, f64) -> bool>> = up
                .iter()
                .map(|s| {
                    let (min, max, z0, top) = (s.min, s.max, floor.z_m, s.max.z);
                    Box::new(move |p: DVec2, z: f64| {
                        p.x > min.x - 0.1
                            && p.x < max.x + 0.1
                            && p.y > min.y - 0.1
                            && p.y < max.y + 0.1
                            && z > z0 + 0.1
                            && z < top + 0.3
                    }) as Box<dyn Fn(DVec2, f64) -> bool>
                })
                .collect();
            let mut patches: Vec<_> = building
                .objects
                .iter()
                .filter(|o| {
                    o.category.eq_ignore_ascii_case("floor") && (o.max.z - floor.z_m).abs() < 0.3
                })
                .collect();
            patches.sort_by(|a, b| {
                let area = |o: &&crate::CatalogObject| (o.max.x - o.min.x) * (o.max.y - o.min.y);
                area(b).total_cmp(&area(a))
            });
            let best = patches
                .iter()
                .take(6)
                .map(|o| {
                    let mut seeds: Vec<Seed<'_>> = up
                        .iter()
                        .zip(&stair_allow)
                        .filter_map(|(s, allow)| {
                            let (p, z) =
                                grid.stairs_seed(s.min.truncate(), s.max.truncate(), floor.z_m)?;
                            Some(Seed {
                                min: p - DVec2::splat(0.01),
                                max: p + DVec2::splat(0.01),
                                z,
                                allow: allow.as_ref(),
                            })
                        })
                        .collect();
                    let c = o.centre().truncate();
                    seeds.push(Seed {
                        min: c - DVec2::splat(0.5),
                        max: c + DVec2::splat(0.5),
                        z: floor.z_m,
                        allow: &on_floor,
                    });
                    (grid.grow(&seeds), c)
                })
                .max_by_key(|(f, _)| {
                    let (fx, fy) = f.dims();
                    (0..fy)
                        .flat_map(|y| (0..fx).map(move |x| (x, y)))
                        .filter(|(x, y)| walkable(f, *x, *y, floor.z_m))
                        .count()
                })
                .ok_or_else(|| {
                    MissionError::Invalid(format!(
                        "no walkable surface on {}",
                        floor_name(floor.index)
                    ))
                })?;
            levels.push(Level {
                floor: floor.index,
                field: best.0,
                seed: best.1,
            });
        }
        Ok(Self {
            building,
            levels,
            vehicle,
            planner: TerrainSpaceTimeAstar {
                wait_s: 0.5,
                time_bucket_s: 0.5,
                heuristic_weight: 1.5,
                max_expansions: 4_000_000,
            },
        })
    }

    /// The walkable point of `floor` nearest `p`: on the floor itself, not
    /// on its stairs, and reachable from the floor's seed.
    #[must_use]
    pub fn nearest_walkable(&self, floor: usize, p: DVec2) -> Option<DVec2> {
        let reach = self.reachable(floor);
        self.nearest_on_floor(floor, p, |i| reach[i])
    }

    fn nearest_on_floor(
        &self,
        floor: usize,
        p: DVec2,
        ok: impl Fn(usize) -> bool,
    ) -> Option<DVec2> {
        let level = &self.levels[floor];
        let z = self.building.floors[floor].z_m;
        let (nx, ny) = level.field.dims();
        (0..ny)
            .flat_map(|y| (0..nx).map(move |x| (x, y)))
            .filter(|(x, y)| (level.field.node_height(*x, *y) - z).abs() < 0.15 && ok(y * nx + x))
            .map(|(x, y)| level.field.node_position(x, y))
            .min_by(|a, b| a.distance(p).total_cmp(&b.distance(p)))
    }

    /// Cells of `floor`'s level a robot can reach from its seed without
    /// steeper slopes than the vehicle takes.
    #[must_use]
    pub fn reachable(&self, floor: usize) -> Vec<bool> {
        let level = &self.levels[floor];
        let f = &level.field;
        let (nx, ny) = f.dims();
        let z0 = self.building.floors[floor].z_m;
        let res = f.resolution_m();
        let slope = self
            .vehicle
            .max_climb_rad
            .max(self.vehicle.max_descent_rad)
            .tan();
        let mut seen = vec![false; nx * ny];
        let Some(start) = self
            .nearest_on_floor(floor, level.seed, |_| true)
            .and_then(|p| f.nearest_node(p))
        else {
            return seen;
        };
        seen[start.1 * nx + start.0] = true;
        let mut queue = std::collections::VecDeque::from([start]);
        while let Some((x, y)) = queue.pop_front() {
            let h = f.node_height(x, y);
            for (dx, dy) in [
                (1i64, 0i64),
                (-1, 0),
                (0, 1),
                (0, -1),
                (1, 1),
                (1, -1),
                (-1, 1),
                (-1, -1),
            ] {
                let (u, v) = (x as i64 + dx, y as i64 + dy);
                if u < 0 || v < 0 || u >= nx as i64 || v >= ny as i64 {
                    continue;
                }
                let (u, v) = (u as usize, v as usize);
                let d = res * ((dx * dx + dy * dy) as f64).sqrt();
                if seen[v * nx + u]
                    || !walkable(f, u, v, z0)
                    || (f.node_height(u, v) - h).abs() > slope * d
                {
                    continue;
                }
                seen[v * nx + u] = true;
                queue.push_back((u, v));
            }
        }
        seen
    }

    /// Where the stairs from `lower` reach `lower + 1`: a point at the upper
    /// floor's height on both levels, reachable on both, nearest the
    /// stairs.
    #[must_use]
    pub fn landing(&self, lower: usize) -> Option<DVec2> {
        let stairs = self.building.stairs.iter().find(|s| s.lower == lower)?;
        let (a, b) = (
            &self.levels[lower].field,
            &self.levels.get(lower + 1)?.field,
        );
        let (ra, rb) = (self.reachable(lower), self.reachable(lower + 1));
        let z = self.building.floors[lower + 1].z_m;
        let centre = (0.5 * (stairs.min + stairs.max)).truncate();
        let (nx, ny) = a.dims();
        (0..ny)
            .flat_map(|y| (0..nx).map(move |x| (x, y)))
            .filter(|(x, y)| {
                let (ha, hb) = (a.node_height(*x, *y), b.node_height(*x, *y));
                ra[y * nx + x]
                    && rb[y * nx + x]
                    && (ha - z).abs() < 0.15
                    && (hb - z).abs() < 0.15
                    && (ha - hb).abs() < 0.08
            })
            .map(|(x, y)| a.node_position(x, y))
            .min_by(|p, q| p.distance(centre).total_cmp(&q.distance(centre)))
    }

    fn leg(
        &self,
        floor: usize,
        from: DVec2,
        to: DVec2,
        t: f64,
        forecast: &ForecastSet,
    ) -> Result<TimedTerrainPath, MissionError> {
        let field = Arc::new(self.levels[floor].field.clone());
        let fail = |e: robot_foresight::ForesightError| {
            MissionError::NoPlan(format!("on the {}: {e}", floor_name(floor)))
        };
        if forecast.agents.is_empty() {
            // Nobody to wait for: plan in space, then walk it at the
            // vehicle's speed for each slope.
            let path = TerrainAstar {
                max_expansions: 2_000_000,
            }
            .plan(&TerrainProblem {
                field,
                start_m: from,
                goal_m: to,
                vehicle: self.vehicle,
                objective: TerrainObjective::WalkingTime,
                enforce_limits: true,
            })
            .map_err(fail)?;
            let mut times = vec![t];
            for w in path.points.windows(2) {
                let h = w[0].truncate().distance(w[1].truncate()).max(1e-9);
                let dt = h / self.vehicle.walking_speed_mps((w[1].z - w[0].z) / h);
                times.push(times[times.len() - 1] + dt);
            }
            return Ok(TimedTerrainPath {
                points: path.points,
                times_s: times,
            });
        }
        self.planner
            .plan(&TimedTerrainProblem {
                field,
                forecast: Arc::new(forecast.clone()),
                start_m: from,
                start_t_s: t,
                goal_m: to,
                vehicle: self.vehicle,
                robot_radius_m: 0.35,
                risk_threshold: 0.05,
                max_duration_s: 300.0,
            })
            .map_err(fail)
    }

    /// Parses `text`, resolves it from `start` and plans the legs, floor by
    /// floor, starting at `start_t_s`, around the people in `forecast`.
    ///
    /// # Errors
    ///
    /// Parse, match or planning errors.
    pub fn plan(
        &self,
        text: &str,
        start: DVec3,
        start_t_s: f64,
        forecast: &ForecastSet,
    ) -> Result<MissionPlan, MissionError> {
        let command = parse_command(text)?;
        let target = self.building.resolve(&command, start)?;
        let goal = self
            .nearest_walkable(target.floor, target.point)
            .ok_or_else(|| MissionError::NoMatch("no walkable point near the target".into()))?;
        let mut floor = self.building.floor_of(start.z);
        let mut at = start.truncate();
        let mut t = start_t_s;
        let mut legs = Vec::new();
        while floor != target.floor {
            let (next, lower) = if target.floor > floor {
                (floor + 1, floor)
            } else {
                (floor - 1, floor - 1)
            };
            let landing = self.landing(lower).ok_or_else(|| {
                MissionError::NoPlan(format!("no stairs from the {}", floor_name(lower)))
            })?;
            let path = self.leg(floor, at, landing, t, forecast)?;
            t = *path.times_s.last().unwrap_or(&t);
            legs.push(Leg {
                description: if next > floor {
                    format!("to the stairs and up to the {}", floor_name(next))
                } else {
                    format!("to the stairs on the {}", floor_name(floor))
                },
                floor,
                path,
            });
            // The landing is on both levels: the next leg starts there.
            at = landing;
            floor = next;
        }
        let path = self.leg(floor, at, goal, t, forecast)?;
        legs.push(Leg {
            description: format!("to {}", target.description),
            floor,
            path,
        });
        Ok(MissionPlan {
            command,
            target,
            legs,
        })
    }
}
