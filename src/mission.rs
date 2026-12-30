//! Multi-floor plans: legs on each floor's walkable surface, joined at the
//! stairs.

use std::sync::Arc;

use glam::{DVec2, DVec3};
use robot_foresight::{AgentForecast, ForecastSet, TimedState, TrajectoryMode, WorldForecast};
use robot_navigation::{
    HeightField, Splat, TerrainAstar, TerrainObjective, TerrainProblem, TerrainSpaceTimeAstar,
    TerrainVehicle, TimedTerrainPath, TimedTerrainProblem,
};
use serde::{Deserialize, Serialize};

use crate::surface::OFF_SURFACE_M;
use crate::{
    first_crossing, floor_name, parse_command, Building, Command, Deliver, Door, Errand, Floor,
    MissionError, Seed, SurfaceGrid, SurfaceParams, Target, TargetKind,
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

/// How to change floors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Via {
    /// The lift or the stairs, whichever arrives sooner.
    Either,
    /// Only the lift.
    Lift,
    /// Only the stairs.
    Stairs,
}

/// Legs, lift rides, and the way not taken.
type Route = (Vec<Leg>, Vec<Ride>, Option<String>);

/// A lift: how fast its car moves, how long its doors take, and where the
/// car is.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Lift {
    /// Car speed (m/s).
    pub speed_mps: f64,
    /// Doors opening or closing, and getting in or out (s).
    pub doors_s: f64,
    /// The floor the car waits at when called.
    pub car_floor: usize,
}

impl Default for Lift {
    fn default() -> Self {
        Self {
            speed_mps: 1.0,
            doors_s: 4.0,
            car_floor: 0,
        }
    }
}

/// A ride in the lift on the way.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Ride {
    /// From floor.
    pub from: usize,
    /// To floor.
    pub to: usize,
    /// Called at (s).
    pub called_s: f64,
    /// The car's doors open for the robot (s).
    pub board_s: f64,
    /// The robot is out on the other floor (s).
    pub off_s: f64,
}

/// A stop to open a door on the way.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Opening {
    /// The door.
    pub door: u64,
    /// The leg it is on.
    pub leg: usize,
    /// Where the robot stands while it opens the door (m).
    pub at: DVec3,
    /// When it starts (s).
    pub start_s: f64,
    /// When the door is open and the robot walks on (s).
    pub end_s: f64,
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
    /// Doors opened on the way.
    pub openings: Vec<Opening>,
    /// Lift rides on the way.
    pub rides: Vec<Ride>,
    /// The way not taken, e.g. "by stairs: 52.3 s" or "by lift: no path".
    pub alternative: Option<String>,
    /// Where the command was first given from: floor words ("upstairs")
    /// are relative to it, also when the plan is redone on the way.
    pub asked_from: DVec3,
    /// Closer matches the robot cannot reach, and why: e.g. "the bedroom on
    /// the first floor (shut in)".
    pub skipped: Vec<String>,
}

impl MissionPlan {
    /// The plan as another robot's forecast: one certain mode along it,
    /// every 0.2 s from `from_s` until it ends (and 5 s standing at the
    /// goal), as an upright capsule of `radius_m` and `half_height_m`
    /// centred `half_height_m` above the ground. Planning a second robot
    /// against it reserves this robot's space-time.
    #[must_use]
    pub fn as_agent(
        &self,
        id: u64,
        from_s: f64,
        radius_m: f64,
        half_height_m: f64,
    ) -> AgentForecast {
        let end = self.end_s() + 5.0;
        let n = ((end - from_s) / 0.2).ceil().max(1.0) as usize;
        let states = (0..=n)
            .map(|k| from_s + 0.2 * k as f64)
            .filter_map(|t| {
                self.position_at(t).map(|(p, _)| TimedState {
                    t_s: t,
                    position_m: p + DVec3::Z * half_height_m,
                    velocity_mps: DVec3::ZERO,
                })
            })
            .collect();
        AgentForecast {
            agent_id: id,
            radius_m,
            half_height_m,
            sigma0_m: 0.05,
            sigma_growth_mps: 0.0,
            modes: vec![TrajectoryMode {
                probability: 1.0,
                states,
            }],
        }
    }

    /// Where the plan ends (m).
    #[must_use]
    pub fn end_point(&self) -> Option<DVec3> {
        self.legs.last().and_then(|l| l.path.points.last().copied())
    }

    /// Adds a stop before every closed door in `doors` that a leg passes
    /// through: `stand_off_m` before the doorway along the path, for
    /// `open_s`; everything after it happens that much later.
    pub fn open_doors(&mut self, doors: &[Door], stand_off_m: f64, open_s: f64) {
        for i in 0..self.legs.len() {
            let floor = self.legs[i].floor;
            for door in doors.iter().filter(|d| d.floor == floor) {
                let (a, b) = door.doorway();
                let path = &self.legs[i].path;
                let Some((k, x)) = first_crossing(&path.points, a, b) else {
                    continue;
                };
                // Walk back from the crossing by the stand-off.
                let mut left = stand_off_m;
                let (mut j, mut p) = (k, x.extend(path.points[k].z));
                let u;
                loop {
                    let q = path.points[j];
                    let d = p.truncate().distance(q.truncate());
                    if d >= left || j == 0 {
                        let f = if d > 1e-9 { (left / d).min(1.0) } else { 1.0 };
                        p = p.lerp(q, f);
                        // Fraction of segment j..j+1 at p.
                        let seg = path.points[j + 1].truncate() - q.truncate();
                        u = if seg.length() > 1e-9 {
                            (p.truncate() - q.truncate()).length() / seg.length()
                        } else {
                            0.0
                        };
                        break;
                    }
                    left -= d;
                    p = q;
                    j -= 1;
                }
                let t = path.times_s[j] + u * (path.times_s[j + 1] - path.times_s[j]);
                let leg = &mut self.legs[i].path;
                leg.points.insert(j + 1, p);
                leg.times_s.insert(j + 1, t);
                leg.points.insert(j + 2, p);
                leg.times_s.insert(j + 2, t + open_s);
                for tt in leg.times_s.iter_mut().skip(j + 3) {
                    *tt += open_s;
                }
                for later in self.legs.iter_mut().skip(i + 1) {
                    for tt in &mut later.path.times_s {
                        *tt += open_s;
                    }
                }
                for o in &mut self.openings {
                    if o.start_s > t {
                        o.start_s += open_s;
                        o.end_s += open_s;
                    }
                }
                self.openings.push(Opening {
                    door: door.id,
                    leg: i,
                    at: p,
                    start_s: t,
                    end_s: t + open_s,
                });
            }
        }
    }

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

/// The largest item an errand fetches, along its longest side (m).
pub const MAX_ITEM_M: f64 = 1.0;
/// How high above its floor an item may lie to be picked up (m).
pub const REACH_M: f64 = 1.2;

/// A planned errand: to the item, picking it up, carrying it, handing it
/// over.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ErrandPlan {
    /// What was asked.
    pub errand: Errand,
    /// To the item.
    pub fetch: MissionPlan,
    /// With the item, to where it goes.
    pub carry: MissionPlan,
    /// Picking it up: from the end of `fetch` to the start of `carry` (s).
    pub pick_s: (f64, f64),
    /// Handing it over or putting it down, after `carry` (s).
    pub drop_s: (f64, f64),
}

impl ErrandPlan {
    /// When it is done (s).
    #[must_use]
    pub fn end_s(&self) -> f64 {
        self.drop_s.1
    }

    /// The object fetched.
    #[must_use]
    pub fn item(&self) -> Option<u64> {
        match self.fetch.target.kind {
            TargetKind::Object(id) => Some(id),
            _ => None,
        }
    }

    /// Position at `t_s`, and the plan it is on: `fetch` until the item is
    /// picked up, `carry` after.
    #[must_use]
    pub fn position_at(&self, t_s: f64) -> Option<(DVec3, &MissionPlan)> {
        let plan = if t_s < self.pick_s.1 {
            &self.fetch
        } else {
            &self.carry
        };
        plan.position_at(t_s).map(|(p, _)| (p, plan))
    }

    /// Whether the robot has the item at `t_s`.
    #[must_use]
    pub fn carrying(&self, t_s: f64) -> bool {
        t_s >= self.pick_s.1 && t_s < self.drop_s.1
    }
}

/// A building, its levels, and a planner to move between them.
#[derive(Debug)]
pub struct Mission {
    /// Floors, rooms and stairs.
    pub building: Building,
    /// One walkable surface per floor, stairs going up included.
    pub levels: Vec<Level>,
    /// The grid the levels are on: origin, cells in x and y.
    pub grid: (DVec2, usize, usize),
    /// How the surfaces were grown.
    pub params: SurfaceParams,
    /// The robot, as a ground vehicle.
    pub vehicle: TerrainVehicle,
    /// The building's lift, if it has lift stops.
    pub lift: Lift,
    /// Rides other robots have booked: the car is theirs until each ends.
    pub lift_bookings: Vec<Ride>,
    /// The planner for each leg.
    pub planner: TerrainSpaceTimeAstar,
}

/// One floor's walkable surface: the stairs going up from it grown first,
/// then the floor from the largest of its patches that gives the most
/// surface.
fn grow_level(
    building: &Building,
    grid: &SurfaceGrid,
    floor: &Floor,
) -> Result<Level, MissionError> {
    // Stairs going up: grown first, from the first tread, kept off
    // the floor beneath them.
    let mut up: Vec<crate::Stairs> = building
        .stairs
        .iter()
        .filter(|s| s.lower == floor.index)
        .cloned()
        .collect();
    // Stairs that turn at half landings: the flights up to the next floor
    // and the landings between them are one way up, grown from one seed.
    let mut turning = false;
    if let Some(next) = building.floors.get(floor.index + 1) {
        let landings: Vec<&crate::CatalogObject> = building
            .objects
            .iter()
            .filter(|o| {
                o.category.eq_ignore_ascii_case("floor")
                    && o.max.z - o.min.z < 0.3
                    && o.max.z > floor.z_m + 0.5
                    && o.max.z < next.z_m - 0.5
            })
            .collect();
        // Scans label a stairwell's flights loosely (one segment can run
        // over several floors): every flight from this floor counts, cut
        // off at the next floor.
        let flights: Vec<&crate::Stairs> = up.iter().collect();
        if !landings.is_empty() && !flights.is_empty() {
            let (mut min, mut max) = (flights[0].min, flights[0].max);
            for b in flights
                .iter()
                .map(|s| (s.min, s.max))
                .chain(landings.iter().map(|o| (o.min, o.max)))
            {
                min = min.min(b.0);
                max = max.max(b.1);
            }
            turning = true;
            // 0.6 m round them, so the top reaches onto the next floor.
            let pad = DVec2::splat(0.6);
            up = vec![crate::Stairs {
                id: flights[0].id,
                min: (min.truncate() - pad).extend(floor.z_m),
                max: (max.truncate() + pad).extend(next.z_m),
                lower: floor.index,
                upper: next.index,
            }];
        }
    }
    // In a stairwell, not down the flight going below: that belongs to
    // the floor beneath.
    let low = if turning { -0.15 } else { -0.4 };
    let on_floor = |_: DVec2, z: f64| z - floor.z_m > low && z - floor.z_m < 0.4;
    let floor_or_stairs =
        |p: DVec2, z: f64| on_floor(p, z) || stair_allow_any(&up, floor.z_m, p, z);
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
        .filter(|o| o.category.eq_ignore_ascii_case("floor") && (o.max.z - floor.z_m).abs() < 0.3)
        .collect();
    patches.sort_by(|a, b| {
        let area = |o: &&crate::CatalogObject| (o.max.x - o.min.x) * (o.max.y - o.min.y);
        area(b).total_cmp(&area(a))
    });
    let best = patches
        .iter()
        .take(6)
        .map(|o| {
            // A turning stairway is grown from the floor, as one walk up
            // its flights and landings; a straight flight first, from its
            // first tread, so the floor beneath it does not take its place.
            let mut seeds: Vec<Seed<'_>> = up
                .iter()
                .zip(&stair_allow)
                .filter(|_| !turning)
                .filter_map(|(s, allow)| {
                    let (p, z) = grid.stairs_seed(s.min.truncate(), s.max.truncate(), floor.z_m)?;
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
                allow: if turning { &floor_or_stairs } else { &on_floor },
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
    Ok(Level {
        floor: floor.index,
        field: best.0,
        seed: best.1,
    })
}

/// `path` with a pause of `delay_s` at the point `before_m` short of its
/// end (along the path), if the shifted path stays clear of `forecast` for
/// a robot of `radius_m`; the path as is for no delay.
fn hold_before_end(
    path: &TimedTerrainPath,
    delay_s: f64,
    before_m: f64,
    forecast: &ForecastSet,
    radius_m: f64,
) -> Option<TimedTerrainPath> {
    if delay_s <= 0.0 {
        return Some(path.clone());
    }
    let n = path.points.len();
    let mut k = n - 1;
    let mut left = before_m;
    while k > 0 && left > 0.0 {
        left -= path.points[k]
            .truncate()
            .distance(path.points[k - 1].truncate());
        k -= 1;
    }
    let mut out = path.clone();
    out.points.insert(k + 1, path.points[k]);
    out.times_s.insert(k + 1, path.times_s[k] + delay_s);
    for t in out.times_s.iter_mut().skip(k + 2) {
        *t += delay_s;
    }
    let clear = out
        .points
        .windows(2)
        .zip(out.times_s.windows(2))
        .all(|(p, ts)| {
            let steps = ((ts[1] - ts[0]) / 0.25).ceil().max(1.0) as usize;
            (0..=steps).all(|j| {
                let u = j as f64 / steps as f64;
                let q = p[0].lerp(p[1], u) + DVec3::Z * 0.3;
                forecast.collision_probability(q, radius_m, ts[0] + u * (ts[1] - ts[0])) <= 0.05
            })
        });
    clear.then_some(out)
}

/// The part of `field` within `margin_m` of the box around `points`.
fn crop_around(field: &HeightField, points: &[DVec3], margin_m: f64) -> HeightField {
    let (nx, ny) = field.dims();
    let res = field.resolution_m();
    let o = field.origin_m();
    let (mut lo, mut hi) = (DVec2::splat(f64::INFINITY), DVec2::splat(f64::NEG_INFINITY));
    for p in points {
        lo = lo.min(p.truncate());
        hi = hi.max(p.truncate());
    }
    let cell = |v: f64, o: f64, n: usize| (((v - o) / res).floor().max(0.0) as usize).min(n - 1);
    let (x0, y0) = (
        cell(lo.x - margin_m, o.x, nx),
        cell(lo.y - margin_m, o.y, ny),
    );
    let (x1, y1) = (
        cell(hi.x + margin_m, o.x, nx),
        cell(hi.y + margin_m, o.y, ny),
    );
    let (cx, cy) = ((x1 - x0 + 1).max(2), (y1 - y0 + 1).max(2));
    let heights = (0..cy)
        .flat_map(|y| (0..cx).map(move |x| (x, y)))
        .map(|(x, y)| field.node_height((x0 + x).min(nx - 1), (y0 + y).min(ny - 1)))
        .collect();
    HeightField::new(field.node_position(x0, y0), res, cx, cy, heights)
        .expect("a crop of a valid field")
}

/// Whether `(p, z)` is on one of `stairs` (in its box, between the floor
/// and its top).
fn stair_allow_any(stairs: &[crate::Stairs], floor_z: f64, p: DVec2, z: f64) -> bool {
    stairs.iter().any(|s| {
        p.x > s.min.x - 0.1
            && p.x < s.max.x + 0.1
            && p.y > s.min.y - 0.1
            && p.y < s.max.y + 0.1
            && z > floor_z - 0.15
            && z < s.max.z + 0.3
    })
}

/// The node of `level` at the floor's height (not on stairs) nearest `p`
/// for which `ok(node index)` holds.
fn nearest_on(level: &Level, floor_z: f64, p: DVec2, ok: impl Fn(usize) -> bool) -> Option<DVec2> {
    let (nx, ny) = level.field.dims();
    (0..ny)
        .flat_map(|y| (0..nx).map(move |x| (x, y)))
        .filter(|(x, y)| (level.field.node_height(*x, *y) - floor_z).abs() < 0.15 && ok(y * nx + x))
        .map(|(x, y)| level.field.node_position(x, y))
        .min_by(|a, b| a.distance(p).total_cmp(&b.distance(p)))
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
        let levels = building
            .floors
            .iter()
            .map(|f| grow_level(&building, &grid, f))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            building,
            levels,
            grid: (origin, nx, ny),
            params: *params,
            vehicle,
            lift: Lift::default(),
            lift_bookings: Vec::new(),
            planner: TerrainSpaceTimeAstar {
                wait_s: 0.5,
                time_bucket_s: 0.5,
                heuristic_weight: 1.5,
                max_expansions: 4_000_000,
                fallback_risk_weight_s: 0.0,
                true_distance: false,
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
        nearest_on(&self.levels[floor], self.building.floors[floor].z_m, p, ok)
    }

    /// Regrows one floor's level over `splats` (on this mission's grid),
    /// e.g. with a door moved.
    ///
    /// # Errors
    ///
    /// [`MissionError::Invalid`] if the floor has no walkable surface.
    pub fn regrow(&self, floor: usize, splats: &[Splat]) -> Result<Level, MissionError> {
        let (origin, nx, ny) = self.grid;
        let grid = SurfaceGrid::new(splats, origin, nx, ny, &self.params);
        grow_level(&self.building, &grid, &self.building.floors[floor])
    }

    /// A reachable point for `target`: inside the room (shrunk by 0.2 m),
    /// or within 1 m of the object; `None` if the robot cannot get there.
    #[must_use]
    pub fn reachable_goal(&self, target: &Target) -> Option<DVec2> {
        let p = self.nearest_walkable(target.floor, target.point)?;
        let ok = match &target.kind {
            TargetKind::Room(region) => self.building.room(*region).is_some_and(|r| {
                p.x > r.min.x + 0.2
                    && p.x < r.max.x - 0.2
                    && p.y > r.min.y + 0.2
                    && p.y < r.max.y - 0.2
            }),
            TargetKind::Object(_) => p.distance(target.point) < 1.0,
            TargetKind::Floor(_) => p.distance(target.point) < 2.0,
            TargetKind::Point => p.distance(target.point) < 1.0,
        };
        ok.then_some(p)
    }

    /// Books `plan`'s lift rides: later plans wait for the car until they
    /// are over (the lift as a shared resource, first come first served).
    pub fn book_lift(&mut self, plan: &MissionPlan) {
        self.lift_bookings.extend(plan.rides.iter().cloned());
    }

    /// Replaces a floor's level, e.g. after the robot found a door shut
    /// ([`Mission::regrow`] with the door's splats moved).
    pub fn set_level(&mut self, level: Level) {
        let floor = level.floor;
        self.levels[floor] = level;
    }

    /// Cells of `floor`'s level a robot can reach from its seed without
    /// steeper slopes than the vehicle takes.
    #[must_use]
    pub fn reachable(&self, floor: usize) -> Vec<bool> {
        self.reachable_on(&self.levels[floor])
    }

    /// [`Mission::reachable`] on any level of this building, e.g. one grown
    /// with a door closed.
    #[must_use]
    pub fn reachable_on(&self, level: &Level) -> Vec<bool> {
        let floor = level.floor;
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
        let Some(start) =
            nearest_on(level, z0, level.seed, |_| true).and_then(|p| f.nearest_node(p))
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
        self.landing_pair(lower).map(|p| p.0)
    }

    /// The top of the stairs from `lower`, on the lower level and on the
    /// upper one: the same point where the two surfaces share one; else
    /// (a stairwell, where the floor above the stairs' top is the floor
    /// below's ceiling) the top tread on the lower level and the floor
    /// cell beside it, within 0.2 m, on the upper.
    fn landing_pair(&self, lower: usize) -> Option<(DVec2, DVec2)> {
        let stairs = self.building.stairs.iter().find(|s| s.lower == lower)?;
        let (a, b) = (
            &self.levels[lower].field,
            &self.levels.get(lower + 1)?.field,
        );
        let (ra, rb) = (self.reachable(lower), self.reachable(lower + 1));
        let z = self.building.floors[lower + 1].z_m;
        let centre = (0.5 * (stairs.min + stairs.max)).truncate();
        let (nx, ny) = a.dims();
        let cells = || (0..ny).flat_map(move |y| (0..nx).map(move |x| (x, y)));
        let shared: Vec<(DVec2, DVec2)> = cells()
            .filter(|(x, y)| {
                let (ha, hb) = (a.node_height(*x, *y), b.node_height(*x, *y));
                ra[y * nx + x]
                    && rb[y * nx + x]
                    && (ha - z).abs() < 0.35
                    && (hb - z).abs() < 0.35
                    && (ha - hb).abs() < 0.08
            })
            .map(|(x, y)| (a.node_position(x, y), a.node_position(x, y)))
            .collect();
        let r = (0.2 / a.resolution_m()).ceil() as i64;
        let side: Vec<(DVec2, DVec2)> = if !shared.is_empty() {
            shared
        } else {
            cells()
                .filter(|(x, y)| ra[y * nx + x] && (a.node_height(*x, *y) - z).abs() < 0.35)
                .filter_map(|(x, y)| {
                    let ha = a.node_height(x, y);
                    (-r..=r)
                        .flat_map(|dy| (-r..=r).map(move |dx| (dx, dy)))
                        .filter_map(|(dx, dy)| {
                            let (u, v) = (x as i64 + dx, y as i64 + dy);
                            (u >= 0 && v >= 0 && u < nx as i64 && v < ny as i64)
                                .then_some((u as usize, v as usize))
                        })
                        .find(|(u, v)| {
                            let hb = b.node_height(*u, *v);
                            rb[v * nx + u] && (hb - z).abs() < 0.15 && (hb - ha).abs() < 0.35
                        })
                        .map(|(u, v)| (a.node_position(x, y), b.node_position(u, v)))
                })
                .collect()
        };
        // Of these, the nearest the stairs from which the upper floor can
        // be walked on within the vehicle's limits (side slopes included).
        let mut side = side;
        side.sort_by(|p, q| p.0.distance(centre).total_cmp(&q.0.distance(centre)));
        let home_a = self.nearest_walkable(lower, self.levels[lower].seed)?;
        let home_b = self.nearest_walkable(lower + 1, self.levels[lower + 1].seed)?;
        let walkable = |field: &HeightField, from: DVec2, to: DVec2| {
            TerrainAstar {
                max_expansions: 400_000,
            }
            .plan(&TerrainProblem {
                field: Arc::new(field.clone()),
                start_m: from,
                goal_m: to,
                vehicle: self.vehicle,
                objective: TerrainObjective::WalkingTime,
                enforce_limits: true,
            })
            .is_ok()
        };
        side.into_iter()
            .take(80)
            .step_by(4)
            .find(|(bottom, top)| walkable(a, home_a, *bottom) && walkable(b, *top, home_b))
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
        // Plan in space first, then walk it at the vehicle's speed for each
        // slope.
        let path = TerrainAstar {
            max_expansions: 2_000_000,
        }
        .plan(&TerrainProblem {
            field: field.clone(),
            start_m: from,
            goal_m: to,
            vehicle: self.vehicle,
            objective: TerrainObjective::WalkingTime,
            enforce_limits: true,
        })
        .map_err(fail)?;
        if forecast.agents.is_empty() {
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
        // People to wait for or go round: plan in space and time on the
        // surface within 1.5 m of the spatial path (the whole house in
        // time is too large a search).
        let crop = crop_around(&field, &path.points, 1.5);
        self.planner
            .plan(&TimedTerrainProblem {
                field: Arc::new(crop),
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
        self.plan_via(text, start, start_t_s, forecast, Via::Either)
    }

    /// [`Mission::plan`], between floors only by `via`.
    ///
    /// # Errors
    ///
    /// Parse, match or planning errors.
    pub fn plan_via(
        &self,
        text: &str,
        start: DVec3,
        start_t_s: f64,
        forecast: &ForecastSet,
        via: Via,
    ) -> Result<MissionPlan, MissionError> {
        let command = parse_command(text)?;
        self.plan_command(command, start, start, start_t_s, forecast, via)
    }

    /// Plans `previous`'s command again from where the robot is now, e.g.
    /// after it found the world not as the map said ([`Mission::set_level`]).
    /// Floor words keep their meaning from where the command was given.
    ///
    /// # Errors
    ///
    /// Match or planning errors.
    pub fn replan(
        &self,
        previous: &MissionPlan,
        at: DVec3,
        t_s: f64,
        forecast: &ForecastSet,
    ) -> Result<MissionPlan, MissionError> {
        self.plan_command(
            previous.command.clone(),
            previous.asked_from,
            at,
            t_s,
            forecast,
            Via::Either,
        )
    }

    fn plan_command(
        &self,
        command: Command,
        asked_from: DVec3,
        start: DVec3,
        start_t_s: f64,
        forecast: &ForecastSet,
        via: Via,
    ) -> Result<MissionPlan, MissionError> {
        let targets = self.building.candidates(&command, asked_from);
        self.plan_targets(
            command, targets, asked_from, start, start_t_s, forecast, via,
        )
    }

    /// The plan to the first of `targets` the robot can reach.
    #[allow(clippy::too_many_arguments)]
    fn plan_targets(
        &self,
        command: Command,
        targets: Vec<Target>,
        asked_from: DVec3,
        start: DVec3,
        start_t_s: f64,
        forecast: &ForecastSet,
        via: Via,
    ) -> Result<MissionPlan, MissionError> {
        let mut skipped = Vec::new();
        let mut last_err = None;
        for target in targets {
            let Some(goal) = self.reachable_goal(&target) else {
                skipped.push(format!("{} (shut in)", target.description));
                continue;
            };
            match self.plan_to(&target, goal, start, start_t_s, forecast, via) {
                Ok((legs, rides, alternative)) => {
                    return Ok(MissionPlan {
                        command,
                        target,
                        legs,
                        openings: Vec::new(),
                        rides,
                        alternative,
                        asked_from,
                        skipped,
                    })
                }
                Err(e) => {
                    skipped.push(format!("{} (no path)", target.description));
                    last_err = Some(e);
                }
            }
        }
        Err(last_err
            .unwrap_or_else(|| MissionError::NoMatch(format!("no reachable {}", command.target))))
    }

    /// The legs from `start` to `goal` (a point for `target`), floor by
    /// floor through the landings.
    fn plan_to(
        &self,
        target: &Target,
        goal: DVec2,
        start: DVec3,
        start_t_s: f64,
        forecast: &ForecastSet,
        via: Via,
    ) -> Result<Route, MissionError> {
        let no = |w: &str| Err(MissionError::NoPlan(format!("not by {w}")));
        let by_lift = if via == Via::Stairs {
            no("lift")
        } else {
            self.lift_legs(target, goal, start, start_t_s, forecast)
        };
        let by_stairs = if via == Via::Lift && self.building.floor_of(start.z) != target.floor {
            no("stairs")
        } else {
            self.stairs_legs(target, goal, start, start_t_s, forecast)
                .map(|l| (l, Vec::new()))
        };
        let end = |r: &(Vec<Leg>, Vec<Ride>)| {
            r.0.last()
                .and_then(|l| l.path.times_s.last().copied())
                .unwrap_or(f64::INFINITY)
        };
        match (by_lift, by_stairs) {
            (Ok(l), Ok(s)) => {
                if end(&l) <= end(&s) {
                    Ok((l.0, l.1, Some(format!("by stairs: {:.1} s", end(&s)))))
                } else {
                    Ok((s.0, s.1, Some(format!("by lift: {:.1} s", end(&l)))))
                }
            }
            (Ok(l), Err(e)) => Ok((l.0, l.1, Some(format!("by stairs: {e}")))),
            (Err(_), s) => s.map(|(a, b)| (a, b, None)),
        }
    }

    /// By lift: to the lift stop on this floor, the ride (waiting for the
    /// car, the doors, the trip), and on from the stop on the goal's floor.
    fn lift_legs(
        &self,
        target: &Target,
        goal: DVec2,
        start: DVec3,
        start_t_s: f64,
        forecast: &ForecastSet,
    ) -> Result<(Vec<Leg>, Vec<Ride>), MissionError> {
        let from = self.building.floor_of(start.z);
        let none = || MissionError::NoPlan("no lift between these floors".into());
        if from == target.floor {
            return Err(none());
        }
        let stop = |f: usize| {
            self.building
                .lift_stops
                .iter()
                .find(|s| s.floor == f)
                .and_then(|s| self.nearest_walkable(f, s.door))
        };
        let (a, b) = (
            stop(from).ok_or_else(none)?,
            stop(target.floor).ok_or_else(none)?,
        );
        let z = |f: usize| self.building.floors[f].z_m;
        let walk = self.leg(from, start.truncate(), a, start_t_s, forecast)?;
        let called = *walk.times_s.last().unwrap_or(&start_t_s);
        let lift = &self.lift;
        // The car is free once the last booked ride is over, where it left
        // that rider.
        let (free_s, car_floor) = self
            .lift_bookings
            .iter()
            .max_by(|a, b| a.off_s.total_cmp(&b.off_s))
            .map_or((f64::NEG_INFINITY, lift.car_floor), |r| (r.off_s, r.to));
        let board =
            called.max(free_s) + (z(car_floor) - z(from)).abs() / lift.speed_mps + lift.doors_s;
        let off = board + (z(target.floor) - z(from)).abs() / lift.speed_mps + 2.0 * lift.doors_s;
        let pa = a.extend(walk.points.last().map_or(z(from), |p| p.z));
        let pb = b.extend(
            self.levels[target.floor]
                .field
                .height_at(b)
                .unwrap_or(z(target.floor)),
        );
        let ride = TimedTerrainPath {
            points: vec![pa, pa, pb],
            times_s: vec![called, board, off],
        };
        let on = self.leg(target.floor, b, goal, off, forecast)?;
        Ok((
            vec![
                Leg {
                    description: "to the lift".into(),
                    floor: from,
                    path: walk,
                },
                Leg {
                    description: format!("lift to the {}", floor_name(target.floor)),
                    floor: target.floor,
                    path: ride,
                },
                Leg {
                    description: format!("to {}", target.description),
                    floor: target.floor,
                    path: on,
                },
            ],
            vec![Ride {
                from,
                to: target.floor,
                called_s: called,
                board_s: board,
                off_s: off,
            }],
        ))
    }

    /// By stairs, floor by floor through the landings.
    fn stairs_legs(
        &self,
        target: &Target,
        goal: DVec2,
        start: DVec3,
        start_t_s: f64,
        forecast: &ForecastSet,
    ) -> Result<Vec<Leg>, MissionError> {
        let mut floor = self.building.floor_of(start.z);
        let mut at = start.truncate();
        let mut t = start_t_s;
        let mut legs: Vec<Leg> = Vec::new();
        // Waypoints: each landing on the way, then the goal.
        let mut stops = Vec::new();
        while floor != target.floor {
            let (next, lower) = if target.floor > floor {
                (floor + 1, floor)
            } else {
                (floor - 1, floor - 1)
            };
            let (top_lower, top_upper) = self.landing_pair(lower).ok_or_else(|| {
                MissionError::NoPlan(format!("no stairs from the {}", floor_name(lower)))
            })?;
            // Going up: to the top tread on this level, on from the floor
            // beside it; going down, the other way round.
            let (to, then) = if next > floor {
                (top_lower, top_upper)
            } else {
                (top_upper, top_lower)
            };
            let description = if next > floor {
                format!("to the stairs and up to the {}", floor_name(next))
            } else {
                format!("to the stairs on the {}", floor_name(floor))
            };
            stops.push((floor, to, then, description));
            floor = next;
        }
        stops.push((floor, goal, goal, format!("to {}", target.description)));
        let mut prev: Option<TimedTerrainPath> = None;
        for (i, (floor, to, then, description)) in stops.iter().enumerate() {
            // Where the next leg cannot start in time (someone is on the
            // stairs, coming the other way), wait longer on this one, short
            // of the landing.
            let mut planned = None;
            let mut last_err = None;
            for delay in (0..=40).map(f64::from) {
                let Some(before) = prev.as_ref() else {
                    match self.leg(*floor, at, *to, t, forecast) {
                        Ok(p) => planned = Some((None, p)),
                        Err(e) => last_err = Some(e),
                    }
                    break;
                };
                let Some(held) = hold_before_end(before, delay, 1.2, forecast, 0.35) else {
                    continue;
                };
                let start = *held.times_s.last().unwrap_or(&t);
                match self.leg(*floor, at, *to, start, forecast) {
                    Ok(p) => {
                        planned = Some((Some(held), p));
                        break;
                    }
                    Err(e) => last_err = Some(e),
                }
                if forecast.agents.is_empty() {
                    break;
                }
            }
            let Some((held, path)) = planned else {
                return Err(last_err.unwrap_or_else(|| {
                    MissionError::NoPlan("no safe time to take the stairs".into())
                }));
            };
            if let Some(h) = held {
                if let Some(l) = legs.last_mut() {
                    l.path = h;
                }
            }
            t = *path.times_s.last().unwrap_or(&t);
            at = *then;
            prev = Some(path.clone());
            legs.push(Leg {
                description: description.clone(),
                floor: *floor,
                path,
            });
            let _ = i;
        }
        Ok(legs)
    }

    /// Plans an errand such as "bring me the book from the bedroom
    /// upstairs" ([`parse_errand`](crate::parse_errand)): to the nearest
    /// matching object the robot can reach and carry (at most
    /// [`MAX_ITEM_M`] long, within [`REACH_M`] of its floor), `handle_s` to pick it up, back to `start`
    /// (or to the place named) with it, and `handle_s` to hand it over.
    ///
    /// # Errors
    ///
    /// Parse, match or planning errors; [`MissionError::NoMatch`] if the
    /// item is a room or a floor, not something to carry.
    pub fn plan_errand(
        &self,
        text: &str,
        start: DVec3,
        start_t_s: f64,
        forecast: &ForecastSet,
        handle_s: f64,
    ) -> Result<ErrandPlan, MissionError> {
        let errand = crate::parse_errand(text)?;
        self.plan_errand_parsed(errand, start, start_t_s, forecast, handle_s)
    }

    /// [`Mission::plan_errand`] for an errand already parsed, e.g. by
    /// [`crate::llm`].
    ///
    /// # Errors
    ///
    /// As [`Mission::plan_errand`], less parse errors.
    pub fn plan_errand_parsed(
        &self,
        errand: Errand,
        start: DVec3,
        start_t_s: f64,
        forecast: &ForecastSet,
        handle_s: f64,
    ) -> Result<ErrandPlan, MissionError> {
        // Only objects can be fetched: small enough to carry, low enough
        // to reach from their floor.
        let carryable = |t: &Target| {
            let TargetKind::Object(id) = t.kind else {
                return false;
            };
            self.building.objects.iter().any(|o| {
                let size = o.max - o.min;
                o.id == id
                    && size.max_element() <= MAX_ITEM_M
                    && o.min.z - self.building.floors[t.floor].z_m <= REACH_M
            })
        };
        let targets: Vec<Target> = self
            .building
            .candidates(&errand.item, start)
            .into_iter()
            .filter(carryable)
            .collect();
        if targets.is_empty() {
            return Err(MissionError::NoMatch(format!(
                "no {} to carry (at most {MAX_ITEM_M} m, within {REACH_M} m of the floor)",
                errand.item.target
            )));
        }
        let fetch = self.plan_targets(
            errand.item.clone(),
            targets,
            start,
            start,
            start_t_s,
            forecast,
            Via::Either,
        )?;
        let at = fetch.end_point().unwrap_or(start);
        let pick_s = (fetch.end_s(), fetch.end_s() + handle_s);
        let carry = match &errand.deliver {
            Deliver::Me => {
                let floor = self.building.floor_of(start.z);
                let target = Target {
                    kind: TargetKind::Point,
                    description: format!("back to you on the {}", floor_name(floor)),
                    floor,
                    point: start.truncate(),
                };
                let goal = self.reachable_goal(&target).ok_or_else(|| {
                    MissionError::NoPlan("cannot get back to where it was asked".into())
                })?;
                let (legs, rides, alternative) =
                    self.plan_to(&target, goal, at, pick_s.1, forecast, Via::Either)?;
                MissionPlan {
                    command: Command {
                        target: "me".into(),
                        floor: crate::FloorQualifier::Floor(floor),
                        ordinal: 0,
                        in_room: None,
                        near: None,
                    },
                    target,
                    legs,
                    openings: Vec::new(),
                    rides,
                    alternative,
                    asked_from: start,
                    skipped: Vec::new(),
                }
            }
            Deliver::To(place) => {
                self.plan_command(place.clone(), start, at, pick_s.1, forecast, Via::Either)?
            }
        };
        let drop_s = (carry.end_s(), carry.end_s() + handle_s);
        Ok(ErrandPlan {
            errand,
            fetch,
            carry,
            pick_s,
            drop_s,
        })
    }

    /// [`Mission::plan`] for a command already parsed, e.g. by
    /// [`crate::llm`].
    ///
    /// # Errors
    ///
    /// Match or planning errors.
    pub fn plan_parsed(
        &self,
        command: Command,
        start: DVec3,
        start_t_s: f64,
        forecast: &ForecastSet,
    ) -> Result<MissionPlan, MissionError> {
        self.plan_command(command, start, start, start_t_s, forecast, Via::Either)
    }

    /// Plans "go to the kitchen, then the bedroom upstairs": the text split
    /// by [`split_sequence`](crate::split_sequence), then
    /// [`Mission::plan_sequence`].
    ///
    /// # Errors
    ///
    /// The first step's parse, match or planning error.
    pub fn plan_text(
        &self,
        text: &str,
        start: DVec3,
        start_t_s: f64,
        forecast: &ForecastSet,
    ) -> Result<Vec<MissionPlan>, MissionError> {
        let steps = crate::split_sequence(text);
        let refs: Vec<&str> = steps.iter().map(String::as_str).collect();
        self.plan_sequence(&refs, start, start_t_s, forecast)
    }

    /// Plans several commands one after another ("go to the kitchen", then
    /// "go to the bedroom upstairs"), each from where the last one ended.
    ///
    /// # Errors
    ///
    /// The first command's parse, match or planning error.
    pub fn plan_sequence(
        &self,
        texts: &[&str],
        start: DVec3,
        start_t_s: f64,
        forecast: &ForecastSet,
    ) -> Result<Vec<MissionPlan>, MissionError> {
        let mut out: Vec<MissionPlan> = Vec::new();
        let (mut at, mut t) = (start, start_t_s);
        for text in texts {
            let plan = self.plan(text, at, t, forecast)?;
            at = plan.end_point().unwrap_or(at);
            t = plan.end_s();
            out.push(plan);
        }
        Ok(out)
    }
}
