//! Planning once or replanning as it goes: commands in words in a scanned
//! house with people walking about.
//!
//! - **Place:** the two-storey house of `examples/upstairs.rs` (HM3D
//!   00861).
//! - **People:** a few people on each floor, each walking from one random
//!   spot to another along the shortest way over the floor (kept 0.35 m
//!   from walls), at their own speed (0.9-1.3 m/s), pausing 1-3 s between
//!   walks. They do not react to the robot.
//! - **Missions:** a robot (the house's legged vehicle) gets a command in
//!   words ("go to the bedroom upstairs", "go to the kitchen", ...) at a
//!   random spot; it may cross floors by the stairs.
//! - **Ways to carry it out, same mission planner:**
//!   - `once`: one plan, on a constant-velocity forecast of the people at
//!     the start (from 3.2 s of watching them, 6 s ahead), followed to the
//!     end;
//!   - `replan`: the same, planned again every second from where it is, on
//!     a fresh forecast (`Mission::replan`; not while on the stairs);
//!   - `still`: replanned every second, with the people where they are,
//!     standing still, as a costmap's obstacle layer has them.
//! - **Collision:** the robot within 0.5 m of a person (centre to centre,
//!   on the same floor).
//!
//! ```bash
//! cargo run --release --example mission_crowd -- data/house.ply data/house.json [episodes] [--react] [--wait] [--least-risk]
//! ```

use std::collections::VecDeque;

use glam::{DVec2, DVec3};
use robot_foresight::{
    AgentTrack, ConstantVelocityForecaster, ForecastSet, Forecaster, TimedState,
};
use robot_mission::{Building, Catalog, Mission, MissionPlan, SurfaceParams};
use robot_navigation::{SplatScene, TerrainVehicle};

const ORIGIN: DVec2 = DVec2::new(-12.2, -9.6);
const NX: usize = 296;
const NY: usize = 224;
/// People per floor.
const PEOPLE: [usize; 2] = [4, 3];
const DT_S: f64 = 0.1;
const REPLAN_S: f64 = 1.0;
const MAX_S: f64 = 90.0;
const COLLIDE_M: f64 = 0.5;
/// How far ahead people are forecast (s), as in the THÖR benchmark: a
/// straight line much longer than that runs through the house's walls, and
/// its growing uncertainty fills the corridors.
const FORECAST_S: f64 = 6.0;
const COMMANDS: [&str; 6] = [
    "go to the bedroom upstairs",
    "go to the kitchen",
    "go to the living room",
    "go to the office upstairs",
    "go to the second bedroom upstairs",
    "go to the dining room",
];

/// A small deterministic random number generator (xorshift64*).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn below(&mut self, n: usize) -> usize {
        ((self.next() * n as f64) as usize).min(n - 1)
    }
}

/// Where people can walk on one floor: nodes of the level at floor
/// height, 0.35 m clear of anything else.
struct FloorMap {
    z: f64,
    nx: usize,
    ny: usize,
    ok: Vec<bool>,
    pos: Vec<DVec2>,
}

impl FloorMap {
    fn new(mission: &Mission, floor: usize) -> Self {
        let level = &mission.levels[floor];
        let f = &level.field;
        let (nx, ny) = f.dims();
        let z = mission.building.floors[floor].z_m;
        let reach = mission.reachable(floor);
        let flat: Vec<bool> = (0..nx * ny)
            .map(|i| reach[i] && (f.node_height(i % nx, i / nx) - z).abs() < 0.15)
            .collect();
        let r = (0.35 / f.resolution_m()).ceil() as i64;
        let ok = (0..nx * ny)
            .map(|i| {
                let (x, y) = ((i % nx) as i64, (i / nx) as i64);
                (-r..=r).all(|dy| {
                    (-r..=r).all(|dx| {
                        let (a, b) = (x + dx, y + dy);
                        dx * dx + dy * dy > r * r
                            || (a >= 0
                                && b >= 0
                                && (a as usize) < nx
                                && (b as usize) < ny
                                && flat[b as usize * nx + a as usize])
                    })
                })
            })
            .collect();
        let pos = (0..nx * ny)
            .map(|i| f.node_position(i % nx, i / nx))
            .collect();
        Self { z, nx, ny, ok, pos }
    }

    /// Shortest way between two nodes (8-connected BFS), as positions.
    fn path(&self, a: usize, b: usize) -> Option<Vec<DVec2>> {
        let mut prev = vec![usize::MAX; self.ok.len()];
        prev[a] = a;
        let mut q = VecDeque::from([a]);
        while let Some(i) = q.pop_front() {
            if i == b {
                break;
            }
            let (x, y) = ((i % self.nx) as i64, (i / self.nx) as i64);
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
                let (u, v) = (x + dx, y + dy);
                if u < 0 || v < 0 || u as usize >= self.nx || v as usize >= self.ny {
                    continue;
                }
                let j = v as usize * self.nx + u as usize;
                if self.ok[j] && prev[j] == usize::MAX {
                    prev[j] = i;
                    q.push_back(j);
                }
            }
        }
        if prev[b] == usize::MAX {
            return None;
        }
        let mut out = vec![self.pos[b]];
        let mut i = b;
        while i != a {
            i = prev[i];
            out.push(self.pos[i]);
        }
        out.reverse();
        Some(out)
    }
}

/// One person's walk, sampled every `DT_S` from -5 s.
struct Person {
    floor: usize,
    at: Vec<DVec3>,
}

impl Person {
    fn new(map: &FloorMap, floor: usize, rng: &mut Rng) -> Option<Self> {
        let nodes: Vec<usize> = (0..map.ok.len()).filter(|i| map.ok[*i]).collect();
        let mut here = nodes[rng.below(nodes.len())];
        let speed = 0.9 + 0.4 * rng.next();
        let mut at = Vec::new();
        let n = ((MAX_S + 10.0) / DT_S) as usize;
        let mut tries = 0;
        while at.len() < n && tries < 200 {
            tries += 1;
            let there = nodes[rng.below(nodes.len())];
            if map.pos[there].distance(map.pos[here]) < 3.0 {
                continue;
            }
            let Some(path) = map.path(here, there) else {
                continue;
            };
            // Walk the path at `speed`.
            let mut p = path[0];
            let mut k = 1;
            while k < path.len() {
                let mut left = speed * DT_S;
                while left > 0.0 && k < path.len() {
                    let d = p.distance(path[k]);
                    if d <= left {
                        left -= d;
                        p = path[k];
                        k += 1;
                    } else {
                        p += (path[k] - p) / d * left;
                        left = 0.0;
                    }
                }
                at.push(p.extend(map.z));
            }
            for _ in 0..((1.0 + 2.0 * rng.next()) / DT_S) as usize {
                at.push(p.extend(map.z));
            }
            here = there;
        }
        (at.len() >= n).then_some(Self { floor, at })
    }

    /// Where they are at `t` (from -5 s).
    fn position(&self, t: f64) -> DVec3 {
        let k = ((t + 5.0) / DT_S).round().max(0.0) as usize;
        self.at[k.min(self.at.len() - 1)]
    }
}

/// The people as the robot sees them at `t` (`seen(i, t)`: where person
/// `i` was at `t`): 3.2 s of observations every 0.4 s; with `still`, all
/// at where they are now.
fn forecast(n: usize, seen: &dyn Fn(usize, f64) -> DVec3, t: f64, still: bool) -> ForecastSet {
    let tracks: Vec<AgentTrack> = (0..n)
        .map(|id| {
            let now = seen(id, t);
            AgentTrack {
                agent_id: id as u64,
                radius_m: 0.25,
                history: (0..8)
                    .rev()
                    .map(|k| {
                        let tt = t - 0.4 * f64::from(k);
                        let at = if still { now } else { seen(id, tt) };
                        TimedState {
                            t_s: tt,
                            position_m: at + DVec3::Z * 0.9,
                            velocity_mps: DVec3::ZERO,
                        }
                    })
                    .collect(),
            }
        })
        .collect();
    let f = ConstantVelocityForecaster {
        dt_s: 0.2,
        sigma0_m: 0.05,
        sigma_growth_mps: if still { 0.0 } else { 0.15 },
    };
    let mut set = f.forecast(&tracks, t, FORECAST_S).expect("forecast");
    for a in &mut set.agents {
        a.half_height_m = 0.9;
    }
    set
}

/// How the people and the robot behave beyond their plans.
#[derive(Clone, Copy, Debug, Default)]
struct Opts {
    /// People step aside from the robot: pushed by a social force
    /// (Helbing and Molnár 1995, as in robot-stack's THÖR benchmark) and
    /// pulled back onto their walk by a critically damped spring.
    react: bool,
    /// When no safe plan is found, the robot stops where it is and tries
    /// again (for up to `WAIT_MAX_S`, then goes on with its old plan).
    wait: bool,
}

/// The people's reaction (see `Opts::react`): repulsion at contact
/// (m/s^2), its range (m), the weight of a robot behind a person, the
/// spring back (1/s^2), fastest sidestep (m/s) and farthest (m; kept small,
/// as the sidestep does not know about walls).
const PUSH_MPS2: f64 = 2.1;
const PUSH_RANGE_M: f64 = 0.3;
const BEHIND: f64 = 0.35;
const SPRING: f64 = 2.0;
const SIDESTEP_MPS: f64 = 1.0;
const SIDESTEP_M: f64 = 0.6;
const ROBOT_RADIUS_M: f64 = 0.25;
const PERSON_RADIUS_M: f64 = 0.25;
/// The cost of risk above the threshold with `--least-risk` (s per second
/// at probability 1).
const LEAST_RISK_WEIGHT_S: f64 = 50.0;
/// Longest a robot waits for a safe plan before going on with its old one.
const WAIT_MAX_S: f64 = 5.0;

/// Where each person has been in one run (every `DT_S` from 0 s), and
/// their sidestep.
struct Crowd<'a> {
    people: &'a [Person],
    seen: Vec<Vec<DVec3>>,
    off: Vec<(DVec3, DVec3)>,
}

impl<'a> Crowd<'a> {
    fn new(people: &'a [Person]) -> Self {
        Self {
            people,
            seen: people.iter().map(|p| vec![p.position(0.0)]).collect(),
            off: vec![(DVec3::ZERO, DVec3::ZERO); people.len()],
        }
    }

    /// Where person `i` was at `t` (before 0 s, on their walk).
    fn at(&self, i: usize, t: f64) -> DVec3 {
        if t <= 0.0 {
            return self.people[i].position(t);
        }
        let k = (t / DT_S).round() as usize;
        self.seen[i][k.min(self.seen[i].len() - 1)]
    }

    /// Everyone one step on, to `t`, with the robot at `robot`.
    fn step(&mut self, t: f64, robot: DVec3, react: bool) {
        for (i, p) in self.people.iter().enumerate() {
            let walk = p.position(t);
            let (mut off, mut vel) = self.off[i];
            if react && (walk.z - robot.z).abs() < 1.0 {
                let away = (walk + off - robot).truncate();
                let d = away.length().max(1e-6);
                let n = (away / d).extend(0.0);
                let heading = (walk - p.position(t - DT_S)).truncate().normalize_or_zero();
                let cos = if heading == DVec2::ZERO {
                    1.0
                } else {
                    heading.dot(-away / d)
                };
                let w = BEHIND + (1.0 - BEHIND) * 0.5 * (1.0 + cos);
                let push =
                    PUSH_MPS2 * ((ROBOT_RADIUS_M + PERSON_RADIUS_M - d) / PUSH_RANGE_M).exp() * w;
                let acc = n * push - off * SPRING - vel * 2.0 * SPRING.sqrt();
                vel = (vel + acc * DT_S).clamp_length_max(SIDESTEP_MPS);
            } else {
                vel = (vel - (off * SPRING + vel * 2.0 * SPRING.sqrt()) * DT_S)
                    .clamp_length_max(SIDESTEP_MPS);
            }
            off = (off + vel * DT_S).clamp_length_max(SIDESTEP_M);
            self.off[i] = (off, vel);
            self.seen[i].push(walk + off);
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Outcome {
    collided: bool,
    reached: bool,
    time_s: f64,
    min_clear_m: f64,
    replans: usize,
    failed_replans: usize,
    waited_s: f64,
}

/// Carries out `command` from `start` among `people`.
fn run(
    mission: &Mission,
    people: &[Person],
    command: &str,
    start: DVec3,
    method: &str,
    opts: Opts,
) -> Option<Outcome> {
    let still = method == "still";
    let diag = std::env::var("CROWD_DIAG").is_ok();
    let mut crowd = Crowd::new(people);
    let n = people.len();
    let first = {
        let seen = |i: usize, tt: f64| crowd.at(i, tt);
        mission.plan(command, start, 0.0, &forecast(n, &seen, 0.0, still))
    };
    let mut plan: MissionPlan = match first {
        Ok(p) => p,
        Err(e) => {
            if diag {
                eprintln!("DIAG init {method}: {e}");
            }
            // No plan around the people at the start: it sets off on one
            // without them (and, replanning, finds one as they move).
            mission
                .plan(command, start, 0.0, &ForecastSet::empty(0.0))
                .ok()?
        }
    };
    let mut out = Outcome {
        min_clear_m: f64::INFINITY,
        ..Outcome::default()
    };
    let floors = &mission.building.floors;
    let mut t = 0.0;
    let mut next_replan = REPLAN_S;
    // The plan runs `delay` behind the clock while the robot has waited;
    // `waiting` is how long it has waited this time.
    let (mut delay, mut waiting) = (0.0, 0.0);
    let mut at = start;
    let hitlog = std::env::var("CROWD_HITLOG").is_ok();
    // Where the robot was, every DT_S from 0 s.
    let mut seen_robot = vec![start];
    let robot_at =
        |seen: &[DVec3], t: f64| seen[((t.max(0.0) / DT_S).round() as usize).min(seen.len() - 1)];
    while t < MAX_S {
        t += DT_S;
        if waiting > 0.0 {
            delay += DT_S;
            waiting += DT_S;
            out.waited_s += DT_S;
        } else {
            at = plan.position_at(t - delay)?.0;
        }
        crowd.step(t, at, opts.react);
        for i in 0..n {
            let p = crowd.at(i, t);
            if (p.z - at.z).abs() < 1.0 {
                let d = p.truncate().distance(at.truncate());
                out.min_clear_m = out.min_clear_m.min(d - COLLIDE_M);
                if d < COLLIDE_M && !out.collided && hitlog {
                    // Who closed the gap over the last second: the robot's
                    // and the person's speed towards the other.
                    let (r0, p0) = (robot_at(&seen_robot, t - 1.0), crowd.at(i, t - 1.0));
                    let towards = (p - at).truncate().normalize_or_zero();
                    let robot_in = (at - r0).truncate().dot(towards);
                    let person_in = -(p - p0).truncate().dot(towards);
                    let floor = floors.iter().any(|f| (at.z - f.z_m).abs() < 0.15);
                    eprintln!(
                        "HITLOG {method} t {t:.1} robot_in {robot_in:.2} person_in {person_in:.2} robot_speed {:.2} person_speed {:.2} on_floor {floor} waiting {} since_replan {:.1}",
                        (at - r0).truncate().length(),
                        (p - p0).truncate().length(),
                        waiting > 0.0,
                        t - (next_replan - REPLAN_S)
                    );
                }
                out.collided |= d < COLLIDE_M;
            }
        }
        seen_robot.push(at);
        if t - delay >= plan.end_s() {
            out.reached = true;
            out.time_s = t;
            return Some(out);
        }
        let on_floor = floors.iter().any(|f| (at.z - f.z_m).abs() < 0.15);
        if method != "once" && t >= next_replan - 1e-9 && on_floor {
            next_replan = t + REPLAN_S;
            out.replans += 1;
            let seen = |i: usize, tt: f64| crowd.at(i, tt);
            match mission.replan(&plan, at, t, &forecast(n, &seen, t, still)) {
                Ok(p) => {
                    plan = p;
                    delay = 0.0;
                    waiting = 0.0;
                }
                Err(e) => {
                    if diag {
                        eprintln!("DIAG replan {method}: {e}");
                    }
                    out.failed_replans += 1;
                    // Stop and try again, for a while; then go on.
                    if opts.wait && waiting < WAIT_MAX_S {
                        waiting = waiting.max(1e-9);
                    } else {
                        waiting = 0.0;
                    }
                }
            }
        }
    }
    out.time_s = MAX_S;
    Some(out)
}

fn env(key: &str, default: f64) -> f64 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

#[allow(clippy::too_many_lines)]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: mission_crowd HOUSE.ply HOUSE.json [episodes]");
        std::process::exit(2);
    }
    let episodes: usize = args
        .iter()
        .skip(3)
        .find_map(|s| s.parse().ok())
        .unwrap_or(40);
    let scene = SplatScene::from_ply_path(&args[1]).expect("splats");
    let catalog =
        Catalog::from_json(&std::fs::read_to_string(&args[2]).expect("catalog")).expect("json");
    let vehicle = TerrainVehicle {
        max_climb_rad: 40f64.to_radians(),
        max_descent_rad: 40f64.to_radians(),
        flat_speed_mps: 0.8,
        grade_decay: 1.6,
        ..TerrainVehicle::legged()
    };
    let mission = Mission::new(
        Building::from_catalog(&catalog).expect("building"),
        &scene.splats,
        ORIGIN,
        NX,
        NY,
        &SurfaceParams::quadruped(),
        vehicle,
    )
    .expect("mission");
    let mut mission = mission;
    mission.planner.max_expansions = env("CROWD_EXPANSIONS", 400_000.0) as usize;
    // --least-risk: with no safe path, the least risky one (each second at
    // a collision probability r above the threshold costs
    // LEAST_RISK_WEIGHT_S * (r - threshold) s more) instead of none.
    if args.iter().any(|a| a == "--least-risk") {
        mission.planner.fallback_risk_weight_s = LEAST_RISK_WEIGHT_S;
    }
    let mission = mission;
    if std::env::var("CROWD_TIME").is_ok() {
        let mut rng = Rng(3);
        let maps = [FloorMap::new(&mission, 0), FloorMap::new(&mission, 1)];
        let people: Vec<Person> = (0..2)
            .flat_map(|f| (0..PEOPLE[f]).map(move |_| f))
            .filter_map(|f| Person::new(&maps[f], f, &mut rng))
            .collect();
        let start = DVec3::new(-3.5, -2.0, 0.0);
        for (what, fc) in [
            ("empty", ForecastSet::empty(0.0)),
            (
                "people",
                forecast(people.len(), &|i, t| people[i].position(t), 0.0, false),
            ),
        ] {
            for c in ["go to the kitchen", "go to the bedroom upstairs"] {
                let t = std::time::Instant::now();
                let r = mission.plan(c, start, 0.0, &fc);
                println!(
                    "{what} {c}: {:?} in {:.2} s",
                    r.map(|p| p.end_s()),
                    t.elapsed().as_secs_f64()
                );
            }
        }
        return;
    }
    let maps = [FloorMap::new(&mission, 0), FloorMap::new(&mission, 1)];
    for (f, m) in maps.iter().enumerate() {
        println!(
            "floor {f}: {} walkable nodes for people",
            m.ok.iter().filter(|o| **o).count()
        );
    }
    let opts = Opts {
        react: args.iter().any(|a| a == "--react"),
        wait: args.iter().any(|a| a == "--wait"),
    };
    println!(
        "{opts:?}, least risk weight {}",
        mission.planner.fallback_risk_weight_s
    );
    let methods = ["once", "replan", "still"];
    let mut rng = Rng(env("CROWD_SEED", 7.0) as u64 * 0x9E37_79B9_7F4A_7C15 + 1);
    let mut jobs = Vec::new();
    while jobs.len() < episodes {
        let mut people = Vec::new();
        for (floor, n) in PEOPLE.iter().enumerate() {
            for _ in 0..*n {
                if let Some(p) = Person::new(&maps[floor], floor, &mut rng) {
                    people.push(p);
                }
            }
        }
        let floor = rng.below(2);
        let m = &maps[floor];
        let nodes: Vec<usize> = (0..m.ok.len()).filter(|i| m.ok[*i]).collect();
        let start = m.pos[nodes[rng.below(nodes.len())]].extend(m.z);
        // Not on top of anyone at the start.
        if people.iter().any(|p| {
            p.floor == floor && p.position(0.0).truncate().distance(start.truncate()) < 1.5
        }) {
            continue;
        }
        let command = COMMANDS[rng.below(COMMANDS.len())];
        if mission
            .plan(command, start, 0.0, &ForecastSet::empty(0.0))
            .is_err()
        {
            continue;
        }
        jobs.push((people, command, start));
    }
    let skip: Vec<usize> = std::env::var("CROWD_SKIP")
        .unwrap_or_default()
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    // Every (mission, method) is a task, taken in turn by whichever worker
    // is free; each is reported as it is done (to stderr), so a long run
    // that is cut short can be resumed (CROWD_SKIP: the missions done) and
    // summed up.
    let tasks: Vec<(usize, usize)> = (0..jobs.len())
        .filter(|i| !skip.contains(i))
        .flat_map(|i| (0..methods.len()).map(move |k| (i, k)))
        .collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done = std::sync::Mutex::new(vec![[None; 3]; jobs.len()]);
    let workers = std::thread::available_parallelism().map_or(1, usize::from);
    std::thread::scope(|sc| {
        for _ in 0..workers {
            sc.spawn(|| loop {
                let n = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&(i, k)) = tasks.get(n) else {
                    break;
                };
                let (people, command, start) = &jobs[i];
                let o = run(&mission, people, command, *start, methods[k], opts);
                eprintln!(
                    "DONE {i} {} | {}",
                    methods[k],
                    o.map_or("none".to_string(), |o| format!(
                        "{} {} {:.1} {:.2} {} {} {:.1}",
                        u8::from(o.collided),
                        u8::from(o.reached),
                        o.time_s,
                        o.min_clear_m.min(5.0),
                        o.replans,
                        o.failed_replans,
                        o.waited_s
                    ))
                );
                done.lock().expect("results")[i][k] = Some(o);
            });
        }
    });
    let results: Vec<(usize, [Option<Outcome>; 3])> = done
        .into_inner()
        .expect("results")
        .into_iter()
        .enumerate()
        .filter(|(i, _)| !skip.contains(i))
        .map(|(i, r)| (i, r.map(Option::flatten)))
        .collect();
    let mut by_method = [[0usize; 4]; 3];
    let mut time = [0.0f64; 3];
    let mut clear = [0.0f64; 3];
    let mut waited = [0.0f64; 3];
    let (mut only_once, mut only_replan, mut only_still, mut only_replan_vs_still) = (0, 0, 0, 0);
    let mut n = 0;
    let mut sorted = results;
    sorted.sort_by_key(|r| r.0);
    for (i, r) in &sorted {
        let [Some(a), Some(b), Some(c)] = r else {
            continue;
        };
        n += 1;
        for (k, o) in [a, b, c].iter().enumerate() {
            by_method[k][0] += usize::from(o.collided);
            by_method[k][1] += usize::from(o.reached);
            by_method[k][2] += o.replans;
            by_method[k][3] += o.failed_replans;
            time[k] += o.time_s;
            waited[k] += o.waited_s;
            clear[k] += o.min_clear_m.min(5.0);
        }
        only_once += usize::from(a.collided && !b.collided);
        only_replan += usize::from(b.collided && !a.collided);
        only_still += usize::from(c.collided && !b.collided);
        only_replan_vs_still += usize::from(b.collided && !c.collided);
        let (_, command, start) = &jobs[*i];
        println!(
            "{i:3} {command:35} from ({:5.1},{:5.1},{:3.1}): once {} {:.1}s | replan {} {:.1}s | still {} {:.1}s",
            start.x,
            start.y,
            start.z,
            if a.collided { "HIT" } else { "ok " },
            a.time_s,
            if b.collided { "HIT" } else { "ok " },
            b.time_s,
            if c.collided { "HIT" } else { "ok " },
            c.time_s,
        );
    }
    println!(
        "== {n} missions, {} people per floor",
        PEOPLE.map(|p| p.to_string()).join("/")
    );
    println!(
        "  {:8} {:>11} {:>9} {:>10} {:>12} {:>16} {:>12}",
        "method",
        "collisions",
        "reached",
        "mean time",
        "mean clear",
        "replans (failed)",
        "mean waited"
    );
    for (k, m) in methods.iter().enumerate() {
        let nn = n.max(1) as f64;
        println!(
            "  {m:8} {:>10.1}% {:>8.0}% {:>9.1}s {:>11.2}m {:>9} ({}) {:>11.1}s",
            100.0 * by_method[k][0] as f64 / nn,
            100.0 * by_method[k][1] as f64 / nn,
            time[k] / nn,
            clear[k] / nn,
            by_method[k][2],
            by_method[k][3],
            waited[k] / nn
        );
    }
    println!(
        "== paired: only once collided {only_once}, only replan {only_replan} (p = {:.4}); only still {only_still}, only replan {only_replan_vs_still} (p = {:.4})",
        mcnemar_p(only_once, only_replan),
        mcnemar_p(only_still, only_replan_vs_still)
    );
}

/// Exact two-sided sign test on discordant pairs.
fn mcnemar_p(b: usize, c: usize) -> f64 {
    let n = b + c;
    if n == 0 {
        return 1.0;
    }
    let mut pmf = 0.5f64.powi(n as i32);
    let mut tail = 0.0;
    for k in 0..=b.min(c) {
        if k > 0 {
            pmf *= (n - k + 1) as f64 / k as f64;
        }
        tail += pmf;
    }
    (2.0 * tail).min(1.0)
}
