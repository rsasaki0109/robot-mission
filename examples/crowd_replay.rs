//! A replay of one mission among people from `mission_crowd`, as a GIF:
//! the robot (a Go2), the people, the plan it is following, and the
//! forecast that plan was made on, over the scanned house seen from above.
//!
//! - Record a mission with `mission_crowd` (`CROWD_TRACE=k`), carried out
//!   three ways: planned once, replanned every second on a fresh forecast,
//!   or replanned with the people standing still (a costmap).
//! - This draws each way as its own GIF, from the same camera and clock,
//!   to put side by side (robot-stack's `gif_montage`).
//!
//! ```bash
//! CROWD_TRACE=11 CROWD_TRACE_OUT=trace.json cargo run --release --example mission_crowd -- \
//!     data/house.ply data/house.json 60 --wander --map-forecast --least-risk
//! cargo run --release --example crowd_replay -- data/house.ply data/house.json \
//!     data/example-robot-data trace.json crowd
//! # crowd_once.gif, crowd_replan.gif, crowd_still.gif
//! ```

use glam::{DMat3, DMat4, DQuat, DVec2, DVec3};
use robot_mission::{Building, Catalog};
use robot_navigation::{Splat, SplatScene};

#[path = "support/urdf.rs"]
mod urdf;

const W: usize = 480;
const H: usize = 300;
const BIAS_M: f64 = 0.03;
const NEAR_CLIP_M: f64 = 0.6;
/// Time between frames (s).
const FRAME_DT_S: f64 = 0.2;
/// Splats above the floor by more than this are cut away (m).
const CUT_M: f64 = 1.5;
/// Held at the end (s).
const HOLD_S: f64 = 2.0;
/// Distance at which it counts as hitting someone (m), as in
/// `mission_crowd`.
const COLLIDE_M: f64 = 0.5;
const STAND_POSE: (f64, f64, f64) = (0.785, -1.44, 0.342);
const PLAN: [f32; 3] = [0.2, 0.95, 1.0];
const FORECAST: [f32; 3] = [1.0, 0.62, 0.15];
const HIT: [f32; 3] = [1.0, 0.22, 0.18];
const OK: [f32; 3] = [0.45, 1.0, 0.45];
const LABEL: [f32; 3] = [1.0, 1.0, 1.0];
const OVERLAY_COLOURS: [[f32; 3]; 4] = [PLAN, FORECAST, HIT, OK];

/// One way of carrying the mission out, as `mission_crowd` recorded it.
#[derive(serde::Deserialize)]
struct Trace {
    method: String,
    command: String,
    hit: Option<(f64, usize)>,
    reached_s: Option<f64>,
    frames: Vec<(f64, [f64; 3], Vec<[f64; 3]>)>,
    plans: Vec<(f64, Vec<[f64; 3]>)>,
    forecasts: Vec<(f64, Vec<PersonWays>)>,
}

/// One person's forecast ways: (probability, points every 0.2 s).
type PersonWays = Vec<(f64, Vec<[f64; 3]>)>;

impl Trace {
    /// The frame at `t` (the last one after the end).
    fn frame(&self, t: f64) -> &(f64, [f64; 3], Vec<[f64; 3]>) {
        let k = self.frames.partition_point(|f| f.0 <= t + 1e-9);
        &self.frames[k.max(1) - 1]
    }

    /// The robot's heading at `t`, over the next and last 0.3 s.
    fn heading(&self, t: f64) -> DVec2 {
        let a = DVec3::from_array(self.frame(t - 0.3).1);
        let b = DVec3::from_array(self.frame(t + 0.3).1);
        (b - a).truncate()
    }

    fn end_s(&self) -> f64 {
        self.frames.last().map_or(0.0, |f| f.0)
    }
}

/// How each method is named on its GIF.
fn title(method: &str) -> &'static str {
    match method {
        "once" => "PLANNED ONCE",
        "replan" => "REPLANNED EVERY 1 S",
        _ => "COSTMAP: PEOPLE STAND STILL",
    }
}

/// Clothes and skin of one pedestrian.
#[derive(Clone, Copy)]
struct Look {
    shirt: [f32; 3],
    trousers: [f32; 3],
    skin: [f32; 3],
    hair: [f32; 3],
    height_m: f64,
}

/// A walking person: a shaded capsule skeleton (head, torso, arms, legs)
/// posed by a simple gait cycle driven by the distance walked.
#[allow(clippy::too_many_arguments)]
fn draw_person(
    cv: &mut Canvas,
    cam: &Camera,
    foot: DVec2,
    heading: DVec2,
    walked_m: f64,
    speed_mps: f64,
    look: Look,
    base_z: f64,
) {
    let s = look.height_m / 1.75;
    let fwd = heading.normalize_or(DVec2::Y).extend(0.0);
    let side = DVec3::new(-fwd.y, fwd.x, 0.0);
    let base = foot.extend(base_z);
    let phase = walked_m / (1.3 * s) * std::f64::consts::TAU;
    let amp = (speed_mps / 1.2).clamp(0.0, 1.0);
    let at = |lat: f64, up: f64| base + side * lat * s + DVec3::Z * up * s;
    let bob = 0.02 * amp * (2.0 * phase).cos();
    let hip_c = at(0.0, 0.95 + bob);
    let neck = at(0.0, 1.47 + bob);
    let limb = |from: DVec3, angle: f64, len: f64| {
        from + (fwd * angle.sin() - DVec3::Z * angle.cos()) * len * s
    };
    let mut parts: Vec<(DVec3, DVec3, f64, [f32; 3])> = Vec::new();
    for (lat, sign) in [(-0.1, 1.0), (0.1, -1.0)] {
        let swing = sign * 0.42 * amp * phase.sin();
        let knee_flex = 0.55 * amp * (sign * phase.cos()).max(0.0);
        let hip = hip_c + side * lat * s;
        let knee = limb(hip, swing, 0.46);
        let ankle = limb(knee, swing - knee_flex, 0.44);
        let toe = ankle + fwd * 0.17 * s - DVec3::Z * 0.03 * s;
        parts.push((hip, knee, 0.075, look.trousers));
        parts.push((knee, ankle, 0.06, look.trousers));
        parts.push((ankle, toe, 0.045, [0.12, 0.1, 0.09]));
    }
    for (lat, sign) in [(-0.2, -1.0), (0.2, 1.0)] {
        let swing = sign * 0.35 * amp * phase.sin();
        let shoulder = neck + side * lat * s - DVec3::Z * 0.05 * s;
        let elbow = limb(shoulder, swing, 0.3);
        let wrist = limb(elbow, swing + 0.35 * amp + 0.1, 0.27);
        parts.push((shoulder, elbow, 0.055, look.shirt));
        parts.push((elbow, wrist, 0.045, look.skin));
    }
    parts.push((hip_c, neck - DVec3::Z * 0.08 * s, 0.17, look.shirt));
    parts.push((
        neck - DVec3::Z * 0.06 * s + side * 0.14 * s,
        neck - DVec3::Z * 0.06 * s - side * 0.14 * s,
        0.08,
        look.shirt,
    ));
    parts.push((neck, neck + DVec3::Z * 0.06 * s, 0.05, look.skin));
    let head = neck + DVec3::Z * 0.17 * s;
    parts.push((head, head, 0.11, look.skin));
    parts.push((
        head + DVec3::Z * 0.03 * s - fwd * 0.03 * s,
        head + DVec3::Z * 0.03 * s - fwd * 0.03 * s,
        0.105,
        look.hair,
    ));
    for (a, b, r, c) in parts {
        cv.capsule(cam, a, b, r * s, c);
    }
}

// ---------------------------------------------------------------- robot

const LOOKS: [Look; 7] = [
    Look {
        shirt: [0.75, 0.2, 0.25],
        trousers: [0.15, 0.15, 0.2],
        skin: [0.85, 0.65, 0.5],
        hair: [0.1, 0.07, 0.05],
        height_m: 1.72,
    },
    Look {
        shirt: [0.25, 0.4, 0.8],
        trousers: [0.2, 0.22, 0.3],
        skin: [0.6, 0.42, 0.3],
        hair: [0.05, 0.04, 0.03],
        height_m: 1.8,
    },
    Look {
        shirt: [0.9, 0.75, 0.25],
        trousers: [0.3, 0.25, 0.2],
        skin: [0.9, 0.72, 0.58],
        hair: [0.45, 0.3, 0.15],
        height_m: 1.65,
    },
    Look {
        shirt: [0.3, 0.65, 0.4],
        trousers: [0.12, 0.12, 0.14],
        skin: [0.8, 0.6, 0.45],
        hair: [0.12, 0.08, 0.05],
        height_m: 1.75,
    },
    Look {
        shirt: [0.6, 0.35, 0.7],
        trousers: [0.18, 0.18, 0.2],
        skin: [0.45, 0.3, 0.2],
        hair: [0.05, 0.04, 0.03],
        height_m: 1.7,
    },
    Look {
        shirt: [0.85, 0.85, 0.85],
        trousers: [0.25, 0.3, 0.45],
        skin: [0.85, 0.65, 0.5],
        hair: [0.6, 0.45, 0.25],
        height_m: 1.78,
    },
    Look {
        shirt: [0.2, 0.2, 0.22],
        trousers: [0.4, 0.32, 0.25],
        skin: [0.7, 0.5, 0.38],
        hair: [0.1, 0.07, 0.05],
        height_m: 1.68,
    },
];

/// The Go2 standing on flat floor at `at`, facing `heading`, trotting.
fn draw_go2(
    cv: &mut Canvas,
    cam: &Camera,
    robot: &urdf::Robot,
    at: DVec3,
    heading: DVec2,
    phase: f64,
    moving: bool,
) {
    let amp = if moving { 1.0 } else { 0.0 };
    let angle = |joint: &str| -> f64 {
        let pair = if joint.starts_with("FL") || joint.starts_with("RR") {
            0.0
        } else {
            std::f64::consts::PI
        };
        let ph = phase + pair;
        if joint.ends_with("thigh_joint") {
            STAND_POSE.0 + amp * 0.22 * ph.sin()
        } else if joint.ends_with("calf_joint") {
            STAND_POSE.1 - amp * 0.35 * ph.cos().max(0.0)
        } else {
            0.0
        }
    };
    let h = heading.normalize_or(DVec2::Y);
    let pose = DMat4::from_translation(at + DVec3::Z * STAND_POSE.2)
        * DMat4::from_quat(DQuat::from_rotation_z(h.y.atan2(h.x)));
    let light = DVec3::new(-0.4, -0.3, 0.85).normalize();
    for t in &robot.triangles(&angle) {
        let w = t.p.map(|p| pose.transform_point3(p));
        let n = (w[1] - w[0]).cross(w[2] - w[0]).normalize_or_zero();
        let lam = n.dot(light).abs() as f32;
        cv.triangle(
            cam,
            w,
            t.colour.map(|v| (v * (0.4 + 0.75 * lam)).min(1.0)),
            1.0,
            false,
        );
    }
}

fn robot_model(root: &str) -> urdf::Robot {
    let root = std::path::Path::new(root);
    urdf::Robot::load(&root.join("robots/go2_description/urdf/go2.urdf"), root).expect("go2 urdf")
}

/// A ring on the floor around `c`.
fn ring(cv: &mut Canvas, cam: &Camera, c: DVec3, r: f64, col: [f32; 3], alpha: f32, width: i64) {
    let n = 32;
    for k in 0..n {
        let a = |k: usize| {
            let th = k as f64 / n as f64 * std::f64::consts::TAU;
            c + DVec3::new(th.cos(), th.sin(), 0.0) * r
        };
        cv.line(cam, a(k), a(k + 1), col, col, alpha, width);
    }
}

/// One frame of `tr` at `t`.
#[allow(clippy::too_many_arguments)]
fn draw_frame(
    tr: &Trace,
    t: f64,
    background: &(Vec<[f32; 3]>, Vec<f64>),
    cam: &Camera,
    robot: &urdf::Robot,
    rooms: &[(String, DVec3)],
    walked: &[f64],
) -> Vec<u8> {
    let mut cv = Canvas::new(background.0.clone(), background.1.clone());
    for (name, c) in rooms {
        if let Some((x, y, _)) = cam.project(*c) {
            let w = 12 * name.len() as i64;
            cv.text(x as i64 - w / 2, y as i64 - 7, name, [0.92, 0.92, 0.95]);
        }
    }
    let (_, at, people) = tr.frame(t);
    let at = DVec3::from_array(*at);
    let lift = DVec3::Z * 0.06;
    // The forecast and the plan it is following now.
    let k = tr.plans.partition_point(|p| p.0 <= t + 1e-9).max(1) - 1;
    let (since, _) = tr.forecasts[k];
    for person in &tr.forecasts[k].1 {
        for (p, way) in person {
            // From now on: its points after `t`.
            let skip = (((t - since) / 0.2).floor().max(0.0)) as usize;
            for w in way.windows(2).skip(skip) {
                cv.line(
                    cam,
                    DVec3::from_array(w[0]) + lift,
                    DVec3::from_array(w[1]) + lift,
                    FORECAST,
                    FORECAST,
                    (0.25 + 0.65 * *p as f32).min(0.9),
                    2,
                );
            }
        }
    }
    let way = &tr.plans[k].1;
    let skip = (((t - tr.plans[k].0) / 0.25).floor().max(0.0)) as usize;
    for w in way.windows(2).skip(skip) {
        cv.line(
            cam,
            DVec3::from_array(w[0]) + lift,
            DVec3::from_array(w[1]) + lift,
            PLAN,
            PLAN,
            0.95,
            3,
        );
    }
    // People, then the robot.
    for (i, p) in people.iter().enumerate() {
        let p = DVec3::from_array(*p);
        if (p.z - at.z).abs() > 1.0 {
            continue;
        }
        let before = DVec3::from_array(tr.frame(t - 0.3).2[i]);
        let after = DVec3::from_array(tr.frame(t + 0.3).2[i]);
        let v = (after - before).truncate() / 0.6;
        let heading = if v.length() > 0.05 { v } else { DVec2::Y };
        draw_person(
            &mut cv,
            cam,
            p.truncate(),
            heading,
            walked[i],
            v.length(),
            LOOKS[i % LOOKS.len()],
            p.z,
        );
    }
    let moving = tr.heading(t).length() > 0.05 && tr.reached_s.is_none_or(|r| t < r);
    let phase = t * 2.0 * std::f64::consts::TAU;
    draw_go2(&mut cv, cam, robot, at, tr.heading(t), phase, moving);
    let hit = tr.hit.filter(|(th, _)| *th <= t + 1e-9);
    if let Some((th, i)) = hit {
        if t - th < 1.5 {
            let p = DVec3::from_array(tr.frame(th).2[i]);
            let c = DVec3::from_array(tr.frame(th).1).lerp(p, 0.5);
            ring(&mut cv, cam, c + lift, COLLIDE_M, HIT, 0.95, 3);
        }
    }
    // Panels.
    cv.panel(0, 0, W as i64, 38);
    cv.text(8, 5, title(&tr.method), LABEL);
    let clock = format!("{:.1}S", t.min(tr.end_s()));
    cv.text(W as i64 - 8 - 12 * clock.len() as i64, 5, &clock, LABEL);
    cv.text(8, 22, &tr.command.to_uppercase(), [0.75, 0.78, 0.85]);
    cv.panel(0, H as i64 - 22, W as i64, 22);
    match (hit, tr.reached_s.filter(|r| *r <= t + 1e-9)) {
        (Some((th, _)), _) => cv.text(8, H as i64 - 18, &format!("HIT SOMEONE AT {th:.1}S"), HIT),
        (None, Some(r)) => cv.text(
            8,
            H as i64 - 18,
            &format!("THERE AT {r:.1}S, NO ONE HIT"),
            OK,
        ),
        (None, None) => {
            cv.text(8, H as i64 - 18, "PLAN", PLAN);
            cv.text(70, H as i64 - 18, "FORECAST", FORECAST);
        }
    }
    cv.bytes()
}

#[allow(clippy::too_many_lines)]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 6 {
        eprintln!(
            "usage: crowd_replay HOUSE.ply HOUSE.json EXAMPLE_ROBOT_DATA TRACE.json OUT_PREFIX"
        );
        std::process::exit(2);
    }
    let scene = SplatScene::from_ply_path(&args[1]).expect("splats");
    let catalog =
        Catalog::from_json(&std::fs::read_to_string(&args[2]).expect("catalog")).expect("json");
    let building = Building::from_catalog(&catalog).expect("building");
    let traces: Vec<Trace> =
        serde_json::from_str(&std::fs::read_to_string(&args[4]).expect("trace"))
            .expect("trace json");
    let robot = robot_model(&args[3]);
    // One camera for all: over where any of them went, from the south and
    // above.
    let pts: Vec<DVec3> = traces
        .iter()
        .flat_map(|tr| tr.frames.iter().map(|f| DVec3::from_array(f.1)))
        .collect();
    let (lo, hi) = pts.iter().fold(
        (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY)),
        |(a, b), p| (a.min(*p), b.max(*p)),
    );
    let centre = (lo + hi) / 2.0;
    let extent = (hi - lo).truncate().length().max(4.0) + 2.0;
    let floor = building.floor_of(centre.z);
    let floor_z = building.floors[floor].z_m;
    // A little north of the middle: the top panel covers the far side.
    let target = (centre.truncate() + DVec2::Y * 0.6).extend(floor_z);
    let eye = target + DVec3::new(0.0, -0.5, 1.0) * extent * 0.62;
    let cam = Camera::look(eye, target, 60.0);
    let shown: Vec<Splat> = scene
        .splats
        .iter()
        .filter(|s| s.mean.z < floor_z + CUT_M)
        .copied()
        .collect();
    let background = render_splats(&shown, &cam);
    let rooms: Vec<(String, DVec3)> = building
        .rooms
        .iter()
        .filter(|r| {
            r.floor == floor && !matches!(r.name.as_str(), "room" | "bathroom" | "stairwell")
        })
        .map(|r| (r.name.to_uppercase(), r.centre().extend(floor_z + 0.05)))
        .collect();
    let end = traces.iter().map(Trace::end_s).fold(0.0, f64::max) + HOLD_S;
    for tr in &traces {
        // How far each person has walked, for their gait.
        let n = tr.frames[0].2.len();
        let mut walked = vec![vec![0.0; n]];
        for w in tr.frames.windows(2) {
            let last = walked.last().expect("walked").clone();
            walked.push(
                (0..n)
                    .map(|i| {
                        last[i]
                            + DVec3::from_array(w[1].2[i])
                                .truncate()
                                .distance(DVec3::from_array(w[0].2[i]).truncate())
                    })
                    .collect(),
            );
        }
        let images: Vec<Vec<u8>> = (0..=(end / FRAME_DT_S).round() as usize)
            .map(|f| {
                let t = f as f64 * FRAME_DT_S;
                let k = tr.frames.partition_point(|fr| fr.0 <= t + 1e-9).max(1) - 1;
                draw_frame(tr, t, &background, &cam, &robot, &rooms, &walked[k])
            })
            .collect();
        let out = format!("{}_{}.gif", args[5], tr.method);
        write_gif(&out, &images);
        println!(
            "{out}: {} frames; hit {:?}, there {:?}",
            images.len(),
            tr.hit,
            tr.reached_s
        );
    }
}

// ---------------------------------------------------------------- render
struct Camera {
    eye: DVec3,
    right: DVec3,
    up: DVec3,
    fwd: DVec3,
    focal: f64,
}

impl Camera {
    fn look(eye: DVec3, target: DVec3, fov_deg: f64) -> Self {
        let fwd = (target - eye).normalize();
        let right = fwd.cross(DVec3::Z).normalize();
        let up = right.cross(fwd);
        Self {
            eye,
            right,
            up,
            fwd,
            focal: (H as f64 / 2.0) / (fov_deg.to_radians() / 2.0).tan(),
        }
    }

    fn project(&self, p: DVec3) -> Option<(f64, f64, f64)> {
        let d = p - self.eye;
        let z = d.dot(self.fwd);
        (z > 0.1).then(|| {
            (
                W as f64 / 2.0 + self.focal * d.dot(self.right) / z,
                H as f64 / 2.0 - self.focal * d.dot(self.up) / z,
                z,
            )
        })
    }
}

struct Canvas {
    rgb: Vec<[f32; 3]>,
    depth: Vec<f64>,
}

impl Canvas {
    fn triangle(&mut self, cam: &Camera, p: [DVec3; 3], c: [f32; 3], alpha: f32, contours: bool) {
        let (Some(a), Some(b), Some(d)) = (cam.project(p[0]), cam.project(p[1]), cam.project(p[2]))
        else {
            return;
        };
        let (x0, x1) = (
            a.0.min(b.0).min(d.0).floor().max(0.0) as i64,
            a.0.max(b.0).max(d.0).ceil().min(W as f64 - 1.0) as i64,
        );
        let (y0, y1) = (
            a.1.min(b.1).min(d.1).floor().max(0.0) as i64,
            a.1.max(b.1).max(d.1).ceil().min(H as f64 - 1.0) as i64,
        );
        let area = (b.0 - a.0) * (d.1 - a.1) - (b.1 - a.1) * (d.0 - a.0);
        if area.abs() < 1e-9 {
            return;
        }
        for y in y0..=y1 {
            for x in x0..=x1 {
                let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                let w0 = ((b.0 - px) * (d.1 - py) - (b.1 - py) * (d.0 - px)) / area;
                let w1 = ((d.0 - px) * (a.1 - py) - (d.1 - py) * (a.0 - px)) / area;
                let w2 = 1.0 - w0 - w1;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let zw = w0 * p[0].z + w1 * p[1].z + w2 * p[2].z;
                let contour = (zw / 10.0).rem_euclid(1.0);
                let c = if contours && contour < 0.07 {
                    c.map(|v| v * 0.72)
                } else {
                    c
                };
                let z = w0 * a.2 + w1 * b.2 + w2 * d.2;
                self.blend(x, y, z - BIAS_M, c, alpha, alpha >= 1.0);
            }
        }
    }

    fn new(rgb: Vec<[f32; 3]>, depth: Vec<f64>) -> Self {
        Self { rgb, depth }
    }

    fn blend(&mut self, x: i64, y: i64, z: f64, c: [f32; 3], a: f32, write_depth: bool) {
        if x < 0 || y < 0 || x >= W as i64 || y >= H as i64 {
            return;
        }
        let i = y as usize * W + x as usize;
        if z > self.depth[i] {
            return;
        }
        for k in 0..3 {
            self.rgb[i][k] = self.rgb[i][k] * (1.0 - a) + c[k] * a;
        }
        if write_depth {
            self.depth[i] = z;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn line(
        &mut self,
        cam: &Camera,
        a: DVec3,
        b: DVec3,
        ca: [f32; 3],
        cb: [f32; 3],
        alpha: f32,
        width: i64,
    ) {
        let (Some(p), Some(q)) = (cam.project(a), cam.project(b)) else {
            return;
        };
        let n = ((q.0 - p.0).abs().max((q.1 - p.1).abs()).ceil() as usize).max(1);
        for k in 0..=n {
            let u = k as f64 / n as f64;
            let (x, y, z) = (
                p.0 + (q.0 - p.0) * u,
                p.1 + (q.1 - p.1) * u,
                p.2 + (q.2 - p.2) * u,
            );
            let c = mix(ca, cb, u as f32);
            for dy in 0..width {
                for dx in 0..width {
                    self.blend(
                        x as i64 + dx - width / 2,
                        y as i64 + dy - width / 2,
                        z - BIAS_M,
                        c,
                        alpha,
                        false,
                    );
                }
            }
        }
    }

    /// An opaque, lit sphere with per-pixel depth (for bodies).
    fn solid_ball(&mut self, cam: &Camera, centre: DVec3, radius_m: f64, c: [f32; 3]) {
        let Some((x, y, z)) = cam.project(centre) else {
            return;
        };
        let r = cam.focal * radius_m / z;
        if r < 0.5 {
            return;
        }
        let light = DVec3::new(-0.35, 0.55, 0.75).normalize();
        let ri = r.ceil() as i64;
        for dy in -ri..=ri {
            for dx in -ri..=ri {
                let (nx, ny) = (dx as f64 / r, -(dy as f64) / r);
                let d2 = nx * nx + ny * ny;
                if d2 > 1.0 {
                    continue;
                }
                let nz = (1.0 - d2).sqrt();
                let lam = (nx * light.x + ny * light.y + nz * light.z).max(0.0) as f32;
                let col = c.map(|v| (v * (0.38 + 0.72 * lam)).min(1.0));
                self.blend(
                    x as i64 + dx,
                    y as i64 + dy,
                    z - radius_m * nz,
                    col,
                    1.0,
                    true,
                );
            }
        }
    }

    /// A capsule from `a` to `b` as overlapping solid spheres.
    fn capsule(&mut self, cam: &Camera, a: DVec3, b: DVec3, radius_m: f64, c: [f32; 3]) {
        let n = ((a.distance(b) / (0.4 * radius_m)).ceil() as usize).max(1);
        for k in 0..=n {
            self.solid_ball(cam, a.lerp(b, k as f64 / n as f64), radius_m, c);
        }
    }

    fn panel(&mut self, x: i64, y: i64, w: i64, h: i64) {
        for yy in y..y + h {
            for xx in x..x + w {
                self.blend(xx, yy, 0.0, [0.03, 0.04, 0.07], 0.62, false);
            }
        }
    }

    /// 5x7 bitmap text at 2x scale (upper case, digits, a little punctuation).
    fn text(&mut self, x: i64, y: i64, s: &str, c: [f32; 3]) {
        for (i, ch) in s.chars().enumerate() {
            let rows = glyph(ch.to_ascii_uppercase());
            for (r, bits) in rows.iter().enumerate() {
                for col in 0..5 {
                    if bits >> (4 - col) & 1 == 1 {
                        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                            let (px, py) =
                                (x + 12 * i as i64 + 2 * col + dx, y + 2 * r as i64 + dy);
                            self.blend(px, py, 0.0, c, 1.0, false);
                        }
                    }
                }
            }
        }
    }

    fn bytes(&self) -> Vec<u8> {
        self.rgb
            .iter()
            .flat_map(|c| c.map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8))
            .collect()
    }
}

fn mix(a: [f32; 3], b: [f32; 3], u: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * u,
        a[1] + (b[1] - a[1]) * u,
        a[2] + (b[2] - a[2]) * u,
    ]
}

/// Front-to-back alpha compositing of the splats (EWA projection), split
/// into horizontal bands across threads. Returns colour and, per pixel, the
/// camera depth at which accumulated opacity first passes 0.5 (for
/// occluding the overlays).
fn render_splats(splats: &[Splat], cam: &Camera) -> (Vec<[f32; 3]>, Vec<f64>) {
    struct Proj {
        u: f64,
        v: f64,
        z: f64,
        inv: [f64; 3],
        r: f64,
        o: f64,
        c: [f32; 3],
    }
    let rot = DMat3::from_cols(cam.right, cam.up, cam.fwd).transpose();
    let f = cam.focal;
    let mut proj: Vec<Proj> = splats
        .iter()
        .filter_map(|s| {
            let p = rot * (s.mean - cam.eye);
            // Splats right in front of the lens are floaters: the capture
            // never saw that space from up close.
            if p.z < NEAR_CLIP_M {
                return None;
            }
            let u = W as f64 / 2.0 + f * p.x / p.z;
            let v = H as f64 / 2.0 - f * p.y / p.z;
            let j = DMat3::from_cols(
                DVec3::new(f / p.z, 0.0, 0.0),
                DVec3::new(0.0, -f / p.z, 0.0),
                DVec3::new(-f * p.x / (p.z * p.z), f * p.y / (p.z * p.z), 0.0),
            );
            let t = j * rot;
            let c = t * s.covariance() * t.transpose();
            let (a, b, d) = (c.x_axis.x + 0.3, c.y_axis.x, c.y_axis.y + 0.3);
            let det = a * d - b * b;
            if det <= 0.0 {
                return None;
            }
            let mid = 0.5 * (a + d);
            let lam = mid + (mid * mid - det).max(0.1).sqrt();
            let r = (3.0 * lam.sqrt()).ceil().min(160.0);
            if u + r < 0.0 || u - r >= W as f64 || v + r < 0.0 || v - r >= H as f64 {
                return None;
            }
            Some(Proj {
                u,
                v,
                z: p.z,
                inv: [d / det, -b / det, a / det],
                r,
                o: s.opacity,
                c: s.colour,
            })
        })
        .collect();
    proj.sort_by(|a, b| a.z.total_cmp(&b.z));
    let mut rgb = vec![[0.0f32; 3]; W * H];
    let mut depth = vec![f64::INFINITY; W * H];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let band = H.div_ceil(threads);
    std::thread::scope(|scope| {
        for (k, (rgb, depth)) in rgb
            .chunks_mut(band * W)
            .zip(depth.chunks_mut(band * W))
            .enumerate()
        {
            let proj = &proj;
            scope.spawn(move || {
                let (y_lo, y_hi) = (k * band, ((k + 1) * band).min(H));
                let mut trans = vec![1.0f64; (y_hi - y_lo) * W];
                for p in proj {
                    let y0 = ((p.v - p.r).floor().max(y_lo as f64)) as usize;
                    let y1 = ((p.v + p.r).ceil().min(y_hi as f64 - 1.0)) as i64;
                    if (y1 as f64) < y0 as f64 {
                        continue;
                    }
                    let x0 = (p.u - p.r).floor().max(0.0) as usize;
                    let x1 = (p.u + p.r).ceil().min(W as f64 - 1.0) as usize;
                    for y in y0..=y1 as usize {
                        let dy = y as f64 + 0.5 - p.v;
                        for x in x0..=x1 {
                            let i = (y - y_lo) * W + x;
                            if trans[i] < 1e-3 {
                                continue;
                            }
                            let dx = x as f64 + 0.5 - p.u;
                            let power = -0.5
                                * (p.inv[0] * dx * dx
                                    + 2.0 * p.inv[1] * dx * dy
                                    + p.inv[2] * dy * dy);
                            if power > 0.0 {
                                continue;
                            }
                            let alpha = (p.o * power.exp()).min(0.99);
                            if alpha < 1.0 / 255.0 {
                                continue;
                            }
                            let w = (trans[i] * alpha) as f32;
                            for ch in 0..3 {
                                rgb[i][ch] += w * p.c[ch];
                            }
                            trans[i] *= 1.0 - alpha;
                            if trans[i] < 0.5 && depth[i].is_infinite() {
                                depth[i] = p.z;
                            }
                        }
                    }
                }
                for (c, t) in rgb.iter_mut().zip(&trans) {
                    let t = *t as f32;
                    for (ch, sky) in c.iter_mut().zip([0.12f32, 0.12, 0.13]) {
                        *ch += t * sky;
                    }
                }
            });
        }
    });
    (rgb, depth)
}
fn write_gif(path: &str, images: &[Vec<u8>]) {
    let mut sample: Vec<u8> = images
        .iter()
        .flat_map(|img| {
            img.chunks(3)
                .step_by(53)
                .flat_map(|c| [c[0], c[1], c[2], 255])
        })
        .collect();
    // The overlay colours are a few pixels among many; make sure the
    // palette keeps them.
    for c in OVERLAY_COLOURS {
        let px = c.map(|v| (v * 255.0) as u8);
        for _ in 0..4000 {
            sample.extend([px[0], px[1], px[2], 255]);
        }
    }
    let quant = color_quant::NeuQuant::new(10, 256, &sample);
    let palette = quant.color_map_rgb();
    let mut lut = vec![u16::MAX; 1 << 18];
    let file = std::fs::File::create(path).expect("gif file");
    let mut enc = gif::Encoder::new(std::io::BufWriter::new(file), W as u16, H as u16, &palette)
        .expect("gif");
    enc.set_repeat(gif::Repeat::Infinite).expect("repeat");
    for img in images {
        let indices: Vec<u8> = img
            .chunks(3)
            .map(|c| {
                let key = (usize::from(c[0] >> 2) << 12)
                    | (usize::from(c[1] >> 2) << 6)
                    | usize::from(c[2] >> 2);
                if lut[key] == u16::MAX {
                    lut[key] = quant.index_of(&[c[0], c[1], c[2], 255]) as u16;
                }
                lut[key] as u8
            })
            .collect();
        let mut frame = gif::Frame::from_indexed_pixels(W as u16, H as u16, indices, None);
        frame.delay = 20;
        enc.write_frame(&frame).expect("frame");
    }
}

fn glyph(c: char) -> [u8; 7] {
    match c {
        'A' => [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'B' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
        'C' => [
            0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110,
        ],
        'D' => [
            0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110,
        ],
        'E' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
        'F' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'G' => [
            0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111,
        ],
        'H' => [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'I' => [
            0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        'J' => [
            0b00111, 0b00010, 0b00010, 0b00010, 0b00010, 0b10010, 0b01100,
        ],
        'K' => [
            0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
        ],
        'L' => [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
        'M' => [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
        'N' => [
            0b10001, 0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001,
        ],
        'O' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'P' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'Q' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101,
        ],
        'R' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
        'S' => [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        'T' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'U' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'V' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
        'W' => [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010,
        ],
        'X' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
        'Y' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'Z' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111,
        ],
        '0' => [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111,
        ],
        '3' => [
            0b11111, 0b00010, 0b00100, 0b00010, 0b00001, 0b10001, 0b01110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
        '6' => [
            0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100,
        ],
        '.' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100,
        ],
        '+' => [
            0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000,
        ],
        '-' => [
            0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000,
        ],
        ':' => [
            0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000,
        ],
        '/' => [
            0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000,
        ],
        '=' => [
            0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000,
        ],
        '*' => [
            0b00000, 0b00100, 0b10101, 0b01110, 0b10101, 0b00100, 0b00000,
        ],
        ',' => [
            0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b00100, 0b01000,
        ],
        '(' => [
            0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010,
        ],
        ')' => [
            0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000,
        ],
        _ => [0; 7],
    }
}
