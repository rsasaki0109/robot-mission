//! "Go to the bedroom upstairs", today: a person is coming down the stairs,
//! and the bedroom door, open in the scan, is shut.
//!
//! - **Place:** HM3D example scene 00861-GLAQ4DNUx5U (public), split by
//!   its semantics with the doors cut out as quasi-static objects
//!   (`hm3d_semantics.py --also door`).
//! - **People:** a person comes down the stairs as the robot reaches them.
//!   The mission's legs are planned in space and time around the person's
//!   forecast (`RouteForecaster` along their way down), on the walkable
//!   surface near the spatial path: the robot waits at the foot.
//! - **Door:** the scan has the bedroom door open, folded against the
//!   wall. [`Mission::door_closing`] finds how it closes (of the four ways
//!   its leaf can swing shut, the one that cuts the bedroom off), and today
//!   it is shut: its splats are turned about the hinge. The robot sees it
//!   when it gets near, and [`MissionPlan::open_doors`] adds a stop:
//!   a 6-DoF arm on the Go2's back (robot-manipulation's `SerialChain`,
//!   about a Unitree Z1's size) reaches the handle by inverse kinematics,
//!   pushes it round with the leaf and folds back; then the robot walks in.
//!   A costmap navigator takes a shut door for a wall, and the bedroom has
//!   no other way in.
//!
//! ```bash
//! # in robot-navigation (see examples/upstairs.rs for the scan):
//! python3 scripts/splat/hm3d_semantics.py \
//!     data/hm3d/00861-GLAQ4DNUx5U/GLAQ4DNUx5U.semantic.glb \
//!     data/hm3d/00861-GLAQ4DNUx5U/GLAQ4DNUx5U.semantic.txt data/house.ply \
//!     data/house_static_d.ply data/house_objects_d.ply data/house_d.json \
//!     --lift 1.62 --also door
//! # here:
//! cargo run --release --example door_upstairs -- data/house_static_d.ply \
//!     data/house_objects_d.ply data/house_d.json data/example-robot-data \
//!     door_upstairs.gif
//! ```

use glam::{DAffine3, DMat3, DMat4, DQuat, DVec2, DVec3};
use robot_foresight::{AgentTrack, ForecastSet, Forecaster, TimedState};
use robot_manipulation::{DhParams, Joint, JointKind, JointPlacement, SerialChain};
use robot_mission::{floor_name, Building, Catalog, Door, Mission, MissionPlan, SurfaceParams};
use robot_navigation::{HeightField, RouteForecaster, Splat, SplatScene, TerrainVehicle};

#[path = "support/urdf.rs"]
mod urdf;

const W: usize = 480;
const H: usize = 270;
const BIAS_M: f64 = 0.03;
const NEAR_CLIP_M: f64 = 0.6;
const FRAME_DT_S: f64 = 0.5;

const ORIGIN: DVec2 = DVec2::new(-12.2, -9.6);
const NX: usize = 296;
const NY: usize = 224;
const START: DVec3 = DVec3::new(-8.8, -6.6, 0.0);
const COMMAND: &str = "go to the bedroom upstairs";
/// The bedroom door (scan object id).
const DOOR_ID: u64 = 463;
/// Seconds the arm takes: reach, push round, fold back.
const REACH_S: f64 = 2.0;
const PUSH_S: f64 = 4.0;
const FOLD_S: f64 = 1.5;
/// The robot sees the door within this range (m).
const SIGHT_M: f64 = 3.0;
/// The view across the bedroom doorway while the door is opened.
const DOOR_EYE: DVec3 = DVec3::new(-6.5, -3.2, 4.4);
const DOOR_AT: DVec3 = DVec3::new(-8.1, -4.4, 3.1);
/// Head room shown above the floor the robot is on (m).
const CUT_M: f64 = 1.5;

/// Go2 joint angles (thigh, calf) and base height, SRDF `standing`.
const STAND_POSE: (f64, f64, f64) = (0.785, -1.44, 0.342);
/// The arm folded back over the body.
const STOW: [f64; 6] = [0.0, 2.9, -2.7, 0.0, 0.0, 0.0];

const LEG_COLOURS: [[f32; 3]; 3] = [[0.2, 0.95, 1.0], [1.0, 0.8, 0.15], [0.6, 1.0, 0.4]];
const LABEL: [f32; 3] = [1.0, 1.0, 1.0];
const RED: [f32; 3] = [1.0, 0.25, 0.2];
const DOOR_COLOUR: [f32; 3] = [0.85, 0.55, 0.1];

/// A person's way down the stairs and into the living room:
/// `(t s, x m, y m)`.
const PERSON: &[(f64, f64, f64)] = &[
    (-3.0, -3.9, -4.3),
    (0.0, -5.2, -4.35),
    (1.5, -5.95, -4.55),
    (2.3, -6.15, -4.9),
    (10.5, -6.2, -7.95),
    (12.0, -6.9, -8.2),
    (16.0, -9.6, -7.6),
    (60.0, -9.7, -7.5),
];

fn person_at(t: f64) -> DVec2 {
    let w = PERSON
        .windows(2)
        .find(|w| t <= w[1].0)
        .unwrap_or(&PERSON[PERSON.len() - 2..]);
    let u = ((t - w[0].0) / (w[1].0 - w[0].0)).clamp(0.0, 1.0);
    DVec2::new(w[0].1, w[0].2).lerp(DVec2::new(w[1].1, w[1].2), u)
}

/// A Z1-sized 6-DoF arm (0.7 m reach) on the Go2's back.
fn arm(base: DAffine3) -> SerialChain {
    let pi2 = std::f64::consts::FRAC_PI_2;
    let j = |a_m, alpha_rad, d_m| Joint {
        name: String::new(),
        kind: JointKind::Revolute,
        placement: JointPlacement::Dh(DhParams {
            a_m,
            alpha_rad,
            d_m,
            theta_offset_rad: 0.0,
        }),
        lower: -3.1,
        upper: 3.1,
        max_velocity: 2.0,
    };
    SerialChain {
        base,
        joints: vec![
            j(0.0, pi2, 0.10),
            j(0.35, 0.0, 0.0),
            j(0.25, 0.0, 0.0),
            j(0.0, pi2, 0.06),
            j(0.0, -pi2, 0.06),
            j(0.0, 0.0, 0.05),
        ],
        tool: DAffine3::IDENTITY,
        link_radius_m: 0.03,
        capsules: Vec::new(),
        self_collision_pairs: Vec::new(),
        hulls: Vec::new(),
    }
}

#[derive(serde::Deserialize)]
struct ObjectFile {
    objects: Vec<ObjectEntry>,
}

#[derive(serde::Deserialize)]
struct ObjectEntry {
    id: u64,
    splats: [usize; 2],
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

const LOOKS: [Look; 6] = [
    Look {
        shirt: [0.75, 0.18, 0.15],
        trousers: [0.15, 0.18, 0.3],
        skin: [0.87, 0.68, 0.55],
        hair: [0.2, 0.13, 0.08],
        height_m: 1.78,
    },
    Look {
        shirt: [0.92, 0.85, 0.75],
        trousers: [0.25, 0.25, 0.28],
        skin: [0.62, 0.43, 0.3],
        hair: [0.08, 0.06, 0.05],
        height_m: 1.70,
    },
    Look {
        shirt: [0.2, 0.45, 0.7],
        trousers: [0.55, 0.5, 0.42],
        skin: [0.92, 0.75, 0.63],
        hair: [0.75, 0.6, 0.35],
        height_m: 1.65,
    },
    Look {
        shirt: [0.2, 0.55, 0.35],
        trousers: [0.12, 0.12, 0.14],
        skin: [0.8, 0.6, 0.45],
        hair: [0.12, 0.08, 0.05],
        height_m: 1.82,
    },
    Look {
        shirt: [0.95, 0.65, 0.2],
        trousers: [0.3, 0.35, 0.5],
        skin: [0.45, 0.3, 0.2],
        hair: [0.05, 0.04, 0.04],
        height_m: 1.74,
    },
    Look {
        shirt: [0.55, 0.3, 0.6],
        trousers: [0.35, 0.3, 0.25],
        skin: [0.9, 0.72, 0.6],
        hair: [0.45, 0.25, 0.12],
        height_m: 1.62,
    },
];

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

fn ground(field: &HeightField, p: DVec2, near: f64) -> f64 {
    field.height_at(p).unwrap_or(near).min(near + 1.0)
}

/// The Go2's base pose on the ground: position and yaw, pitched with it.
fn go2_pose(field: &HeightField, at: DVec2, heading: DVec2) -> DMat4 {
    let h = heading.normalize_or(DVec2::Y);
    let here = field.height_at(at).unwrap_or(0.0);
    let (front, back) = (
        ground(field, at + h * 0.25, here),
        ground(field, at - h * 0.25, here),
    );
    let pitch = (front - back).atan2(0.5);
    let z = 0.5 * (front + back) + STAND_POSE.2 * pitch.cos();
    DMat4::from_translation(at.extend(z))
        * DMat4::from_quat(DQuat::from_rotation_z(h.y.atan2(h.x)) * DQuat::from_rotation_y(-pitch))
}

/// The arm's base: on top of the trunk, a little forward, facing ahead.
fn arm_base(pose: DMat4) -> DAffine3 {
    DAffine3::from_mat4(pose * DMat4::from_translation(DVec3::new(0.12, 0.0, 0.09)))
}

#[allow(clippy::too_many_arguments)]
fn draw_go2(
    cv: &mut Canvas,
    cam: &Camera,
    robot: &urdf::Robot,
    pose: DMat4,
    phase: f64,
    moving: bool,
    q_arm: &[f64],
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
    // The arm, link by link.
    let frames = arm(arm_base(pose)).frames(q_arm);
    for (i, w) in frames.windows(2).enumerate() {
        let r = if i < 3 { 0.035 } else { 0.028 };
        cv.capsule(
            cam,
            w[0].translation,
            w[1].translation,
            r,
            [0.18, 0.18, 0.2],
        );
    }
    if let Some(tip) = frames.last() {
        cv.solid_ball(cam, tip.translation, 0.035, [0.85, 0.55, 0.1]);
    }
}

// ---------------------------------------------------------------- door

/// How far open the door is at `t` (0 shut, 1 as scanned), and the arm's
/// joints.
fn door_and_arm(
    plan: &MissionPlan,
    door: &Door,
    floor_z: f64,
    pose: DMat4,
    t: f64,
) -> (f64, Vec<f64>) {
    let Some(o) = plan.openings.iter().find(|o| o.door == door.id) else {
        return (0.0, STOW.to_vec());
    };
    let tau = t - o.start_s;
    if tau <= 0.0 {
        return (0.0, STOW.to_vec());
    }
    let chain = arm(arm_base(pose));
    let handle = |open: f64| door.handle(open, floor_z, 0.9);
    let (grab, _) = chain
        .solve_position_ik(handle(0.0), &[0.0, 0.8, -1.4, 0.6, 0.0, 0.0], 300)
        .expect("ik");
    // Follow the handle round while it is in reach; then the leaf swings
    // on by itself.
    let follow = |open: f64| {
        let mut q = grab.clone();
        let mut last = grab.clone();
        for k in 1..=12 {
            let f = open * f64::from(k) / 12.0;
            let (qk, err) = chain.solve_position_ik(handle(f), &q, 60).expect("ik");
            if err > 0.03 {
                break;
            }
            q = qk;
            last = q.clone();
        }
        last
    };
    let lerp = |a: &[f64], b: &[f64], u: f64| -> Vec<f64> {
        a.iter().zip(b).map(|(x, y)| x + (y - x) * u).collect()
    };
    if tau < REACH_S {
        let u = tau / REACH_S;
        (0.0, lerp(&STOW, &grab, u * u * (3.0 - 2.0 * u)))
    } else if tau < REACH_S + PUSH_S {
        let open = (tau - REACH_S) / PUSH_S;
        (open, follow(open))
    } else {
        let u = ((tau - REACH_S - PUSH_S) / FOLD_S).min(1.0);
        (1.0, lerp(&follow(1.0), &STOW, u * u * (3.0 - 2.0 * u)))
    }
}

// ---------------------------------------------------------------- frames

/// A camera following the robot, from behind and above; at the door, a
/// view across the doorway, blended in and out over 1.5 s.
fn camera(plan: &MissionPlan, t: f64) -> Camera {
    if let (Ok(e), Ok(a)) = (std::env::var("SPLAT_EYE"), std::env::var("SPLAT_AT")) {
        let v = |s: &str| {
            let p: Vec<f64> = s.split(',').filter_map(|x| x.parse().ok()).collect();
            DVec3::new(p[0], p[1], p[2])
        };
        return Camera::look(v(&e), v(&a), 62.0);
    }
    let at = |t: f64| plan.position_at(t).map_or(DVec3::ZERO, |p| p.0);
    let centre = (0..=8).map(|k| at(t + 0.25 * f64::from(k))).sum::<DVec3>() / 9.0;
    let dir = (at(t + 3.0) - at((t - 1.0).max(0.0)))
        .truncate()
        .try_normalize()
        .unwrap_or(DVec2::NEG_Y);
    let (mut eye, mut target) = (
        centre - (dir * 3.1).extend(0.0) + DVec3::Z * 3.6,
        centre + (dir * 0.2).extend(0.0),
    );
    if let Some(o) = plan.openings.first() {
        let w = (((t - (o.start_s - 2.5)) / 1.5).min(((o.end_s + 1.5) - t) / 1.5)).clamp(0.0, 1.0);
        let w = w * w * (3.0 - 2.0 * w);
        eye = eye.lerp(DOOR_EYE, w);
        target = target.lerp(DOOR_AT, w);
    }
    Camera::look(eye, target, 62.0)
}

/// A line drawn over everything (the door leaf is the colour of the walls).
fn overlay_line(cv: &mut Canvas, cam: &Camera, a: DVec3, b: DVec3, c: [f32; 3]) {
    let (Some(p), Some(q)) = (cam.project(a), cam.project(b)) else {
        return;
    };
    let n = (q.0 - p.0).abs().max((q.1 - p.1).abs()).ceil().max(1.0) as usize;
    for k in 0..=n {
        let u = k as f64 / n as f64;
        let (x, y) = (p.0 + (q.0 - p.0) * u, p.1 + (q.1 - p.1) * u);
        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            cv.blend(x as i64 + dx, y as i64 + dy, 0.0, c, 0.9, false);
        }
    }
}

/// Steps of the mission in order, with when each starts and ends and its
/// colour: legs, and door openings within them.
fn steps(plan: &MissionPlan) -> Vec<(String, f64, f64, [f32; 3])> {
    let mut out = Vec::new();
    for (i, l) in plan.legs.iter().enumerate() {
        let c = LEG_COLOURS[i % LEG_COLOURS.len()];
        let start = l.path.times_s[0];
        let end = *l.path.times_s.last().expect("leg");
        let words = l
            .description
            .to_ascii_uppercase()
            .replace("THE ", "")
            .replace(" ON FIRST FLOOR", "")
            .replace(" ON GROUND FLOOR", "");
        match plan.openings.iter().find(|o| o.leg == i) {
            Some(o) => {
                out.push(("TO THE DOOR".into(), start, o.start_s, c));
                out.push((
                    "OPEN THE DOOR WITH THE ARM".into(),
                    o.start_s,
                    o.end_s,
                    DOOR_COLOUR,
                ));
                out.push((words, o.end_s, end, c));
            }
            None => out.push((words, start, end, c)),
        }
    }
    out
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn draw_frame(
    scene: &[Splat],
    leaf: &[Splat],
    robot: &urdf::Robot,
    mission: &Mission,
    plan: &MissionPlan,
    door: &Door,
    t: f64,
) -> Vec<u8> {
    let cam = camera(plan, t);
    let (at, leg) = plan.position_at(t).expect("plan");
    let b = &mission.building;
    let here = b.floor_of(at.z);
    let floor_z = b.floors[here].z_m;
    let field = &mission.levels[plan.legs[leg].floor].field;
    let ahead = plan.position_at(t + 0.3).map_or(at, |p| p.0);
    let behind = plan.position_at((t - 0.3).max(0.0)).map_or(at, |p| p.0);
    let moving = ahead.truncate().distance(behind.truncate()) > 0.02;
    let heading = {
        // Hold the last heading while standing.
        let mut h = (ahead - behind).truncate();
        let mut k = 1.0;
        while h.length() < 0.02 && k < 30.0 {
            h = (plan.position_at(t + 0.3 * k).map_or(at, |p| p.0) - at).truncate();
            k += 1.0;
        }
        h
    };
    let pose = go2_pose(field, at.truncate(), heading);
    let door_z = b.floors[door.floor].z_m;
    let (open, q_arm) = door_and_arm(plan, door, door_z, pose, t);
    // Cut away everything above the robot's head room.
    let cut = at.z.max(floor_z) + CUT_M;
    let mut shown: Vec<Splat> = scene.iter().filter(|s| s.mean.z < cut).copied().collect();
    shown.extend(
        leaf.iter()
            .map(|s| door.move_splat(s, open))
            .filter(|s| s.mean.z < cut),
    );
    let (rgb, depth) = render_splats(&shown, &cam);
    let mut cv = Canvas::new(rgb, depth);
    for r in b.rooms.iter().filter(|r| {
        r.floor == here && !matches!(r.name.as_str(), "room" | "bathroom" | "stairwell")
    }) {
        let c = r.centre().extend(floor_z + 0.05);
        if let Some((x, y, _)) = cam.project(c) {
            let name = r.name.to_ascii_uppercase();
            cv.text(x as i64 - 6 * name.len() as i64, y as i64 - 7, &name, LABEL);
        }
    }
    for (i, l) in plan.legs.iter().enumerate() {
        let c = LEG_COLOURS[i % LEG_COLOURS.len()];
        for (p, ts) in l.path.points.windows(2).zip(l.path.times_s.windows(2)) {
            if p[0].z > cut - 0.3 || p[0].truncate().distance(p[1].truncate()) < 1e-6 {
                continue;
            }
            let alpha = if ts[1] <= t { 0.45 } else { 0.95 };
            cv.line(
                &cam,
                p[0] + DVec3::Z * 0.04,
                p[1] + DVec3::Z * 0.04,
                c,
                c,
                alpha,
                3,
            );
        }
    }
    // The door's state, once the robot can see it.
    let (a, d) = door.doorway();
    let seen = here == door.floor && at.truncate().distance(0.5 * (a + d)) < SIGHT_M;
    if here == door.floor && open < 1.0 {
        let c = if seen { RED } else { [0.7, 0.7, 0.7] };
        let z = door_z + 0.05;
        cv.line(
            &cam,
            a.extend(z),
            d.extend(z),
            c,
            c,
            if seen { 0.95 } else { 0.4 },
            3,
        );
    }
    if here == door.floor && seen {
        // The leaf, outlined, where it is now.
        let tip = door.hinge + door.leaf_dir(open) * door.width_m;
        for hz in [0.05, 0.9, 1.4] {
            let z = door_z + hz;
            overlay_line(
                &mut cv,
                &cam,
                door.hinge.extend(z),
                tip.extend(z),
                DOOR_COLOUR,
            );
        }
        overlay_line(
            &mut cv,
            &cam,
            tip.extend(door_z + 0.05),
            tip.extend(door_z + 1.4),
            DOOR_COLOUR,
        );
        overlay_line(
            &mut cv,
            &cam,
            door.hinge.extend(door_z + 0.05),
            door.hinge.extend(door_z + 1.4),
            DOOR_COLOUR,
        );
    }
    // The person.
    let p = person_at(t);
    let pz = if t < 2.3 {
        b.floors[1].z_m
    } else {
        mission.levels[0].field.height_at(p).unwrap_or(0.0)
    };
    let pv = (person_at(t + 0.2) - person_at((t - 0.2).max(0.0))) / 0.4;
    let walked: f64 = (0..(t / 0.1) as usize)
        .map(|j| person_at(0.1 * j as f64).distance(person_at(0.1 * (j + 1) as f64)))
        .sum();
    draw_person(
        &mut cv,
        &cam,
        p,
        if pv.length() > 1e-3 { pv } else { DVec2::NEG_X },
        walked,
        pv.length(),
        LOOKS[3],
        pz,
    );
    draw_go2(
        &mut cv,
        &cam,
        robot,
        pose,
        t * 0.7 / 0.32 * std::f64::consts::TAU,
        moving,
        &q_arm,
    );
    // Panel: the command, the clock, and the step under way.
    let steps = steps(plan);
    cv.panel(6, 6, 468, 50);
    cv.text(14, 12, &COMMAND.to_ascii_uppercase(), [1.0; 3]);
    let clock = format!("{t:4.1}S");
    cv.text(
        W as i64 - 14 - 12 * clock.len() as i64,
        12,
        &clock,
        [1.0; 3],
    );
    let now = steps
        .iter()
        .position(|s| t < s.2)
        .unwrap_or(steps.len() - 1);
    let (words, _, _, c) = &steps[now];
    for dy in 3..11 {
        for dx in 0..18 {
            cv.blend(16 + dx, 33 + dy, 0.0, *c, 1.0, false);
        }
    }
    cv.text(
        42,
        33,
        &format!("{}/{} {words}", now + 1, steps.len()),
        [0.95; 3],
    );
    // Status.
    let near_person = p.distance(at.truncate()) < 3.0 && (pz - at.z).abs() < 2.0;
    let status = if t >= plan.end_s() {
        format!("THERE: {}", plan.target.description.to_ascii_uppercase())
    } else if plan.openings.iter().any(|o| t >= o.start_s && t < o.end_s) {
        "DOOR SHUT TODAY (OPEN IN THE SCAN)".into()
    } else if seen && open < 1.0 {
        "DOOR SHUT: A COSTMAP SEES A WALL".into()
    } else if !moving && near_person {
        "WAITS: SOMEONE ON THE STAIRS".into()
    } else if b.floors.iter().all(|f| (at.z - f.z_m).abs() > 0.3) {
        "STAIRS".into()
    } else {
        floor_name(here).to_ascii_uppercase()
    };
    cv.panel(6, H as i64 - 30, 12 * status.len() as i64 + 20, 24);
    cv.text(16, H as i64 - 24, &status, [1.0; 3]);
    cv.bytes()
}

#[allow(clippy::too_many_lines)]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 6 {
        eprintln!(
            "usage: door_upstairs STATIC.ply OBJECTS.ply HOUSE.json EXAMPLE_ROBOT_DATA OUT.gif"
        );
        std::process::exit(2);
    }
    let static_scene = SplatScene::from_ply_path(&args[1]).expect("static splats");
    let objects = SplatScene::from_ply_path(&args[2]).expect("object splats");
    let text = std::fs::read_to_string(&args[3]).expect("json");
    let file: ObjectFile = serde_json::from_str(&text).expect("objects");
    let catalog = Catalog::from_json(&text).expect("catalog");
    let entry = file
        .objects
        .iter()
        .find(|o| o.id == DOOR_ID)
        .expect("door in the objects");
    let leaf: Vec<Splat> = objects.splats[entry.splats[0]..entry.splats[1]].to_vec();
    let mut rest = static_scene.splats.clone();
    rest.extend(
        objects
            .splats
            .iter()
            .enumerate()
            .filter(|(i, _)| *i < entry.splats[0] || *i >= entry.splats[1])
            .map(|(_, s)| *s),
    );
    let mut scanned = rest.clone();
    scanned.extend(leaf.iter().copied());
    let building = Building::from_catalog(&catalog).expect("building");
    let vehicle = TerrainVehicle {
        max_climb_rad: 40f64.to_radians(),
        max_descent_rad: 40f64.to_radians(),
        flat_speed_mps: 0.8,
        grade_decay: 1.6,
        ..TerrainVehicle::legged()
    };
    let mission = Mission::new(
        building,
        &scanned,
        ORIGIN,
        NX,
        NY,
        &SurfaceParams::quadruped(),
        vehicle,
    )
    .expect("mission");
    let object = catalog
        .objects
        .iter()
        .find(|o| o.id == DOOR_ID)
        .expect("door in the catalog");
    let door = mission
        .door_closing(object, &rest, &leaf, 500)
        .expect("regrow")
        .expect("a way the door closes");
    println!(
        "door {}: hinge ({:.2}, {:.2}), closes towards ({:.2}, {:.2}), {:.2} m",
        door.id, door.hinge.x, door.hinge.y, door.closed_dir.x, door.closed_dir.y, door.width_m
    );
    // The person, forecast along their way down.
    let level0 = &mission.levels[0].field;
    let person_z = |t: f64, p: DVec2| {
        if t < 2.3 {
            mission.building.floors[1].z_m
        } else {
            level0.height_at(p).unwrap_or(0.0)
        }
    };
    let route: Vec<DVec3> = (0..=200)
        .map(|j| 0.1 * f64::from(j))
        .map(|t| person_at(t).extend(person_z(t, person_at(t)) + 0.9))
        .collect();
    let track = AgentTrack {
        agent_id: 0,
        radius_m: 0.25,
        history: (0..8)
            .rev()
            .map(|k| {
                let t = -0.4 * f64::from(k);
                TimedState {
                    t_s: t,
                    position_m: person_at(t).extend(person_z(t, person_at(t)) + 0.9),
                    velocity_mps: DVec3::ZERO,
                }
            })
            .collect(),
    };
    let forecaster = RouteForecaster {
        sigma_growth_mps: 0.02,
        ..RouteForecaster::new(vec![route])
    };
    let mut forecast: ForecastSet = forecaster.forecast(&[track], 0.0, 24.0).expect("forecast");
    for a in &mut forecast.agents {
        a.half_height_m = 0.9;
    }
    let mut plan = mission.plan(COMMAND, START, 0.0, &forecast).expect("plan");
    plan.open_doors(std::slice::from_ref(&door), 0.75, REACH_S + PUSH_S + FOLD_S);
    println!("\"{COMMAND}\" -> {}", plan.target.description);
    for l in &plan.legs {
        println!(
            "  {}: until {:.1} s",
            l.description,
            l.path.times_s.last().expect("leg")
        );
    }
    for o in &plan.openings {
        let h = door.handle(0.0, mission.building.floors[door.floor].z_m, 0.9);
        println!(
            "  open door {} from {:.1} s to {:.1} s, standing at ({:.2}, {:.2}), handle {:.2} m away",
            o.door,
            o.start_s,
            o.end_s,
            o.at.x,
            o.at.y,
            o.at.truncate().distance(h.truncate())
        );
    }
    let robot = {
        let root = std::path::Path::new(&args[4]);
        urdf::Robot::load(&root.join("robots/go2_description/urdf/go2.urdf"), root).expect("go2")
    };
    let end = plan.end_s() + 2.0;
    let times: Vec<f64> = (0..)
        .map(|k| FRAME_DT_S * f64::from(k))
        .take_while(|t| *t <= end)
        .collect();
    if let Ok(list) = std::env::var("SPLAT_FRAMES") {
        for k in list.split(',').filter_map(|x| x.parse::<usize>().ok()) {
            let img = draw_frame(
                &rest,
                &leaf,
                &robot,
                &mission,
                &plan,
                &door,
                times[k.min(times.len() - 1)],
            );
            let file = std::fs::File::create(format!("{}.{k}.png", args[5])).expect("png");
            let mut enc = png::Encoder::new(std::io::BufWriter::new(file), W as u32, H as u32);
            enc.set_color(png::ColorType::Rgb);
            enc.write_header()
                .expect("png header")
                .write_image_data(&img)
                .expect("png data");
        }
        return;
    }
    let images: Vec<Vec<u8>> = times
        .iter()
        .map(|t| draw_frame(&rest, &leaf, &robot, &mission, &plan, &door, *t))
        .collect();
    write_gif(&args[5], &images);
    println!("wrote {}: {} frames", args[5], images.len());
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
    for c in [LEG_COLOURS[0], LEG_COLOURS[1], RED, DOOR_COLOUR] {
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
