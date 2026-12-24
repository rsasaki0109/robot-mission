//! "Bring me the book from upstairs": a Unitree Go2 fetches a book from the
//! first floor of a real house and brings it down to whoever asked.
//!
//! - **Place:** HM3D example scene 00861-GLAQ4DNUx5U, as in
//!   `examples/upstairs.rs`.
//! - **Errand:** [`robot_mission::parse_errand`] reads the item ("book",
//!   upstairs) and where it goes (back to "me"); [`Mission::plan_errand`]
//!   plans to the nearest book the robot can reach and carry (the scan's
//!   annotations also call a 6 m shelf and books on a high shelf "book"), a
//!   stop to pick it up, the way back down with it, and a stop to hand it
//!   over.
//! - **Robot:** the Go2 URDF with a Z1-sized 6-DoF arm on its back
//!   (robot-manipulation's `SerialChain`, position IK), as in
//!   `examples/door_upstairs.rs`: it reaches for the book, folds it onto
//!   its back, and holds it out to the person at the end.
//! - **Item:** the book's own splats (inside its annotated box) leave where
//!   it lay and move with the gripper.
//!
//! ```bash
//! cargo run --release --example errand -- data/house.ply data/house.json \
//!     data/example-robot-data errand.gif "bring me the book from upstairs"
//! ```

use glam::{DAffine3, DMat3, DMat4, DQuat, DVec2, DVec3};
use robot_foresight::{AgentTrack, ForecastSet, Forecaster, TimedState};
use robot_manipulation::{DhParams, Joint, JointKind, JointPlacement, SerialChain};
use robot_mission::{
    floor_name, Building, Catalog, CatalogObject, ErrandPlan, Mission, MissionPlan, SurfaceParams,
};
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
const START: DVec3 = DVec3::new(-3.5, -2.0, 0.0);
/// With `--person`: asked from the living room, by the foot of the stairs,
/// while someone comes down them (as in `examples/door_upstairs.rs`).
/// The way back is planned on the same forecast, made at the start; its
/// uncertainty has grown large by then where the person sits down, so the
/// hand-over is a little away from there.
const START_BY_STAIRS: DVec3 = DVec3::new(-7.4, -5.2, 0.0);
/// That person's way down the stairs and into the living room:
/// `(t s, x m, y m)`; on the first floor until 2.3 s.
const STAIRS_PERSON: &[(f64, f64, f64)] = &[
    (-3.0, -3.9, -4.3),
    (0.0, -5.2, -4.35),
    (1.5, -5.95, -4.55),
    (2.3, -6.15, -4.9),
    (10.5, -6.2, -7.95),
    (12.0, -6.9, -8.2),
    (16.0, -9.6, -7.6),
    (60.0, -9.7, -7.5),
];

fn stairs_person_at(t: f64) -> DVec2 {
    let w = STAIRS_PERSON
        .windows(2)
        .find(|w| t <= w[1].0)
        .unwrap_or(&STAIRS_PERSON[STAIRS_PERSON.len() - 2..]);
    let u = ((t - w[0].0) / (w[1].0 - w[0].0)).clamp(0.0, 1.0);
    DVec2::new(w[0].1, w[0].2).lerp(DVec2::new(w[1].1, w[1].2), u)
}

/// The ground under the person at `t`.
fn stairs_person_z(mission: &Mission, t: f64, p: DVec2) -> f64 {
    if t < 2.3 {
        mission.building.floors[1].z_m
    } else {
        mission.levels[0].field.height_at(p).unwrap_or(0.0)
    }
}

/// Their forecast as the robot plans: along their way down
/// (`RouteForecaster`), from 3.2 s of having watched them.
fn stairs_person_forecast(mission: &Mission) -> ForecastSet {
    let at =
        |t: f64| stairs_person_at(t).extend(stairs_person_z(mission, t, stairs_person_at(t)) + 0.9);
    let route: Vec<DVec3> = (0..=200).map(|j| at(0.1 * f64::from(j))).collect();
    let track = AgentTrack {
        agent_id: 0,
        radius_m: 0.25,
        history: (0..8)
            .rev()
            .map(|k| {
                let t = -0.4 * f64::from(k);
                TimedState {
                    t_s: t,
                    position_m: at(t),
                    velocity_mps: DVec3::ZERO,
                }
            })
            .collect(),
    };
    let forecaster = RouteForecaster {
        sigma_growth_mps: 0.02,
        ..RouteForecaster::new(vec![route])
    };
    let mut forecast = forecaster.forecast(&[track], 0.0, 24.0).expect("forecast");
    for a in &mut forecast.agents {
        a.half_height_m = 0.9;
    }
    forecast
}

const OTHER: Look = Look {
    shirt: [0.55, 0.3, 0.6],
    trousers: [0.35, 0.3, 0.25],
    skin: [0.9, 0.72, 0.6],
    hair: [0.45, 0.25, 0.12],
    height_m: 1.62,
};
/// Head room shown above the floor the robot is on (m).
const CUT_M: f64 = 1.5;
/// Picking the item up, and handing it over (s).
const HANDLE_S: f64 = 4.0;
/// How fast the camera may swing round (rad/s).
const SWING_RADPS: f64 = 1.6;
/// Where the person who asked stands, from where the robot stops (m).
const PERSON_M: f64 = 0.95;
/// Hand height of the person (m).
const HAND_M: f64 = 0.85;

/// Go2 joint angles (thigh, calf) and base height, SRDF `standing`.
const STAND_POSE: (f64, f64, f64) = (0.785, -1.44, 0.342);
/// The arm folded on the robot's back.
const STOW: [f64; 6] = [0.0, 2.9, -2.7, 0.0, 0.0, 0.0];

const LEG_COLOURS: [[f32; 3]; 3] = [[0.2, 0.95, 1.0], [1.0, 0.8, 0.15], [0.6, 1.0, 0.4]];
const LABEL: [f32; 3] = [1.0, 1.0, 1.0];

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

/// Clothes and skin of one pedestrian.
#[derive(Clone, Copy)]
struct Look {
    shirt: [f32; 3],
    trousers: [f32; 3],
    skin: [f32; 3],
    hair: [f32; 3],
    height_m: f64,
}

const YOU: Look = Look {
    shirt: [0.2, 0.55, 0.35],
    trousers: [0.12, 0.12, 0.14],
    skin: [0.8, 0.6, 0.45],
    hair: [0.12, 0.08, 0.05],
    height_m: 1.75,
};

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

// ---------------------------------------------------------------- errand

/// The fetch and the carry as one plan, for the camera and the path.
fn whole(errand: &ErrandPlan) -> MissionPlan {
    let mut plan = errand.fetch.clone();
    plan.legs.extend(errand.carry.legs.iter().cloned());
    plan
}

fn smooth(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

fn lerp_q(a: &[f64], b: &[f64], u: f64) -> Vec<f64> {
    let u = smooth(u);
    a.iter().zip(b).map(|(x, y)| x + (y - x) * u).collect()
}

/// The way the robot faces at `t`: where it is going, or, standing, the way
/// it came.
fn heading_at(plan: &MissionPlan, t: f64) -> DVec2 {
    let at = |t: f64| plan.position_at(t).map_or(DVec3::ZERO, |p| p.0);
    let d = (at(t + 0.3) - at((t - 0.3).max(0.0))).truncate();
    if d.length() > 0.02 {
        return d;
    }
    (1..80)
        .map(|k| at(t) - at((t - 0.25 * f64::from(k)).max(0.0)))
        .map(|d| d.truncate())
        .find(|d| d.length() > 0.05)
        .unwrap_or(DVec2::NEG_Y)
}

/// The robot's pose at `t`.
fn pose_at(mission: &Mission, plan: &MissionPlan, t: f64) -> DMat4 {
    let (at, leg) = plan.position_at(t).expect("plan");
    let field = &mission.levels[plan.legs[leg].floor].field;
    go2_pose(field, at.truncate(), heading_at(plan, t))
}

/// Where the person who asked stands, and the point they take the item at:
/// [`PERSON_M`] from where the robot stops, on open floor, as near ahead of
/// it as there is room.
fn person(mission: &Mission, plan: &MissionPlan, end_s: f64) -> (DVec2, DVec3) {
    let at = plan.position_at(end_s).expect("plan").0;
    let ahead = heading_at(plan, end_s).normalize_or(DVec2::Y);
    let floor = mission.building.floor_of(at.z);
    let floor_z = mission.building.floors[floor].z_m;
    let field = &mission.levels[floor].field;
    let open = |p: DVec2| {
        field
            .height_at(p)
            .is_some_and(|z| (z - floor_z).abs() < 0.1)
    };
    let room = |foot: DVec2| {
        (0..8).all(|k| {
            let a = f64::from(k) * std::f64::consts::FRAC_PI_4;
            open(foot + 0.3 * DVec2::new(a.cos(), a.sin()))
        }) && (1..=6).all(|k| open(at.truncate().lerp(foot, f64::from(k) / 6.0)))
    };
    let dir = (0..24)
        .map(|k| {
            // 0, +15, -15, +30, ... degrees from ahead.
            let a =
                f64::from((k + 1) / 2) * 15f64.to_radians() * if k % 2 == 0 { 1.0 } else { -1.0 };
            DVec2::from_angle(a).rotate(ahead)
        })
        .find(|d| room(at.truncate() + *d * PERSON_M))
        .unwrap_or(ahead);
    let foot = at.truncate() + dir * PERSON_M;
    (foot, (at.truncate() + dir * 0.5).extend(floor_z + HAND_M))
}

/// The arm's joints at `t`, and where the item's centre is: it reaches for
/// the item, folds it onto the robot's back, carries it, holds it out to
/// the person, lets go and folds back.
fn arm_and_item(
    mission: &Mission,
    errand: &ErrandPlan,
    plan: &MissionPlan,
    item: &CatalogObject,
    t: f64,
) -> (Vec<f64>, DVec3) {
    let (p0, p1) = errand.pick_s;
    let (d0, d1) = errand.drop_s;
    let half = 0.5 * (item.max.z - item.min.z);
    let tip = |pose: DMat4, q: &[f64]| {
        arm(arm_base(pose))
            .frames(q)
            .last()
            .map_or(DVec3::ZERO, |f| f.translation)
    };
    let solve = |pose: DMat4, target: DVec3| {
        arm(arm_base(pose))
            .solve_position_ik(target, &[0.0, 0.8, -1.4, 0.6, 0.0, 0.0], 300)
            .expect("ik")
    };
    if t < p0 {
        return (STOW.to_vec(), item.centre());
    }
    if t < p1 {
        let pose = pose_at(mission, plan, p0);
        let top = item.centre() + DVec3::Z * half;
        let (grab, _) = solve(pose, top);
        let mid = 0.5 * (p0 + p1);
        return if t < mid {
            (lerp_q(&STOW, &grab, (t - p0) / (mid - p0)), item.centre())
        } else {
            let q = lerp_q(&grab, &STOW, (t - mid) / (p1 - mid));
            let at = tip(pose, &q) - DVec3::Z * half;
            (q, at)
        };
    }
    let pose = pose_at(mission, plan, t.min(d0));
    if t < d0 {
        return (STOW.to_vec(), tip(pose, &STOW) - DVec3::Z * half);
    }
    let (_, hand) = person(mission, plan, d0);
    let (give, _) = solve(pose, hand + DVec3::Z * half);
    let out = d0 + 0.6 * (d1 - d0);
    if t < out {
        let q = lerp_q(&STOW, &give, (t - d0) / (out - d0));
        let at = tip(pose, &q) - DVec3::Z * half;
        (q, at)
    } else {
        // The person takes it: into the hand nearer the robot.
        let given = tip(pose, &give) - DVec3::Z * half;
        let (foot, _) = person(mission, plan, d0);
        let robot = pose.transform_point3(DVec3::ZERO).truncate();
        let fwd = (robot - foot).normalize_or(DVec2::Y);
        let side = DVec2::new(-fwd.y, fwd.x);
        let side = if (foot + side * 0.2).distance(robot) < (foot - side * 0.2).distance(robot) {
            side
        } else {
            -side
        };
        let s = YOU.height_m / 1.75;
        let floor_z = mission.building.floors[mission.building.floor_of(given.z - 0.5)].z_m;
        let wrist = (foot + side * 0.2 * s + fwd * 0.05 * s).extend(floor_z + 0.85 * s);
        let held = wrist - DVec3::Z * (half + 0.02);
        let u = smooth((t - out) / (0.5 * (d1 - out)));
        (
            lerp_q(&give, &STOW, (t - out) / (d1 - out)),
            given.lerp(held, u),
        )
    }
}

/// The camera's direction at each frame: along the way the robot goes,
/// swinging round no faster than [`SWING_RADPS`].
fn camera_dirs(plan: &MissionPlan, times: &[f64]) -> Vec<DVec2> {
    let at = |t: f64| plan.position_at(t).map_or(DVec3::ZERO, |p| p.0);
    let mut out: Vec<DVec2> = Vec::with_capacity(times.len());
    let mut angle: Option<f64> = None;
    for (k, t) in times.iter().enumerate() {
        // Turn only with the robot: not while it stands, picking up.
        let want = if at(*t).distance(at(t + 1.0)) > 0.05 || *t < 0.5 {
            (at(t + 3.0) - at((t - 1.0).max(0.0))).truncate()
        } else {
            DVec2::ZERO
        };
        let a = if want.length() > 0.2 {
            let w = want.y.atan2(want.x);
            match angle {
                None => w,
                Some(a) => {
                    let dt = if k > 0 { t - times[k - 1] } else { 0.0 };
                    let mut d = w - a;
                    while d > std::f64::consts::PI {
                        d -= std::f64::consts::TAU;
                    }
                    while d < -std::f64::consts::PI {
                        d += std::f64::consts::TAU;
                    }
                    a + d.clamp(-SWING_RADPS * dt, SWING_RADPS * dt)
                }
            }
        } else {
            angle.unwrap_or(-std::f64::consts::FRAC_PI_2)
        };
        angle = Some(a);
        out.push(DVec2::new(a.cos(), a.sin()));
    }
    out
}

/// Behind the robot along `dir` and above, looking down over the cut walls;
/// for the pick-up and the hand-over, closer and lower, blended in and out
/// over 2 s.
fn camera(
    mission: &Mission,
    errand: &ErrandPlan,
    plan: &MissionPlan,
    t: f64,
    dir: DVec2,
) -> Camera {
    let at = |t: f64| plan.position_at(t).map_or(DVec3::ZERO, |p| p.0);
    let centre = (0..=8).map(|k| at(t + 0.25 * f64::from(k))).sum::<DVec3>() / 9.0;
    let eye = centre - (dir * 3.1).extend(0.0) + DVec3::Z * 3.6;
    let target = centre + (dir * 0.2).extend(0.0);
    // Close-ups: from behind the robot, over the way it came (open floor,
    // no walls), looking at it and the item or the person.
    let close = |stop_s: f64, focus: DVec3| {
        let robot = at(stop_s);
        let floor_z = mission.building.floors[mission.building.floor_of(robot.z)].z_m;
        let along = (focus.truncate() - robot.truncate()).normalize_or(DVec2::Y);
        let came = heading_at(plan, stop_s).normalize_or(along);
        let eye = (robot.truncate() - came * 2.2 - along * 0.6).extend(floor_z + 2.0);
        let target = (0.5 * (robot.truncate() + focus.truncate())).extend(focus.z);
        (eye, target)
    };
    let (p0, p1) = errand.pick_s;
    let d0 = errand.drop_s.0;
    let w_pick = smooth((t - (p0 - 3.0)) / 2.0) * (1.0 - smooth((t - (p1 + 0.5)) / 2.0));
    let w_drop = smooth((t - (d0 - 3.0)) / 2.0);
    let (w, (c_eye, c_target)) = if w_drop > 0.0 {
        let (foot, _) = person(mission, plan, d0);
        let floor_z = mission.building.floors[mission.building.floor_of(at(d0).z)].z_m;
        (w_drop, close(d0, foot.extend(floor_z + 0.6)))
    } else if w_pick > 0.0 {
        let item = errand
            .item()
            .and_then(|id| mission.building.objects.iter().find(|o| o.id == id))
            .map_or(at(p0), CatalogObject::centre);
        (w_pick, close(p0, item))
    } else {
        return Camera::look(eye, target, 62.0);
    };
    Camera::look(eye.lerp(c_eye, w), target.lerp(c_target, w), 62.0)
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn draw_frame(
    house: &[Splat],
    book: &[Splat],
    item: &CatalogObject,
    robot: &urdf::Robot,
    mission: &Mission,
    errand: &ErrandPlan,
    text: &str,
    t: f64,
    dir: DVec2,
    stairs_person: bool,
    ignoring: Option<&ErrandPlan>,
) -> Vec<u8> {
    let plan = whole(errand);
    let cam = camera(mission, errand, &plan, t, dir);
    let (at, _) = plan.position_at(t).expect("plan");
    let here = mission.building.floor_of(at.z);
    let floor_z = mission.building.floors[here].z_m;
    // Cut away everything above the robot's head room.
    let cut = at.z.max(floor_z) + CUT_M;
    let (q_arm, item_at) = arm_and_item(mission, errand, &plan, item, t);
    let shift = item_at - item.centre();
    let mut shown: Vec<Splat> = house.iter().filter(|s| s.mean.z < cut).copied().collect();
    shown.extend(book.iter().map(|s| Splat {
        mean: s.mean + shift,
        ..*s
    }));
    let (rgb, depth) = render_splats(&shown, &cam);
    let mut cv = Canvas::new(rgb, depth);
    // Room names on the floor in view.
    for r in mission.building.rooms.iter().filter(|r| {
        r.floor == here && !matches!(r.name.as_str(), "room" | "bathroom" | "stairwell")
    }) {
        let c = r.centre().extend(floor_z + 0.05);
        if let Some((x, y, _)) = cam.project(c) {
            let name = r.name.to_ascii_uppercase();
            cv.text(x as i64 - 6 * name.len() as i64, y as i64 - 7, &name, LABEL);
        }
    }
    // The way there (cyan) and back with the item (amber): done faint.
    let n_fetch = errand.fetch.legs.len();
    for (i, l) in plan.legs.iter().enumerate() {
        let c = LEG_COLOURS[usize::from(i >= n_fetch)];
        for (p, ts) in l.path.points.windows(2).zip(l.path.times_s.windows(2)) {
            if p[0].z > cut - 0.3 {
                continue;
            }
            let alpha = if ts[1] <= t { 0.35 } else { 0.95 };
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
    // A box round the item until it is handed over.
    if t < errand.drop_s.1 {
        let (a, b) = (item.min + shift, item.max + shift);
        let corner = |k: usize| {
            DVec3::new(
                if k & 1 == 0 { a.x } else { b.x },
                if k & 2 == 0 { a.y } else { b.y },
                if k & 4 == 0 { a.z } else { b.z },
            )
        };
        for (u, v) in [
            (0, 1),
            (2, 3),
            (4, 5),
            (6, 7),
            (0, 2),
            (1, 3),
            (4, 6),
            (5, 7),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ] {
            let c = LEG_COLOURS[1];
            cv.line(&cam, corner(u), corner(v), c, c, 0.9, 2);
        }
    }
    // Someone coming down the stairs.
    if stairs_person {
        let p = stairs_person_at(t);
        let pv = (stairs_person_at(t + 0.2) - stairs_person_at((t - 0.2).max(0.0))) / 0.4;
        let walked: f64 = (0..(t / 0.1) as usize)
            .map(|j| {
                stairs_person_at(0.1 * j as f64).distance(stairs_person_at(0.1 * (j + 1) as f64))
            })
            .sum();
        draw_person(
            &mut cv,
            &cam,
            p,
            if pv.length() > 1e-3 { pv } else { DVec2::NEG_X },
            walked,
            pv.length(),
            OTHER,
            stairs_person_z(mission, t, p),
        );
    }
    // The same errand planned without the person: where it would be.
    if let Some(ghost) = ignoring {
        let g = whole(ghost);
        if let Some((p, _)) = g.position_at(t).filter(|_| t < ghost.pick_s.0) {
            if (p.z - at.z).abs() < 1.5 {
                cv.solid_ball(&cam, p + DVec3::Z * 0.3, 0.12, [0.6; 3]);
                if let Some((x, y, _)) = cam.project(p + DVec3::Z * 0.3) {
                    cv.text(x as i64 + 12, y as i64 - 7, "NO FORECAST", [0.8; 3]);
                }
            }
        }
    }
    // Whoever asked, where they asked.
    let (foot, _) = person(mission, &plan, errand.drop_s.0);
    let you_floor = mission.building.floor_of(START.z);
    if here == you_floor {
        let base_z = mission.building.floors[you_floor].z_m;
        let facing = at.truncate() - foot;
        draw_person(&mut cv, &cam, foot, facing, 0.0, 0.0, YOU, base_z);
        if let Some((x, y, _)) = cam.project(foot.extend(base_z + 1.2)) {
            cv.text(x as i64 + 20, y as i64 - 7, "YOU", LEG_COLOURS[2]);
        }
    }
    let ahead = plan.position_at(t + 0.3).map_or(at, |p| p.0);
    let behind = plan.position_at((t - 0.3).max(0.0)).map_or(at, |p| p.0);
    let moving = ahead.truncate().distance(behind.truncate()) > 0.02;
    draw_go2(
        &mut cv,
        &cam,
        robot,
        pose_at(mission, &plan, t),
        t * 0.7 / 0.32 * std::f64::consts::TAU,
        moving,
        &q_arm,
    );
    // Panel: the command, and the step.
    let thing = errand.fetch.target.description.to_ascii_uppercase();
    let thing = thing.split(" ON ").next().unwrap_or(&thing).to_string();
    let waiting = stairs_person
        && t < errand.pick_s.0
        && !moving
        && stairs_person_at(t).distance(at.truncate()) < 4.0;
    let step = if waiting {
        "1/4 WAITING: SOMEONE ON THE STAIRS".to_string()
    } else if t < errand.pick_s.0 {
        format!(
            "1/4 TO {thing}, {}",
            floor_name(errand.fetch.target.floor).to_ascii_uppercase()
        )
    } else if t < errand.pick_s.1 {
        format!("2/4 PICKING UP {thing}")
    } else if t < errand.drop_s.0 {
        format!(
            "3/4 {}",
            errand.carry.target.description.to_ascii_uppercase()
        )
    } else if t < errand.drop_s.1 {
        "4/4 HANDING IT OVER".to_string()
    } else {
        format!("DONE IN {:.0} S", errand.end_s())
    };
    cv.panel(6, 6, 468, 50);
    cv.text(14, 12, &text.to_ascii_uppercase(), [1.0; 3]);
    let clock = format!("{t:4.1}S");
    cv.text(
        W as i64 - 14 - 12 * clock.len() as i64,
        12,
        &clock,
        [1.0; 3],
    );
    let c = if t < errand.pick_s.1 {
        LEG_COLOURS[0]
    } else {
        LEG_COLOURS[1]
    };
    cv.text(14, 33, &step, c);
    let floors = &mission.building.floors;
    let where_label = if floors.iter().all(|f| (at.z - f.z_m).abs() > 0.3) {
        "STAIRS".to_string()
    } else {
        floor_name(here).to_ascii_uppercase()
    };
    cv.panel(6, H as i64 - 30, 12 * where_label.len() as i64 + 20, 24);
    cv.text(16, H as i64 - 24, &where_label, [1.0; 3]);
    cv.bytes()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!("usage: errand HOUSE.ply HOUSE.json EXAMPLE_ROBOT_DATA OUT.gif [ERRAND]");
        std::process::exit(2);
    }
    let stairs_person = args.iter().any(|a| a == "--person");
    let text = args
        .get(5)
        .filter(|a| !a.starts_with("--"))
        .map_or("bring me the book from upstairs", String::as_str);
    let start = if stairs_person {
        START_BY_STAIRS
    } else {
        START
    };
    let scene = SplatScene::from_ply_path(&args[1]).expect("splats");
    let catalog =
        Catalog::from_json(&std::fs::read_to_string(&args[2]).expect("catalog")).expect("json");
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
        &scene.splats,
        ORIGIN,
        NX,
        NY,
        &SurfaceParams::quadruped(),
        vehicle,
    )
    .expect("mission");
    let forecast = if stairs_person {
        stairs_person_forecast(&mission)
    } else {
        ForecastSet::empty(0.0)
    };
    let errand = mission
        .plan_errand(text, start, 0.0, &forecast, HANDLE_S)
        .expect("errand");
    // Without the person, for comparison.
    let ignoring = stairs_person.then(|| {
        mission
            .plan_errand(text, start, 0.0, &ForecastSet::empty(0.0), HANDLE_S)
            .expect("errand")
    });
    if let Some(g) = &ignoring {
        println!(
            "ignoring the person: there {:.1} s, done {:.1} s",
            g.fetch.end_s(),
            g.end_s()
        );
    }
    let id = errand.item().expect("an object");
    let item = mission
        .building
        .objects
        .iter()
        .find(|o| o.id == id)
        .expect("item")
        .clone();
    println!(
        "\"{text}\" -> {} ({:.2} x {:.2} x {:.2} m): there {:.1} s, picked up {:.1} s, {} {:.1} s, done {:.1} s",
        errand.fetch.target.description,
        item.max.x - item.min.x,
        item.max.y - item.min.y,
        item.max.z - item.min.z,
        errand.fetch.end_s(),
        errand.pick_s.1,
        errand.carry.target.description,
        errand.carry.end_s(),
        errand.end_s()
    );
    // The item's splats: inside its box, above what it lies on.
    let inside = |s: &Splat| {
        let (a, b) = (item.min, item.max);
        s.mean.x >= a.x - 0.01
            && s.mean.x <= b.x + 0.01
            && s.mean.y >= a.y - 0.01
            && s.mean.y <= b.y + 0.01
            && s.mean.z >= a.z + 0.015
            && s.mean.z <= b.z + 0.01
    };
    let (book, house): (Vec<Splat>, Vec<Splat>) = scene.splats.iter().partition(|s| inside(s));
    println!("item: {} splats", book.len());
    let end = errand.end_s() + 2.0;
    let times: Vec<f64> = (0..)
        .map(|k| FRAME_DT_S * f64::from(k))
        .take_while(|t| *t <= end)
        .collect();
    let robot = robot_model(&args[3]);
    let dirs = camera_dirs(&whole(&errand), &times);
    let frame = |k: usize| {
        draw_frame(
            &house,
            &book,
            &item,
            &robot,
            &mission,
            &errand,
            text,
            times[k],
            dirs[k],
            stairs_person,
            ignoring.as_ref(),
        )
    };
    // How close the gripper gets to the item, and to the person's hand.
    let plan = whole(&errand);
    for (what, t) in [
        ("grab", 0.5 * (errand.pick_s.0 + errand.pick_s.1)),
        ("give", errand.drop_s.0 + 0.6 * HANDLE_S),
    ] {
        let (q, _) = arm_and_item(&mission, &errand, &plan, &item, t - 1e-6);
        let tip = arm(arm_base(pose_at(&mission, &plan, t)))
            .frames(&q)
            .last()
            .map_or(DVec3::ZERO, |f| f.translation);
        let target = if what == "grab" {
            item.centre() + DVec3::Z * 0.5 * (item.max.z - item.min.z)
        } else {
            person(&mission, &plan, errand.drop_s.0).1 + DVec3::Z * 0.5 * (item.max.z - item.min.z)
        };
        println!("{what}: gripper {:.3} m from target", tip.distance(target));
    }
    if let Ok(list) = std::env::var("SPLAT_FRAMES") {
        for k in list.split(',').filter_map(|x| x.parse::<usize>().ok()) {
            let img = frame(k.min(times.len() - 1));
            let file = std::fs::File::create(format!("{}.{k}.png", args[4])).expect("png");
            let mut enc = png::Encoder::new(std::io::BufWriter::new(file), W as u32, H as u32);
            enc.set_color(png::ColorType::Rgb);
            enc.write_header()
                .expect("png header")
                .write_image_data(&img)
                .expect("png data");
        }
        return;
    }
    let images: Vec<Vec<u8>> = (0..times.len()).map(frame).collect();
    write_gif(&args[4], &images);
    println!("wrote {}: {} frames", args[4], images.len());
}

fn robot_model(root: &str) -> urdf::Robot {
    let root = std::path::Path::new(root);
    urdf::Robot::load(&root.join("robots/go2_description/urdf/go2.urdf"), root).expect("go2 urdf")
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
    for c in LEG_COLOURS {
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
