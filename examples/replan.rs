//! When the world is not as the map says: the bedroom door, open in the
//! scan, is shut today, and this Go2 has no arm.
//!
//! - **Place:** HM3D example scene 00861-GLAQ4DNUx5U (public), with its
//!   doors as quasi-static objects (`hm3d_semantics.py --also door`).
//! - **Plan:** "go to the bedroom upstairs" resolves to the nearest bedroom,
//!   through its door, which the map has open.
//! - **Discovery:** within 2.5 m the robot sees the door shut. The mission
//!   layer regrows the first floor with the door closed
//!   ([`Mission::door_closing`], [`Mission::regrow`]), finds that bedroom
//!   shut in ([`Mission::reachable_goal`]), and replans the same words from
//!   where it is ([`Mission::replan`]): the next bedroom upstairs ([`MissionPlan::skipped`] says
//!   why). The plan changes, not just the path.
//! - **Costmap (grey):** a navigator handed the bedroom's coordinates finds
//!   no path once the door is marked; Nav2's default behaviour tree then
//!   clears its costmaps and runs its recoveries (spin, back up, wait) and
//!   fails: it has no idea there is another bedroom.
//!
//! ```bash
//! cargo run --release --example replan -- data/house_static_d.ply \
//!     data/house_objects_d.ply data/house_d.json data/example-robot-data replan.gif
//! ```

use glam::{DMat3, DMat4, DQuat, DVec2, DVec3};
use robot_foresight::ForecastSet;
use robot_mission::{Building, Catalog, Door, Mission, MissionPlan, SurfaceParams};
use robot_navigation::{HeightField, Splat, SplatScene, TerrainVehicle};

#[path = "support/urdf.rs"]
mod urdf;

const W: usize = 480;
const H: usize = 270;
const BIAS_M: f64 = 0.03;
const NEAR_CLIP_M: f64 = 1.0;
const FRAME_DT_S: f64 = 0.5;
/// The costmap robot's recoveries: spin, back up, wait, each this long (s).
const RECOVERY_S: f64 = 4.0;

const ORIGIN: DVec2 = DVec2::new(-12.2, -9.6);
const NX: usize = 296;
const NY: usize = 224;
const START: DVec3 = DVec3::new(-8.8, -6.6, 0.0);
const COMMAND: &str = "go to the bedroom upstairs";
/// The bedroom door (scan object id), shut today.
const DOOR_ID: u64 = 463;
/// The robot sees a door within this range (m).
const SIGHT_M: f64 = 2.5;
/// The overview of the first floor.
const OVERVIEW_EYE: DVec3 = DVec3::new(-4.6, -10.5, 9.5);
const OVERVIEW_AT: DVec3 = DVec3::new(-5.2, -4.0, 2.8);
/// Head room shown above the floor the robot is on (m).
const CUT_M: f64 = 1.5;

/// Go2 joint angles (thigh, calf) and base height, SRDF `standing`.
const STAND_POSE: (f64, f64, f64) = (0.785, -1.44, 0.342);

const EGO: [f32; 3] = [0.2, 0.95, 1.0];
const NEW_PLAN: [f32; 3] = [0.6, 1.0, 0.4];
const GREY: [f32; 3] = [0.55, 0.57, 0.62];
const RED: [f32; 3] = [1.0, 0.25, 0.2];

/// The Go2 on the ground, trotting with phase `phase`, its body pitched with
/// the ground under it.
#[allow(clippy::too_many_arguments)]
fn draw_go2(
    cv: &mut Canvas,
    cam: &Camera,
    robot: &urdf::Robot,
    field: &HeightField,
    at: DVec2,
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
    let ground = |p: DVec2| {
        field
            .height_at(p)
            .unwrap_or(0.0)
            .min(field.height_at(at).unwrap_or(0.0) + 1.0)
    };
    let (front, back) = (ground(at + h * 0.25), ground(at - h * 0.25));
    let pitch = (front - back).atan2(0.5);
    let z = 0.5 * (front + back) + STAND_POSE.2 * pitch.cos();
    let pose = DMat4::from_translation(at.extend(z))
        * DMat4::from_quat(DQuat::from_rotation_z(h.y.atan2(h.x)) * DQuat::from_rotation_y(-pitch));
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

/// A camera following the robot: behind it, along where it is heading over
/// the next few seconds, and above, looking down over the cut walls.
#[derive(serde::Deserialize)]
struct ObjectFile {
    objects: Vec<ObjectEntry>,
}

#[derive(serde::Deserialize)]
struct ObjectEntry {
    id: u64,
    splats: [usize; 2],
}

/// The run: the first plan until the door is seen, then the second.
struct Run {
    first: MissionPlan,
    second: MissionPlan,
    seen_s: f64,
    /// Where the costmap robot stops, facing the shut door, and when.
    stuck_at: DVec3,
    stuck_s: f64,
}

impl Run {
    fn at(&self, t: f64) -> DVec3 {
        let p = if t < self.seen_s {
            &self.first
        } else {
            &self.second
        };
        p.position_at(t).map_or(DVec3::ZERO, |x| x.0)
    }

    fn end_s(&self) -> f64 {
        self.second.end_s()
    }

    /// The costmap robot: the first plan until it stops at the door, then
    /// recoveries in place: spin, back up 0.3 m, wait, then give up.
    fn ghost(&self, t: f64) -> (DVec3, f64, &'static str) {
        if t < self.stuck_s {
            return (
                self.first.position_at(t).map_or(DVec3::ZERO, |x| x.0),
                0.0,
                "COSTMAP: TO THE BEDROOM",
            );
        }
        let tau = t - self.stuck_s;
        let back = |u: f64| self.stuck_at - (self.heading_at_stop() * 0.3 * u).extend(0.0);
        if tau < RECOVERY_S {
            (
                self.stuck_at,
                std::f64::consts::TAU * tau / RECOVERY_S,
                "COSTMAP: NO PATH - SPIN",
            )
        } else if tau < 2.0 * RECOVERY_S {
            (
                back((tau - RECOVERY_S) / RECOVERY_S),
                0.0,
                "COSTMAP: NO PATH - BACK UP",
            )
        } else if tau < 3.0 * RECOVERY_S {
            (back(1.0), 0.0, "COSTMAP: NO PATH - WAIT")
        } else {
            (back(1.0), 0.0, "COSTMAP: GOAL FAILED")
        }
    }

    fn heading_at_stop(&self) -> DVec2 {
        let before = self
            .first
            .position_at(self.stuck_s - 0.5)
            .map_or(self.stuck_at, |x| x.0);
        (self.stuck_at - before)
            .truncate()
            .normalize_or(DVec2::NEG_X)
    }
}

fn heading(at: &dyn Fn(f64) -> DVec3, t: f64) -> (DVec2, bool) {
    let (a, b) = (at(t + 0.3), at((t - 0.3).max(0.0)));
    let moving = a.truncate().distance(b.truncate()) > 0.02;
    let mut h = (a - b).truncate();
    let mut k = 1.0;
    while h.length() < 0.02 && k < 40.0 {
        h = (at(t + 0.3 * k) - at(t)).truncate();
        k += 1.0;
    }
    (h, moving)
}

/// Upstairs, an overview of both bedrooms, blended in over 2 s.
fn overview_weight(run: &Run, t: f64) -> f64 {
    let up = *run.first.legs[0].path.times_s.last().expect("leg");
    let w = ((t - (up - 3.0)) / 2.0).clamp(0.0, 1.0);
    w * w * (3.0 - 2.0 * w)
}

fn camera(run: &Run, t: f64) -> Camera {
    if let (Ok(e), Ok(a)) = (std::env::var("SPLAT_EYE"), std::env::var("SPLAT_AT")) {
        let v = |s: &str| {
            let p: Vec<f64> = s.split(',').filter_map(|x| x.parse().ok()).collect();
            DVec3::new(p[0], p[1], p[2])
        };
        return Camera::look(v(&e), v(&a), 62.0);
    }
    let centre = (0..=8)
        .map(|k| run.at(t + 0.25 * f64::from(k)))
        .sum::<DVec3>()
        / 9.0;
    let dir = (run.at(t + 3.0) - run.at((t - 1.0).max(0.0)))
        .truncate()
        .try_normalize()
        .unwrap_or(DVec2::NEG_Y);
    let (eye, target) = (
        centre - (dir * 3.4).extend(0.0) + DVec3::Z * 4.2,
        centre + (dir * 0.4).extend(0.0),
    );
    let w = overview_weight(run, t);
    Camera::look(eye.lerp(OVERVIEW_EYE, w), target.lerp(OVERVIEW_AT, w), 64.0)
}

fn draw_path(
    cv: &mut Canvas,
    cam: &Camera,
    plan: &MissionPlan,
    upto: f64,
    c: [f32; 3],
    cut: f64,
    alpha: f32,
) {
    for l in &plan.legs {
        for (q, ts) in l.path.points.windows(2).zip(l.path.times_s.windows(2)) {
            if ts[0] > upto
                || q[0].z > cut - 0.3
                || q[0].truncate().distance(q[1].truncate()) < 1e-6
            {
                continue;
            }
            cv.line(
                cam,
                q[0] + DVec3::Z * 0.04,
                q[1] + DVec3::Z * 0.04,
                c,
                c,
                alpha,
                3,
            );
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn draw_frame(
    rest: &[Splat],
    leaf: &[Splat],
    robot: &urdf::Robot,
    mission: &Mission,
    run: &Run,
    door: &Door,
    t: f64,
) -> Vec<u8> {
    let cam = camera(run, t);
    let at = run.at(t);
    let b = &mission.building;
    let here = b.floor_of(at.z);
    // Lower walls in the overview, so doorways show.
    let cut = at.z.max(b.floors[here].z_m) + CUT_M - 0.8 * overview_weight(run, t);
    let mut shown: Vec<Splat> = rest.iter().filter(|s| s.mean.z < cut).copied().collect();
    shown.extend(
        leaf.iter()
            .map(|s| door.move_splat(s, 0.0))
            .filter(|s| s.mean.z < cut),
    );
    let (rgb, depth) = render_splats(&shown, &cam);
    let mut cv = Canvas::new(rgb, depth);
    for r in b
        .rooms
        .iter()
        .filter(|r| r.floor == here && r.name == "bedroom")
    {
        let c = r.centre().extend(b.floors[here].z_m + 0.05);
        if let Some((x, y, _)) = cam.project(c) {
            cv.text(x as i64 - 42, y as i64 - 7, "BEDROOM", [1.0; 3]);
        }
    }
    // The first plan: bright until the door is seen, then faint; the
    // second plan from then on.
    let replanned = t >= run.seen_s;
    draw_path(
        &mut cv,
        &cam,
        &run.first,
        f64::INFINITY,
        if replanned { GREY } else { EGO },
        cut,
        if replanned { 0.5 } else { 0.95 },
    );
    if replanned {
        draw_path(
            &mut cv,
            &cam,
            &run.second,
            f64::INFINITY,
            NEW_PLAN,
            cut,
            0.95,
        );
    }
    // The door, red once seen.
    let (a, d) = door.doorway();
    let z = b.floors[door.floor].z_m + 0.05;
    if here == door.floor {
        let c = if replanned { RED } else { [0.7, 0.7, 0.7] };
        for k in 0..3 {
            let lift = DVec3::Z * (0.05 + 0.3 * f64::from(k));
            cv.line(&cam, a.extend(z) + lift, d.extend(z) + lift, c, c, 0.95, 4);
        }
    }
    let level = |p: DVec3| {
        &mission.levels[if (p.z - b.floors[1].z_m).abs() < 0.3 {
            1
        } else {
            0
        }]
        .field
    };
    // The costmap robot, from the door on.
    let (gp, spin, glabel) = run.ghost(t);
    if t >= run.seen_s - 3.0 {
        let gh = DVec2::from_angle(spin).rotate(run.heading_at_stop());
        draw_go2(
            &mut cv,
            &cam,
            robot,
            level(gp),
            gp.truncate(),
            gh,
            0.0,
            false,
        );
    }
    let (h, moving) = heading(&|tt| run.at(tt), t);
    draw_go2(
        &mut cv,
        &cam,
        robot,
        level(at),
        at.truncate(),
        h,
        t * 0.7 / 0.32 * std::f64::consts::TAU,
        moving && t < run.end_s(),
    );
    let rows: Vec<([f32; 3], String)> = vec![
        (
            if replanned { NEW_PLAN } else { EGO },
            if replanned {
                "PLAN: THE NEXT BEDROOM UPSTAIRS".to_string()
            } else {
                "PLAN: THE NEAREST BEDROOM UPSTAIRS".to_string()
            },
        ),
        (GREY, glabel.to_string()),
    ];
    cv.panel(6, 6, 468, 29 + 21 * rows.len() as i64);
    cv.text(14, 12, &COMMAND.to_ascii_uppercase(), [1.0; 3]);
    let clock = format!("{t:4.1}S");
    cv.text(
        W as i64 - 14 - 12 * clock.len() as i64,
        12,
        &clock,
        [1.0; 3],
    );
    for (i, (c, text)) in rows.iter().enumerate() {
        let y = 33 + 21 * i as i64;
        for dy in 3..11 {
            for dx in 0..18 {
                cv.blend(16 + dx, y + dy, 0.0, *c, 1.0, false);
            }
        }
        cv.text(42, y, text, [0.95; 3]);
    }
    let status = if t >= run.end_s() {
        "THERE: THE OTHER BEDROOM".to_string()
    } else if replanned && t < run.seen_s + 6.0 {
        "DOOR SHUT: BEDROOM SHUT IN - REPLAN".into()
    } else if replanned {
        "NEW PLAN: THE NEXT BEDROOM UPSTAIRS".into()
    } else {
        "MAP: DOOR OPEN (AS SCANNED)".into()
    };
    cv.panel(6, H as i64 - 30, 12 * status.len() as i64 + 20, 24);
    cv.text(16, H as i64 - 24, &status, [1.0; 3]);
    cv.bytes()
}

#[allow(clippy::too_many_lines)]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 6 {
        eprintln!("usage: replan STATIC.ply OBJECTS.ply HOUSE.json EXAMPLE_ROBOT_DATA OUT.gif");
        std::process::exit(2);
    }
    let static_scene = SplatScene::from_ply_path(&args[1]).expect("static splats");
    let objects = SplatScene::from_ply_path(&args[2]).expect("object splats");
    let text = std::fs::read_to_string(&args[3]).expect("json");
    let file: ObjectFile = serde_json::from_str(&text).expect("objects");
    let catalog = Catalog::from_json(&text).expect("catalog");
    let entry = file.objects.iter().find(|o| o.id == DOOR_ID).expect("door");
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
    let vehicle = TerrainVehicle {
        max_climb_rad: 40f64.to_radians(),
        max_descent_rad: 40f64.to_radians(),
        flat_speed_mps: 0.8,
        grade_decay: 1.6,
        ..TerrainVehicle::legged()
    };
    let mut mission = Mission::new(
        Building::from_catalog(&catalog).expect("building"),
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
        .expect("door");
    let door = mission
        .door_closing(object, &rest, &leaf, 500)
        .expect("regrow")
        .expect("a way the door closes");
    let nobody = ForecastSet::empty(0.0);
    let first = mission
        .plan(COMMAND, START, 0.0, &nobody)
        .expect("first plan");
    println!(
        "map: \"{COMMAND}\" -> {} by {:.1} s",
        first.target.description,
        first.end_s()
    );
    // When the robot first has the doorway within sight.
    let (a, d) = door.doorway();
    let mid = 0.5 * (a + d);
    let door_z = mission.building.floors[door.floor].z_m;
    let seen_s = (0..)
        .map(|k| 0.1 * f64::from(k))
        .take_while(|t| *t <= first.end_s())
        .find(|t| {
            let p = first.position_at(*t).expect("plan").0;
            (p.z - door_z).abs() < 0.3 && p.truncate().distance(mid) < SIGHT_M
        })
        .expect("the robot sees the door");
    // Where a costmap robot stops: 0.6 m short of the doorway on that path.
    let stuck_s = (0..)
        .map(|k| seen_s + 0.1 * f64::from(k))
        .take_while(|t| *t <= first.end_s())
        .find(|t| {
            first
                .position_at(*t)
                .expect("plan")
                .0
                .truncate()
                .distance(mid)
                < 0.9
        })
        .unwrap_or(seen_s);
    let stuck_at = first.position_at(stuck_s).expect("plan").0;
    // The door is shut: regrow the floor and replan from where it is.
    let mut shut = rest.clone();
    shut.extend(leaf.iter().map(|s| door.move_splat(s, 0.0)));
    let level = mission.regrow(door.floor, &shut).expect("regrow");
    mission.set_level(level);
    let at = first.position_at(seen_s).expect("plan").0;
    let second = mission.replan(&first, at, seen_s, &nobody).expect("replan");
    println!(
        "saw the door shut at {seen_s:.1} s; skipped {:?}; replanned -> {} by {:.1} s",
        second.skipped,
        second.target.description,
        second.end_s()
    );
    println!("a costmap robot stops at the door at {stuck_s:.1} s");
    let run = Run {
        first,
        second,
        seen_s,
        stuck_at,
        stuck_s,
    };
    let robot = robot_model(&args[4]);
    let end = run.end_s() + 2.0;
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
                &run,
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
        .map(|t| draw_frame(&rest, &leaf, &robot, &mission, &run, &door, *t))
        .collect();
    write_gif(&args[5], &images);
    println!("wrote {}: {} frames", args[5], images.len());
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
    for c in [EGO, NEW_PLAN, GREY, RED] {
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
        frame.delay = 25;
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
