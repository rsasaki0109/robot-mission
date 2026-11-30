//! "Take the lift to the fifth floor": a Go2 in a real apartment
//! building's stairwell and lift lobby, five floors up.
//!
//! - **Place:** HM3D minival scene 00803-k1cupFYWXJ6 (Habitat-Matterport 3D,
//!   Ramakrishnan et al., NeurIPS 2021; needs a Matterport token), with its
//!   semantic annotations: lift doors on five floors.
//! - **Building:** [`Building::from_catalog`] finds eight floors (levels
//!   smaller than 8 m² are half landings, not floors) and the lift's stops
//!   from its doors ([`Building::lift_stops`]).
//! - **Mission:** "the fifth floor" is a floor goal. [`Mission::plan`] tries
//!   the lift and the stairs and takes the sooner: to the lift, wait for
//!   the car (called from the ground floor), ride, and out, in 33.5 s. By
//!   the stairs, four turning flights with half landings, it would be
//!   86.2 s ([`MissionPlan::alternative`]).
//! - **Lift:** 1 m/s, 4 s for the doors and getting in or out.
//!
//! The building is cut open along the lift lobby to show all floors.
//! A costmap navigator has one map per floor and no notion of a lift.
//!
//! ```bash
//! # in robot-navigation:
//! MATTERPORT_TOKEN_ID=... MATTERPORT_TOKEN_SECRET=... \
//!     python3 scripts/splat/fetch_hm3d.py data/hm3d 00803-k1cupFYWXJ6
//! python3 scripts/splat/fetch_hm3d.py --semantics data/hm3d 00803-k1cupFYWXJ6
//! python3 scripts/splat/hm3d_to_splats.py data/hm3d/00803-k1cupFYWXJ6/k1cupFYWXJ6.glb \
//!     data/tower.ply --box -8.6 8.7 -10.9 13.5 -15.2 16.2 --spacing 0.05
//! python3 scripts/splat/hm3d_semantics.py \
//!     data/hm3d/00803-k1cupFYWXJ6/k1cupFYWXJ6.semantic.glb \
//!     data/hm3d/00803-k1cupFYWXJ6/k1cupFYWXJ6.semantic.txt data/tower.ply \
//!     data/tower_static.ply data/tower_objects.ply data/tower.json --also "elevator door"
//! # here:
//! cargo run --release --example lift -- data/tower.ply data/tower.json \
//!     data/example-robot-data lift.gif
//! ```

use glam::{DMat3, DMat4, DQuat, DVec2, DVec3};
use robot_foresight::ForecastSet;
use robot_mission::{floor_name, Building, Catalog, Lift, Mission, MissionPlan, SurfaceParams};
use robot_navigation::{HeightField, Splat, SplatScene, TerrainVehicle};

#[path = "support/urdf.rs"]
mod urdf;

const W: usize = 480;
const H: usize = 270;
const BIAS_M: f64 = 0.03;
const NEAR_CLIP_M: f64 = 1.0;
const FRAME_DT_S: f64 = 0.5;

const ORIGIN: DVec2 = DVec2::new(-8.6, -10.9);
const NX: usize = 346;
const NY: usize = 488;
const START: DVec3 = DVec3::new(-1.0, 0.0, -10.6);
const COMMAND: &str = "take the lift to the fifth floor";
/// Splats south of this are cut away to look into the building (m).
const SECTION_Y: f64 = -2.55;
/// The car: half its width and depth, its height (m).
const CAR: DVec3 = DVec3::new(0.6, 0.6, 2.2);

/// Go2 joint angles (thigh, calf) and base height, SRDF `standing`.
const STAND_POSE: (f64, f64, f64) = (0.785, -1.44, 0.342);

const LEG_COLOURS: [[f32; 3]; 3] = [[0.2, 0.95, 1.0], [1.0, 0.55, 0.1], [0.6, 1.0, 0.4]];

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
    floor_z: Option<f64>,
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
        floor_z.unwrap_or_else(|| {
            field
                .height_at(p)
                .unwrap_or(0.0)
                .min(field.height_at(at).unwrap_or(0.0) + 1.0)
        })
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
/// Where the car is at `t`: waiting at its floor, coming to the robot's,
/// with the doors open, then carrying it up.
fn car_z(mission: &Mission, plan: &MissionPlan, t: f64) -> f64 {
    let z = |f: usize| mission.building.floors[f].z_m;
    let Some(r) = plan.rides.first() else {
        return z(mission.lift.car_floor);
    };
    let lift = &mission.lift;
    let (z0, za, zb) = (z(lift.car_floor), z(r.from), z(r.to));
    let come = (za - z0).abs() / lift.speed_mps;
    let go = r.board_s + lift.doors_s;
    let arrive = r.off_s - lift.doors_s;
    if t <= r.called_s {
        z0
    } else if t <= r.called_s + come {
        z0 + (za - z0) * (t - r.called_s) / come.max(1e-9)
    } else if t <= go {
        za
    } else if t <= arrive {
        za + (zb - za) * (t - go) / (arrive - go).max(1e-9)
    } else {
        zb
    }
}

/// Where a robot is at `t`, and the floor height to stand it on when that
/// is the car's (or a lift lobby's, walking in or out): it walks into the
/// car while the doors are open, rides, and walks out while they open on
/// the other floor.
fn place(mission: &Mission, plan: &MissionPlan, shaft: DVec2, t: f64) -> (DVec3, Option<f64>) {
    let walking = |t: f64| plan.position_at(t).map_or(DVec3::ZERO, |p| p.0);
    let Some(r) = plan.rides.first() else {
        return (walking(t), None);
    };
    let d = mission.lift.doors_s;
    let z = |f: usize| mission.building.floors[f].z_m;
    let smooth = |u: f64| {
        let u = u.clamp(0.0, 1.0);
        u * u * (3.0 - 2.0 * u)
    };
    let (on, off) = (walking(r.board_s - d - 1e-6), walking(r.off_s + 1e-6));
    if t < r.board_s - d || t > r.off_s {
        (walking(t), None)
    } else if t < r.board_s {
        let u = smooth((t - (r.board_s - d)) / d);
        (
            on.truncate().lerp(shaft, u).extend(z(r.from)),
            Some(z(r.from)),
        )
    } else if t < r.off_s - d {
        let cz = car_z(mission, plan, t);
        (shaft.extend(cz), Some(cz))
    } else {
        let u = smooth((t - (r.off_s - d)) / d);
        (shaft.lerp(off.truncate(), u).extend(z(r.to)), Some(z(r.to)))
    }
}

/// A camera at the robot's height (or the car's), looking into the cut
/// building from the south-east.
fn camera(z: f64) -> Camera {
    let v = |k: &str, d: [f64; 3]| -> DVec3 {
        std::env::var(k)
            .ok()
            .and_then(|s| {
                let p: Vec<f64> = s.split(',').filter_map(|x| x.parse().ok()).collect();
                (p.len() == 3).then(|| DVec3::new(p[0], p[1], p[2]))
            })
            .unwrap_or(DVec3::from_array(d))
    };
    let (e, a) = (
        v("SPLAT_EYE", [2.2, -6.0, 2.4]),
        v("SPLAT_AT", [-1.9, -1.0, 0.2]),
    );
    Camera::look(e + DVec3::Z * z, a + DVec3::Z * z, 62.0)
}

#[allow(clippy::too_many_lines)]
fn draw_frame(
    shown: &[Splat],
    robot: &urdf::Robot,
    mission: &Mission,
    plan: &MissionPlan,
    t: f64,
) -> Vec<u8> {
    // Follow the robot's height (the car's while it rides), smoothly.
    let door = mission
        .building
        .lift_stops
        .first()
        .map_or(DVec2::ZERO, |s| s.door);
    let shaft_at = door - DVec2::new(0.0, CAR.y + 0.1);
    let follow = |t: f64| place(mission, plan, shaft_at, t).0.z;
    let cz_cam = (0..=10)
        .map(|k| follow(t - 1.0 + 0.2 * f64::from(k)))
        .sum::<f64>()
        / 11.0;
    let cam = camera(cz_cam);
    let (rgb, depth) = render_splats(shown, &cam);
    let mut cv = Canvas::new(rgb, depth);
    let b = &mission.building;
    // Floor labels on the lift side.
    for f in b.lift_stops.iter().map(|s| s.floor) {
        let p = DVec3::new(0.9, SECTION_Y, b.floors[f].z_m + 0.15);
        if let Some((x, y, _)) = cam.project(p) {
            let name = floor_name(f).to_ascii_uppercase();
            cv.text(x as i64, y as i64 - 7, &name, [1.0; 3]);
        }
    }
    // The shaft and the car.
    let door = b.lift_stops.first().map_or(DVec2::ZERO, |s| s.door);
    let shaft = door - DVec2::new(0.0, CAR.y + 0.1);
    let cz = car_z(mission, plan, t);
    let (lo, hi) = (
        b.floors[b.lift_stops.first().map_or(0, |s| s.floor)].z_m,
        b.floors[b.lift_stops.last().map_or(0, |s| s.floor)].z_m + CAR.z,
    );
    for (dx, dy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        let c = shaft + DVec2::new(dx * CAR.x, dy * CAR.y);
        cv.line(&cam, c.extend(lo), c.extend(hi), [0.4; 3], [0.4; 3], 0.5, 1);
    }
    let car = [0.85, 0.55, 0.1];
    for z in [cz, cz + CAR.z] {
        let corners = [
            (-1.0, -1.0),
            (1.0, -1.0),
            (1.0, 1.0),
            (-1.0, 1.0),
            (-1.0, -1.0),
        ]
        .map(|(dx, dy)| (shaft + DVec2::new(dx * CAR.x, dy * CAR.y)).extend(z));
        for w in corners.windows(2) {
            cv.line(&cam, w[0], w[1], car, car, 0.95, 2);
        }
    }
    for (dx, dy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        let c = shaft + DVec2::new(dx * CAR.x, dy * CAR.y);
        cv.line(&cam, c.extend(cz), c.extend(cz + CAR.z), car, car, 0.95, 2);
    }
    // The walking legs.
    for (i, l) in plan.legs.iter().enumerate() {
        if plan
            .rides
            .iter()
            .any(|r| (l.path.times_s[0] - r.called_s).abs() < 1e-6)
        {
            continue;
        }
        let c = LEG_COLOURS[i % LEG_COLOURS.len()];
        for (q, ts) in l.path.points.windows(2).zip(l.path.times_s.windows(2)) {
            if q[0].truncate().distance(q[1].truncate()) < 1e-6 {
                continue;
            }
            let alpha = if ts[1] <= t { 0.45 } else { 0.95 };
            cv.line(
                &cam,
                q[0] + DVec3::Z * 0.04,
                q[1] + DVec3::Z * 0.04,
                c,
                c,
                alpha,
                3,
            );
        }
    }
    // The robot: walking, getting in or out, or in the car.
    let ride = plan.rides.first();
    let (at, stand) = place(mission, plan, shaft, t);
    let next = place(mission, plan, shaft, t + 0.3).0;
    let prev = place(mission, plan, shaft, (t - 0.3).max(0.0)).0;
    let moving = next.truncate().distance(prev.truncate()) > 0.02;
    let mut heading = (next - prev).truncate();
    if heading.length() < 0.02 {
        heading = if stand.is_some() {
            DVec2::Y
        } else {
            DVec2::NEG_Y
        };
    }
    let leg = plan.position_at(t).map_or(0, |p| p.1);
    let field = &mission.levels[plan.legs[leg].floor].field;
    draw_go2(
        &mut cv,
        &cam,
        robot,
        field,
        at.truncate(),
        heading,
        t * 0.7 / 0.32 * std::f64::consts::TAU,
        moving,
        stand,
    );
    // Panel.
    cv.panel(6, 6, 468, 50);
    cv.text(14, 12, &COMMAND.to_ascii_uppercase(), [1.0; 3]);
    let clock = format!("{t:4.1}S");
    cv.text(
        W as i64 - 14 - 12 * clock.len() as i64,
        33,
        &clock,
        [1.0; 3],
    );
    let step = match ride {
        Some(r) if t < r.called_s => "1/3 TO THE LIFT".to_string(),
        Some(r) if t < r.board_s => "2/3 CALLED - WAITING FOR THE CAR".into(),
        Some(r) if t < r.off_s => "2/3 IN THE LIFT, GOING UP".to_string(),
        _ if t < plan.end_s() => "3/3 OUT".into(),
        _ => format!("THERE: {}", plan.target.description.to_ascii_uppercase()),
    };
    cv.text(14, 33, &step, [0.95; 3]);
    let status = plan
        .alternative
        .as_deref()
        .unwrap_or("-")
        .to_ascii_uppercase()
        .replace(" S", "S");
    cv.panel(6, H as i64 - 30, 12 * status.len() as i64 + 20, 24);
    cv.text(16, H as i64 - 24, &status, [1.0; 3]);
    cv.bytes()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!("usage: lift TOWER.ply TOWER.json EXAMPLE_ROBOT_DATA OUT.gif");
        std::process::exit(2);
    }
    let scene = SplatScene::from_ply_path(&args[1]).expect("splats");
    let catalog =
        Catalog::from_json(&std::fs::read_to_string(&args[2]).expect("catalog")).expect("json");
    let building = Building::from_catalog(&catalog).expect("building");
    println!(
        "{} floors; lift stops on floors {:?}",
        building.floors.len(),
        building
            .lift_stops
            .iter()
            .map(|s| s.floor)
            .collect::<Vec<_>>()
    );
    let vehicle = TerrainVehicle {
        max_climb_rad: 40f64.to_radians(),
        max_descent_rad: 40f64.to_radians(),
        flat_speed_mps: 0.8,
        grade_decay: 1.6,
        ..TerrainVehicle::legged()
    };
    let mut mission = Mission::new(
        building,
        &scene.splats,
        ORIGIN,
        NX,
        NY,
        &SurfaceParams::quadruped(),
        vehicle,
    )
    .expect("mission");
    mission.lift = Lift {
        car_floor: 0,
        ..Lift::default()
    };
    let plan = mission
        .plan(COMMAND, START, 0.0, &ForecastSet::empty(0.0))
        .expect("plan");
    println!(
        "\"{COMMAND}\" -> {} at {:.1} s ({})",
        plan.target.description,
        plan.end_s(),
        plan.alternative.as_deref().unwrap_or("-")
    );
    for r in &plan.rides {
        println!(
            "  lift {} -> {}: called {:.1} s, in {:.1} s, out {:.1} s",
            r.from, r.to, r.called_s, r.board_s, r.off_s
        );
    }
    // Cut the building open along the lobby; keep the floors served.
    let top = mission.building.floors[plan.target.floor].z_m + 2.6;
    let bottom = mission.building.floors[mission.building.floor_of(START.z)].z_m - 0.3;
    let shown: Vec<Splat> = scene
        .splats
        .iter()
        .filter(|s| s.mean.y > SECTION_Y && s.mean.z < top && s.mean.z > bottom && s.mean.x < 1.5)
        .copied()
        .collect();
    let robot = robot_model(&args[3]);
    let end = plan.end_s() + 2.0;
    let times: Vec<f64> = (0..)
        .map(|k| FRAME_DT_S * f64::from(k))
        .take_while(|t| *t <= end)
        .collect();
    if let Ok(list) = std::env::var("SPLAT_FRAMES") {
        for k in list.split(',').filter_map(|x| x.parse::<usize>().ok()) {
            let img = draw_frame(
                &shown,
                &robot,
                &mission,
                &plan,
                times[k.min(times.len() - 1)],
            );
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
    let images: Vec<Vec<u8>> = times
        .iter()
        .map(|t| draw_frame(&shown, &robot, &mission, &plan, *t))
        .collect();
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
