//! Two robots, two missions, one staircase. Robot A is told "go to the
//! kitchen", then "go to the bedroom upstairs"; robot B, upstairs in the
//! office, "go to the living room". The stairs are one robot wide.
//!
//! - **Place:** HM3D example scene 00861-GLAQ4DNUx5U (public), as in
//!   `upstairs.rs`.
//! - **Sequences:** [`Mission::plan_sequence`] plans A's two commands one
//!   after the other, the second from where the first ends.
//! - **Space-time reservations:** A is planned first; B is planned against
//!   A's plan as a forecast ([`MissionPlan::as_agent`]: one certain mode
//!   along it). B's leg down cannot start while A is on the stairs coming
//!   up, so [`Mission::plan`] holds B on its first leg, short of the
//!   landing, until the stairs are clear.
//! - **Alone (grey):** B planned as if A were not there: they meet head-on
//!   on the stairs. A costmap navigator per robot has the same problem, and
//!   Nav2 leaves it to a fleet manager.
//!
//! ```bash
//! cargo run --release --example two_robots -- data/house.ply data/house.json \
//!     data/example-robot-data two_robots.gif
//! ```

use glam::{DMat3, DMat4, DQuat, DVec2, DVec3};
use robot_foresight::ForecastSet;
use robot_mission::{Building, Catalog, Mission, MissionPlan, SurfaceParams};
use robot_navigation::{HeightField, Splat, SplatScene, TerrainVehicle};

#[path = "support/urdf.rs"]
mod urdf;

const W: usize = 480;
const H: usize = 270;
const BIAS_M: f64 = 0.03;
const NEAR_CLIP_M: f64 = 1.0;
const FRAME_DT_S: f64 = 0.6;

const ORIGIN: DVec2 = DVec2::new(-12.2, -9.6);
const NX: usize = 296;
const NY: usize = 224;
const START_A: DVec3 = DVec3::new(-3.5, -2.0, 0.0);
const START_B: DVec3 = DVec3::new(-4.0, -6.4, 2.84);
const TASKS_A: [&str; 2] = ["go to the kitchen", "go to the bedroom upstairs"];
const TASK_B: &str = "go to the living room";

/// Go2 joint angles (thigh, calf) and base height, SRDF `standing`.
const STAND_POSE: (f64, f64, f64) = (0.785, -1.44, 0.342);

const COLOUR_A: [f32; 3] = [0.2, 0.95, 1.0];
const COLOUR_B: [f32; 3] = [1.0, 0.8, 0.15];
const GREY: [f32; 3] = [0.55, 0.57, 0.62];
const RED: [f32; 3] = [1.0, 0.25, 0.2];
/// Shown up to this far above the first floor (m).
const CUT_M: f64 = 1.0;
/// West of this the first floor is not drawn (m).
const WEST_CUT_X: f64 = -6.6;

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

fn camera() -> Camera {
    let v = |k: &str, d: [f64; 3]| -> DVec3 {
        std::env::var(k)
            .ok()
            .and_then(|s| {
                let p: Vec<f64> = s.split(',').filter_map(|x| x.parse().ok()).collect();
                (p.len() == 3).then(|| DVec3::new(p[0], p[1], p[2]))
            })
            .unwrap_or(DVec3::from_array(d))
    };
    Camera::look(
        v("SPLAT_EYE", [-11.8, -10.8, 6.8]),
        v("SPLAT_AT", [-5.6, -5.0, 1.0]),
        62.0,
    )
}

fn at_in(plans: &[MissionPlan], t: f64) -> (DVec3, usize) {
    let p = plans
        .iter()
        .find(|p| t <= p.end_s())
        .or(plans.last())
        .expect("plans");
    p.position_at(t).expect("plan")
}

fn heading_in(plans: &[MissionPlan], t: f64) -> (DVec2, bool) {
    let a = at_in(plans, t).0;
    let ahead = at_in(plans, t + 0.3).0;
    let behind = at_in(plans, (t - 0.3).max(0.0)).0;
    let moving = ahead.truncate().distance(behind.truncate()) > 0.02;
    let mut h = (ahead - behind).truncate();
    let mut k = 1.0;
    while h.length() < 0.02 && k < 40.0 {
        h = (at_in(plans, t + 0.3 * k).0 - a).truncate();
        k += 1.0;
    }
    (h, moving)
}

fn gap(a: DVec3, b: DVec3) -> f64 {
    if (a.z - b.z).abs() > 1.0 {
        f64::INFINITY
    } else {
        a.truncate().distance(b.truncate()) - 0.7
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn draw_frame(
    splats: &[Splat],
    robot: &urdf::Robot,
    mission: &Mission,
    a: &[MissionPlan],
    b: &[MissionPlan],
    alone: &[MissionPlan],
    hit_s: Option<f64>,
    t: f64,
) -> Vec<u8> {
    let cam = camera();
    let cut = mission.building.floors[1].z_m + CUT_M;
    // West of the stairs the first floor is cut away too, to show the
    // living room and kitchen below.
    let split = mission.building.floors[1].z_m - 0.8;
    let shown: Vec<Splat> = splats
        .iter()
        .filter(|s| s.mean.z < cut && !(s.mean.z > split && s.mean.x < WEST_CUT_X))
        .copied()
        .collect();
    let (rgb, depth) = render_splats(&shown, &cam);
    let mut cv = Canvas::new(rgb, depth);
    for (plans, c, alpha) in [(alone, GREY, 0.6), (a, COLOUR_A, 0.95), (b, COLOUR_B, 0.95)] {
        for p in plans {
            for l in &p.legs {
                for (q, ts) in l.path.points.windows(2).zip(l.path.times_s.windows(2)) {
                    if q[0].truncate().distance(q[1].truncate()) < 1e-6 {
                        continue;
                    }
                    let al = if ts[1] <= t { 0.35 * alpha } else { alpha };
                    cv.line(
                        &cam,
                        q[0] + DVec3::Z * 0.04,
                        q[1] + DVec3::Z * 0.04,
                        c,
                        c,
                        al as f32,
                        3,
                    );
                }
            }
        }
    }
    let field = |z: f64| &mission.levels[mission.building.floor_of(z)].field;
    let alone_t = hit_s.map_or(t, |h| t.min(h));
    for (plans, tt) in [(alone, alone_t), (a, t), (b, t)] {
        let (p, _) = at_in(plans, tt);
        let (h, moving) = heading_in(plans, tt);
        let level = if plans.iter().any(|q| q.legs.iter().any(|l| l.floor == 0))
            && (p.z - mission.building.floors[1].z_m).abs() > 0.3
        {
            &mission.levels[0].field
        } else {
            field(p.z)
        };
        draw_go2(
            &mut cv,
            &cam,
            robot,
            level,
            p.truncate(),
            h,
            tt * 0.7 / 0.32 * std::f64::consts::TAU,
            moving && tt < plans.last().expect("plan").end_s(),
        );
    }
    if let Some(h) = hit_s.filter(|h| t >= *h) {
        let p = at_in(alone, h).0;
        if let Some((x, y, _)) = cam.project(p + DVec3::Z * 0.7) {
            cv.text(x as i64 - 18, y as i64 - 7, "HIT", RED);
        }
    }
    let step_a = a.iter().position(|p| t <= p.end_s()).unwrap_or(a.len() - 1);
    let gap_now = gap(at_in(a, t).0, at_in(b, t).0);
    let rows: [([f32; 3], String); 3] = [
        (
            COLOUR_A,
            format!(
                "A {}/{}: {}",
                step_a + 1,
                a.len(),
                TASKS_A[step_a].to_ascii_uppercase()
            ),
        ),
        (COLOUR_B, format!("B: {}", TASK_B.to_ascii_uppercase())),
        (
            GREY,
            match hit_s {
                Some(h) => format!("B ALONE: HEAD-ON ON STAIRS {h:.1}S"),
                None => "B ALONE".into(),
            },
        ),
    ];
    cv.panel(6, 6, 468, 72);
    for (i, (c, text)) in rows.iter().enumerate() {
        let y = 12 + 21 * i as i64;
        for dy in 3..11 {
            for dx in 0..18 {
                cv.blend(16 + dx, y + dy, 0.0, *c, 1.0, false);
            }
        }
        cv.text(42, y, text, [0.95; 3]);
    }
    let b_end = b.last().expect("b").end_s();
    let a_end = a.last().expect("a").end_s();
    let b_waiting = !heading_in(b, t).1 && t < b_end && at_in(b, t).0.z > 2.5;
    let status = if t >= a_end.max(b_end) {
        format!("BOTH THERE: A {a_end:.1}S, B {b_end:.1}S")
    } else if b_waiting {
        "B WAITS UPSTAIRS: A HAS THE STAIRS".into()
    } else if gap_now.is_finite() {
        format!("{t:4.1}S  A-B GAP {gap_now:.1}M")
    } else {
        format!("{t:4.1}S")
    };
    cv.panel(6, H as i64 - 30, 12 * status.len() as i64 + 20, 24);
    cv.text(16, H as i64 - 24, &status, [1.0; 3]);
    cv.bytes()
}

#[allow(clippy::too_many_lines)]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!("usage: two_robots HOUSE.ply HOUSE.json EXAMPLE_ROBOT_DATA OUT.gif");
        std::process::exit(2);
    }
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
    let nobody = ForecastSet::empty(0.0);
    let a = mission
        .plan_sequence(&TASKS_A, START_A, 0.0, &nobody)
        .expect("A");
    let mut reserved = ForecastSet::empty(0.0);
    for p in &a {
        reserved
            .agents
            .push(p.as_agent(1, p.legs[0].path.times_s[0], 0.35, 0.3));
    }
    let b = vec![mission.plan(TASK_B, START_B, 0.0, &reserved).expect("B")];
    let alone = vec![mission
        .plan(TASK_B, START_B, 0.0, &nobody)
        .expect("B alone")];
    let samples = |plans: &[MissionPlan]| -> (f64, Option<f64>) {
        let end = plans
            .last()
            .expect("p")
            .end_s()
            .max(a.last().expect("a").end_s());
        let mut closest = f64::INFINITY;
        let mut hit = None;
        for k in 0..=((end / 0.1) as usize) {
            let t = 0.1 * k as f64;
            let g = gap(at_in(&a, t).0, at_in(plans, t).0);
            closest = closest.min(g);
            if g < 0.0 && hit.is_none() {
                hit = Some(t);
            }
        }
        (closest, hit)
    };
    for p in &a {
        println!("A: {} until {:.1} s", p.target.description, p.end_s());
    }
    let (cb, _) = samples(&b);
    let (ca, hit) = samples(&alone);
    println!(
        "B with A reserved: {} until {:.1} s, closest {cb:.2} m",
        b[0].target.description,
        b[0].end_s()
    );
    println!(
        "B alone: until {:.1} s, closest {ca:.2} m, contact at {}",
        alone[0].end_s(),
        hit.map_or("-".into(), |h| format!("{h:.1} s"))
    );
    let robot = robot_model(&args[3]);
    let end = a.last().expect("a").end_s().max(b[0].end_s()) + 2.0;
    let times: Vec<f64> = (0..)
        .map(|k| FRAME_DT_S * f64::from(k))
        .take_while(|t| *t <= end)
        .collect();
    if let Ok(list) = std::env::var("SPLAT_FRAMES") {
        for k in list.split(',').filter_map(|x| x.parse::<usize>().ok()) {
            let img = draw_frame(
                &scene.splats,
                &robot,
                &mission,
                &a,
                &b,
                &alone,
                hit,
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
        .map(|t| draw_frame(&scene.splats, &robot, &mission, &a, &b, &alone, hit, *t))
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
    for c in [COLOUR_A, COLOUR_B, GREY, RED] {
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
