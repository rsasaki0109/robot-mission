//! "Go to the bedroom upstairs": a Unitree Go2 in a real two-storey house.
//!
//! - **Place:** HM3D example scene 00861-GLAQ4DNUx5U (Habitat-Matterport 3D,
//!   Ramakrishnan et al., NeurIPS 2021; public, no token), a Matterport scan
//!   of a real home, with its semantic annotations. The textured mesh is
//!   turned into flat Gaussian splats and the annotations into a catalog by
//!   robot-navigation's `scripts/splat/hm3d_to_splats.py` and
//!   `scripts/splat/hm3d_semantics.py`.
//! - **Building:** [`Building::from_catalog`] finds two floors, the rooms
//!   (named by what is in them: the bedrooms by their beds) and the stairs.
//! - **Surfaces:** [`Mission::new`] grows one walkable surface per floor
//!   over the splats, the stairs grown first from their first tread, so the
//!   floor under the stairs does not take their place.
//! - **Mission:** "go to the bedroom upstairs" resolves to the nearest
//!   bedroom on a floor above, and plans two legs: across the ground floor
//!   and up the stairs, then across the first floor to the bedroom.
//! - **Robot:** the Go2 URDF from example-robot-data, a legged vehicle
//!   climbing 40 degrees and slowing to about 0.3 m/s on stairs.
//!
//! The view is cut away above the floor the robot is on, so the floor it
//! walks is always in sight.
//!
//! ```bash
//! # in robot-navigation:
//! python3 scripts/splat/fetch_hm3d.py --example data/hm3d 00861-GLAQ4DNUx5U
//! python3 scripts/splat/hm3d_to_splats.py \
//!     data/hm3d/00861-GLAQ4DNUx5U/GLAQ4DNUx5U.glb data/house.ply \
//!     --box -12.2 2.6 -9.6 1.6 -1.9 3.4 --lift 1.62 --spacing 0.03
//! python3 scripts/splat/fetch_hm3d.py --example --semantics data/hm3d 00861-GLAQ4DNUx5U
//! python3 scripts/splat/hm3d_semantics.py \
//!     data/hm3d/00861-GLAQ4DNUx5U/GLAQ4DNUx5U.semantic.glb \
//!     data/hm3d/00861-GLAQ4DNUx5U/GLAQ4DNUx5U.semantic.txt data/house.ply \
//!     data/house_static.ply data/house_objects.ply data/house.json --lift 1.62
//! python3 scripts/fetch_go2.py data/example-robot-data
//! # here:
//! cargo run --release --example upstairs -- data/house.ply data/house.json \
//!     data/example-robot-data upstairs.gif "go to the bedroom upstairs"
//! ```

use glam::{DMat3, DMat4, DQuat, DVec2, DVec3};
use robot_foresight::ForecastSet;
use robot_mission::{floor_name, Building, Catalog, Mission, MissionPlan, SurfaceParams};
use robot_navigation::{HeightField, Splat, SplatScene, TerrainVehicle};

#[path = "support/urdf.rs"]
mod urdf;

const W: usize = 480;
const H: usize = 270;
const BIAS_M: f64 = 0.03;
const NEAR_CLIP_M: f64 = 1.0;
const FRAME_DT_S: f64 = 0.5;

const ORIGIN: DVec2 = DVec2::new(-12.2, -9.6);
const NX: usize = 296;
const NY: usize = 224;
const START: DVec3 = DVec3::new(-3.5, -2.0, 0.0);
/// Head room shown above the floor the robot is on (m).
const CUT_M: f64 = 1.5;

/// Go2 joint angles (thigh, calf) and base height, SRDF `standing`.
const STAND_POSE: (f64, f64, f64) = (0.785, -1.44, 0.342);

const LEG_COLOURS: [[f32; 3]; 3] = [[0.2, 0.95, 1.0], [1.0, 0.8, 0.15], [0.6, 1.0, 0.4]];
const LABEL: [f32; 3] = [1.0, 1.0, 1.0];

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
fn camera(plan: &MissionPlan, t: f64) -> Camera {
    let at = |t: f64| plan.position_at(t).map_or(DVec3::ZERO, |p| p.0);
    // Where the robot is, and its heading, smoothed over a few seconds.
    let centre = (0..=8).map(|k| at(t + 0.25 * f64::from(k))).sum::<DVec3>() / 9.0;
    let dir = (at(t + 3.0) - at((t - 1.0).max(0.0)))
        .truncate()
        .try_normalize()
        .unwrap_or(DVec2::NEG_Y);
    let back = std::env::var("SPLAT_BACK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3.1);
    let up = std::env::var("SPLAT_UP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3.6);
    Camera::look(
        centre - (dir * back).extend(0.0) + DVec3::Z * up,
        centre + (dir * 0.2).extend(0.0),
        62.0,
    )
}

#[allow(clippy::too_many_lines)]
fn draw_frame(
    splats: &[Splat],
    robot: &urdf::Robot,
    mission: &Mission,
    plan: &MissionPlan,
    text: &str,
    t: f64,
) -> Vec<u8> {
    let cam = camera(plan, t);
    let (at, leg) = plan.position_at(t).expect("plan");
    let floor_z = mission.building.floors[mission.building.floor_of(at.z)].z_m;
    // Cut away everything above the robot's head room.
    let cut = at.z.max(floor_z) + CUT_M;
    let shown: Vec<Splat> = splats.iter().filter(|s| s.mean.z < cut).copied().collect();
    let (rgb, depth) = render_splats(&shown, &cam);
    let mut cv = Canvas::new(rgb, depth);
    let field = &mission.levels[plan.legs[leg].floor].field;
    // Room names on the floor in view.
    let here = mission.building.floor_of(at.z);
    for r in mission.building.rooms.iter().filter(|r| {
        r.floor == here && !matches!(r.name.as_str(), "room" | "bathroom" | "stairwell")
    }) {
        let c = r.centre().extend(mission.building.floors[here].z_m + 0.05);
        if let Some((x, y, _)) = cam.project(c) {
            let name = r.name.to_ascii_uppercase();
            cv.text(x as i64 - 6 * name.len() as i64, y as i64 - 7, &name, LABEL);
        }
    }
    // The legs: done (faint) and to come (bright).
    for (i, l) in plan.legs.iter().enumerate() {
        let c = LEG_COLOURS[i % LEG_COLOURS.len()];
        for w in l.path.points.windows(2).zip(l.path.times_s.windows(2)) {
            let (p, ts) = w;
            if p[0].z > cut - 0.3 {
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
    let ahead = plan.position_at(t + 0.3).map_or(at, |p| p.0);
    let behind = plan.position_at((t - 0.3).max(0.0)).map_or(at, |p| p.0);
    let heading = (ahead - behind).truncate();
    let walked = t * 0.7;
    draw_go2(
        &mut cv,
        &cam,
        robot,
        field,
        at.truncate(),
        heading,
        walked / 0.32 * std::f64::consts::TAU,
        t < plan.end_s(),
    );
    let floors = &mission.building.floors;
    let where_label = if t >= plan.end_s() {
        format!("THERE: {}", plan.target.description.to_ascii_uppercase())
    } else if floors.iter().all(|f| (at.z - f.z_m).abs() > 0.3) {
        "STAIRS".to_string()
    } else {
        floor_name(here).to_ascii_uppercase()
    };
    let rows = 1 + plan.legs.len() as i64;
    cv.panel(6, 6, 468, 8 + 21 * rows);
    cv.text(14, 12, &text.to_ascii_uppercase(), [1.0; 3]);
    let clock = format!("{t:4.1}S");
    cv.text(
        W as i64 - 14 - 12 * clock.len() as i64,
        12,
        &clock,
        [1.0; 3],
    );
    for (i, l) in plan.legs.iter().enumerate() {
        let y = 12 + 21 * (i as i64 + 1);
        let c = LEG_COLOURS[i % LEG_COLOURS.len()];
        for dy in 3..11 {
            for dx in 0..18 {
                cv.blend(16 + dx, y + dy, 0.0, c, 1.0, false);
            }
        }
        let end = *l.path.times_s.last().expect("leg");
        let mark = if t >= end {
            "DONE"
        } else if i == leg {
            "NOW "
        } else {
            "    "
        };
        let words: String = l
            .description
            .to_ascii_uppercase()
            .replace("THE ", "")
            .replace(" ON FIRST FLOOR", "")
            .replace(" ON GROUND FLOOR", "");
        cv.text(42, y, &format!("{mark} {words}"), [0.95; 3]);
    }
    cv.panel(6, H as i64 - 30, 12 * where_label.len() as i64 + 20, 24);
    cv.text(16, H as i64 - 24, &where_label, [1.0; 3]);
    cv.bytes()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!("usage: upstairs HOUSE.ply HOUSE.json EXAMPLE_ROBOT_DATA OUT.gif [COMMAND]");
        std::process::exit(2);
    }
    let text = args
        .get(5)
        .map_or("go to the bedroom upstairs", String::as_str);
    let scene = SplatScene::from_ply_path(&args[1]).expect("splats");
    let catalog =
        Catalog::from_json(&std::fs::read_to_string(&args[2]).expect("catalog")).expect("json");
    let building = Building::from_catalog(&catalog).expect("building");
    println!(
        "{} floors, {} rooms, {} stairs",
        building.floors.len(),
        building.rooms.len(),
        building.stairs.len()
    );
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
    let plan = mission
        .plan(text, START, 0.0, &ForecastSet::empty(0.0))
        .expect("plan");
    println!("\"{text}\" -> {}", plan.target.description);
    for l in &plan.legs {
        println!(
            "  {}: until {:.1} s",
            l.description,
            l.path.times_s.last().expect("leg")
        );
    }
    let end = plan.end_s() + 2.0;
    let times: Vec<f64> = (0..)
        .map(|k| FRAME_DT_S * f64::from(k))
        .take_while(|t| *t <= end)
        .collect();
    if let Ok(list) = std::env::var("SPLAT_FRAMES") {
        for k in list.split(',').filter_map(|x| x.parse::<usize>().ok()) {
            let img = draw_frame(
                &scene.splats,
                &robot_model(&args[3]),
                &mission,
                &plan,
                text,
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
    let robot = robot_model(&args[3]);
    let images: Vec<Vec<u8>> = times
        .iter()
        .map(|t| draw_frame(&scene.splats, &robot, &mission, &plan, text, *t))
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
