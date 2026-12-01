//! robot-mission as a ROS 2 node: commands in words in, timed 3D paths out.
//!
//! - Subscribes `/mission/command` (`std_msgs/String`): "go to the bedroom
//!   upstairs", "bring me the book from upstairs", "go to the kitchen, then
//!   the bedroom upstairs". With the `llm` feature and `ANTHROPIC_API_KEY`,
//!   words the grammar does not know are read by Claude (`robot_mission::llm`).
//! - Publishes `/mission/path` (`nav_msgs/Path`, frame `map`): every leg of
//!   every step, across floors (z is the height of the ground walked on).
//!   Each pose's stamp is when the robot is planned to be there, so the
//!   path is also the schedule: waits at the stairs, lift rides, stops to
//!   pick up and hand over are poses that repeat a position at later times.
//! - Publishes `/mission/status` (`std_msgs/String`): one line per step,
//!   or the error.
//! - The next command is planned from where the last plan ended.
//!
//! It speaks DDS through `ros2-client` (pure Rust, no ROS installation),
//! with ROS 2's topic naming and message layouts, so `ros2 topic pub` and
//! a Nav2 or RViz subscriber see it as a ROS 2 node. A path follower (Nav2's
//! controller server, or a legged robot's own) is downstream of it; this
//! node plans, it does not drive.
//!
//! ```bash
//! cargo run --release --example ros2_node --features ros2 -- \
//!     data/house.ply data/house.json
//! # elsewhere, with ROS 2:
//! ros2 topic echo /mission/status
//! ros2 topic pub --times 1 -w 1 /mission/command std_msgs/msg/String \
//!     "{data: 'bring me the book from upstairs'}"
//! # without ROS 2: the node talks to a second node in the same process
//! cargo run --release --example ros2_node --features ros2 -- \
//!     data/house.ply data/house.json --self-test
//! ```

use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use glam::{DVec2, DVec3};
use robot_foresight::ForecastSet;
use robot_mission::llm::Step;
#[cfg(not(feature = "llm"))]
use robot_mission::llm::{parse_steps, Vocabulary};
use robot_mission::{Building, Catalog, Mission, MissionError, SurfaceParams};
use robot_navigation::{SplatScene, TerrainVehicle};
use ros2_client::builtin_interfaces::Time;
use ros2_client::{
    Context, MessageTypeName, Name, Node, NodeName, NodeOptions, Publisher, QosProfile,
    Subscription,
};
use serde::{Deserialize, Serialize};

// ROS 2 message layouts (CDR), field for field.

/// `std_msgs/Header`.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Header {
    stamp: Time,
    frame_id: String,
}

/// `geometry_msgs/Point`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct Point {
    x: f64,
    y: f64,
    z: f64,
}

/// `geometry_msgs/Quaternion`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct Quaternion {
    x: f64,
    y: f64,
    z: f64,
    w: f64,
}

/// `geometry_msgs/Pose`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct Pose {
    position: Point,
    orientation: Quaternion,
}

/// `geometry_msgs/PoseStamped`.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct PoseStamped {
    header: Header,
    pose: Pose,
}

/// `nav_msgs/Path`.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Path {
    header: Header,
    poses: Vec<PoseStamped>,
}

/// `std_msgs/String`: a struct of one string is laid out as the string.
type RosString = String;

/// Timed points, and one status line per step.
type Planned = (Vec<(f64, DVec3)>, Vec<String>);

const FRAME: &str = "map";
const HANDLE_S: f64 = 3.0;

fn env(key: &str, default: f64) -> f64 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn qos() -> QosProfile {
    use ros2_client::qos::{Durability, History, WhenFull};
    QosProfile::publisher_default()
        .reliability_reliable(WhenFull::DEFAULT)
        .durability(Durability::Volatile)
        .history(History::KeepLast { depth: 10 })
}

fn node(context: &Context, name: &str) -> Node {
    context
        .new_node(
            NodeName::new("/", name).expect("node name"),
            NodeOptions::new().enable_rosout(true),
        )
        .expect("node")
}

fn topic(node: &mut Node, name: &str, pkg: &str, ty: &str) -> ros2_client::dds::rustdds::Topic {
    node.create_topic(
        &Name::new("/mission", name).expect("topic name"),
        MessageTypeName::new(pkg, ty),
        &qos(),
    )
    .expect("topic")
}

/// Seconds since the epoch, now.
fn now_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

fn stamp(t_s: f64) -> Time {
    Time::from_nanos((t_s * 1e9) as i64)
}

/// Timed points of every step, in plan time from 0, and one status line
/// per step.
fn plan_steps(mission: &Mission, steps: Vec<Step>, start: DVec3) -> Result<Planned, MissionError> {
    let forecast = ForecastSet::empty(0.0);
    let (mut at, mut t) = (start, 0.0);
    let (mut points, mut lines) = (Vec::new(), Vec::new());
    let take = |points: &mut Vec<(f64, DVec3)>, legs: &[robot_mission::Leg]| {
        for leg in legs {
            points.extend(
                leg.path
                    .times_s
                    .iter()
                    .copied()
                    .zip(leg.path.points.iter().copied()),
            );
        }
    };
    for step in steps {
        match step {
            Step::Go(command) => {
                let plan = mission.plan_parsed(command, at, t, &forecast)?;
                take(&mut points, &plan.legs);
                lines.push(format!(
                    "go: {} by {:.1} s{}",
                    plan.target.description,
                    plan.end_s(),
                    plan.alternative
                        .as_ref()
                        .map_or(String::new(), |a| format!(" ({a})"))
                ));
                at = plan.end_point().unwrap_or(at);
                t = plan.end_s();
            }
            Step::Fetch(errand) => {
                let e = mission.plan_errand_parsed(errand, at, t, &forecast, HANDLE_S)?;
                take(&mut points, &e.fetch.legs);
                take(&mut points, &e.carry.legs);
                lines.push(format!(
                    "fetch: {} (picked up {:.1}-{:.1} s), {} (handed over {:.1}-{:.1} s)",
                    e.fetch.target.description,
                    e.pick_s.0,
                    e.pick_s.1,
                    e.carry.target.description,
                    e.drop_s.0,
                    e.drop_s.1
                ));
                at = e.carry.end_point().unwrap_or(at);
                t = e.end_s();
                // Stand while handing over.
                points.push((t, at));
            }
        }
    }
    Ok((points, lines))
}

/// A `nav_msgs/Path` of timed points, starting at `t0_s` (epoch seconds),
/// each pose facing the way to the next point.
fn path_message(points: &[(f64, DVec3)], t0_s: f64) -> Path {
    let header = |t: f64| Header {
        stamp: stamp(t),
        frame_id: FRAME.into(),
    };
    let mut yaw = 0.0;
    let poses = points
        .iter()
        .enumerate()
        .map(|(i, (t, p))| {
            if let Some((_, q)) = points[i + 1..]
                .iter()
                .find(|(_, q)| q.truncate().distance(p.truncate()) > 1e-3)
            {
                let d: DVec2 = (*q - *p).truncate();
                yaw = d.y.atan2(d.x);
            }
            PoseStamped {
                header: header(t0_s + t),
                pose: Pose {
                    position: Point {
                        x: p.x,
                        y: p.y,
                        z: p.z,
                    },
                    orientation: Quaternion {
                        x: 0.0,
                        y: 0.0,
                        z: (yaw / 2.0).sin(),
                        w: (yaw / 2.0).cos(),
                    },
                },
            }
        })
        .collect();
    Path {
        header: header(t0_s),
        poses,
    }
}

/// The steps of `text`: the grammar, or Claude for words it does not know
/// (with the `llm` feature and a key).
fn steps_of(text: &str, mission: &Mission) -> Result<Vec<Step>, MissionError> {
    #[cfg(feature = "llm")]
    {
        let parser = robot_mission::llm::ClaudeParser::from_env().ok();
        robot_mission::llm::interpret(text, &mission.building, parser.as_ref())
    }
    #[cfg(not(feature = "llm"))]
    {
        let steps = parse_steps(text)?;
        if Vocabulary::of(&mission.building).knows(&steps) {
            Ok(steps)
        } else {
            Err(MissionError::Parse(format!(
                "\"{text}\": words this building does not have (the llm feature reads those)"
            )))
        }
    }
}

struct MissionNode {
    commands: Subscription<RosString>,
    path: Publisher<Path>,
    status: Publisher<RosString>,
    at: DVec3,
}

impl MissionNode {
    fn new(node: &mut Node, start: DVec3) -> Self {
        let command = topic(node, "command", "std_msgs", "String");
        let path = topic(node, "path", "nav_msgs", "Path");
        let status = topic(node, "status", "std_msgs", "String");
        Self {
            commands: node.create_subscription(&command, None).expect("sub"),
            path: node.create_publisher(&path, None).expect("pub"),
            status: node.create_publisher(&status, None).expect("pub"),
            at: start,
        }
    }

    /// Handles every command that has arrived; returns how many.
    fn spin_once(&mut self, mission: &Mission) -> usize {
        let mut n = 0;
        while let Ok(Some((text, _))) = self.commands.take() {
            n += 1;
            println!("command: \"{text}\"");
            let t0 = now_s();
            let reply =
                steps_of(&text, mission).and_then(|steps| plan_steps(mission, steps, self.at));
            match reply {
                Ok((points, lines)) => {
                    if let Some((_, end)) = points.last() {
                        self.at = *end;
                    }
                    let msg = path_message(&points, t0);
                    println!("  path: {} poses; {}", msg.poses.len(), lines.join("; "));
                    let _ = self.path.publish(msg);
                    let _ = self.status.publish(lines.join("\n"));
                }
                Err(e) => {
                    println!("  error: {e}");
                    let _ = self.status.publish(format!("error: {e}"));
                }
            }
        }
        n
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: ros2_node HOUSE.ply HOUSE.json [--self-test]");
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
        DVec2::new(env("ASK_X0", -12.2), env("ASK_Y0", -9.6)),
        env("ASK_NX", 296.0) as usize,
        env("ASK_NY", 224.0) as usize,
        &SurfaceParams::quadruped(),
        vehicle,
    )
    .expect("mission");
    let start = DVec3::new(env("ASK_SX", -3.5), env("ASK_SY", -2.0), env("ASK_SZ", 0.0));
    let context = Context::new().expect("ROS 2 context");
    let mut node = node(&context, "robot_mission");
    let mut me = MissionNode::new(&mut node, start);
    println!("robot_mission: listening on /mission/command");
    if !args.iter().any(|a| a == "--self-test") {
        loop {
            if me.spin_once(&mission) == 0 {
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    }
    // Self-test: a second node, as `ros2 topic pub` and `ros2 topic echo`
    // would be, sends commands and waits for each path and status.
    let mut other = node_named(&context, "mission_tester");
    let command = topic(&mut other, "command", "std_msgs", "String");
    let path = topic(&mut other, "path", "nav_msgs", "Path");
    let status = topic(&mut other, "status", "std_msgs", "String");
    let send: Publisher<RosString> = other.create_publisher(&command, None).expect("pub");
    let paths: Subscription<Path> = other.create_subscription(&path, None).expect("sub");
    let statuses: Subscription<RosString> = other.create_subscription(&status, None).expect("sub");
    for text in [
        "bring me the book from upstairs",
        "go to the bedroom upstairs",
        "go to the garage",
    ] {
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut sent_at = Instant::now() - Duration::from_secs(10);
        let (mut got_path, mut got_status) = (None, None);
        while Instant::now() < deadline && got_status.is_none() {
            // Until the nodes have found each other, resend.
            if sent_at.elapsed() > Duration::from_secs(2) {
                let _ = send.publish(text.to_string());
                sent_at = Instant::now();
            }
            me.spin_once(&mission);
            if let Ok(Some((p, _))) = paths.take() {
                got_path = Some(p);
            }
            if let Ok(Some((s, _))) = statuses.take() {
                got_status = Some(s);
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        // Drain duplicates sent before the first was answered.
        std::thread::sleep(Duration::from_millis(300));
        me.spin_once(&mission);
        while let Ok(Some(_)) = paths.take() {}
        while let Ok(Some(_)) = statuses.take() {}
        let status = got_status.expect("no status within 60 s: DDS discovery failed?");
        println!(
            "tester: \"{text}\" -> status \"{}\"",
            status.replace('\n', " | ")
        );
        if let Some(p) = got_path {
            let (a, b) = (&p.poses[0], &p.poses[p.poses.len() - 1]);
            let secs = |h: &Header| ros2_client::ROSTime::from(h.stamp).to_nanos() as f64 * 1e-9;
            println!(
                "tester: path of {} poses, from ({:.1}, {:.1}, {:.1}) to ({:.1}, {:.1}, {:.1}) over {:.1} s",
                p.poses.len(),
                a.pose.position.x,
                a.pose.position.y,
                a.pose.position.z,
                b.pose.position.x,
                b.pose.position.y,
                b.pose.position.z,
                secs(&b.header) - secs(&a.header)
            );
        }
    }
}

fn node_named(context: &Context, name: &str) -> Node {
    node(context, name)
}
