//! Plans commands in words in a scanned house and prints what each resolves
//! to and how long each leg takes; no rendering.
//!
//! ```bash
//! cargo run --release --example ask -- data/house.ply data/house.json \
//!     "go to the second bedroom upstairs" \
//!     "take me to the table in the kitchen" \
//!     "go to the kitchen, then the bedroom upstairs" \
//!     "bring me the book from upstairs"
//! # words the grammar does not know, read by Claude:
//! ANTHROPIC_API_KEY=... cargo run --release --example ask --features llm -- \
//!     data/house.ply data/house.json \
//!     "could you pop upstairs and grab me something to read from the kids' room"
//! ```

use glam::{DVec2, DVec3};
use robot_foresight::ForecastSet;
use robot_mission::{Building, Catalog, Mission, SurfaceParams};
use robot_navigation::{SplatScene, TerrainVehicle};

/// A number from the environment, for other scans than the default house.
fn env(key: &str, default: f64) -> f64 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: ask HOUSE.ply HOUSE.json COMMAND...");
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
    #[cfg(feature = "llm")]
    let parser = robot_mission::llm::ClaudeParser::from_env().ok();
    for text in &args[3..] {
        println!("\"{text}\"");
        // Words the grammar does not know: ask Claude (with the `llm`
        // feature and ANTHROPIC_API_KEY set).
        #[cfg(feature = "llm")]
        if let Some(p) = &parser {
            let v = robot_mission::llm::Vocabulary::of(&mission.building);
            let grammar = robot_mission::llm::parse_steps(text);
            if !grammar.as_ref().is_ok_and(|s| v.knows(s)) {
                match p.steps(text, &v) {
                    Ok(steps) => {
                        for step in steps {
                            println!("  (Claude) {step:?}");
                            let planned = match step {
                                robot_mission::llm::Step::Go(c) => mission
                                    .plan_parsed(c, start, 0.0, &ForecastSet::empty(0.0))
                                    .map(|p| {
                                        format!("{} at {:.1} s", p.target.description, p.end_s())
                                    }),
                                robot_mission::llm::Step::Fetch(e) => mission
                                    .plan_errand_parsed(
                                        e,
                                        start,
                                        0.0,
                                        &ForecastSet::empty(0.0),
                                        3.0,
                                    )
                                    .map(|e| {
                                        format!(
                                            "{}, then {}, done {:.1} s",
                                            e.fetch.target.description,
                                            e.carry.target.description,
                                            e.end_s()
                                        )
                                    }),
                            };
                            match planned {
                                Ok(s) => println!("  -> {s}"),
                                Err(e) => println!("  !! {e}"),
                            }
                        }
                    }
                    Err(e) => println!("  !! {e}"),
                }
                continue;
            }
        }
        if robot_mission::parse_errand(text).is_ok() {
            match mission.plan_errand(text, start, 0.0, &ForecastSet::empty(0.0), 3.0) {
                Ok(e) => println!(
                    "  -> {} at {:.1} s, picked up by {:.1} s, {} at {:.1} s, done {:.1} s",
                    e.fetch.target.description,
                    e.fetch.end_s(),
                    e.pick_s.1,
                    e.carry.target.description,
                    e.carry.end_s(),
                    e.end_s()
                ),
                Err(e) => println!("  !! {e}"),
            }
            continue;
        }
        match mission.plan_text(text, start, 0.0, &ForecastSet::empty(0.0)) {
            Ok(plans) => {
                for p in plans {
                    for r in &p.rides {
                        println!(
                            "     lift {} -> {}: called {:.1} s, in {:.1} s, out {:.1} s",
                            r.from, r.to, r.called_s, r.board_s, r.off_s
                        );
                    }
                    println!(
                        "  -> {} ({:.1}, {:.1}), {} leg(s), there at {:.1} s{}",
                        p.target.description,
                        p.target.point.x,
                        p.target.point.y,
                        p.legs.len(),
                        p.end_s(),
                        p.alternative
                            .as_ref()
                            .map_or(String::new(), |a| format!(" ({a})"))
                            + &if p.skipped.is_empty() {
                                String::new()
                            } else {
                                format!("; skipped {:?}", p.skipped)
                            }
                    );
                }
            }
            Err(e) => println!("  !! {e}"),
        }
    }
}
