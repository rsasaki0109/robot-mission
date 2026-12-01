//! The mission layer over [`robot_navigation`]: from "go to the bedroom
//! upstairs" to timed paths, floor by floor.
//!
//! A navigator plans between coordinates on one map. A mission says where
//! to go in words, in a building with several floors. This crate fills the
//! gap:
//!
//! - [`Catalog`] reads a scan's annotated objects (category, region,
//!   bounding box), as written by robot-navigation's
//!   `scripts/splat/hm3d_semantics.py` for HM3D scans.
//! - [`Building`] infers the floors (from the floor surfaces), the rooms
//!   (regions, named by what is in them: a bed makes a bedroom) and the
//!   stairs between floors.
//! - [`parse_command`] turns "go to the bedroom upstairs" into a target and
//!   a floor qualifier; [`Building::resolve`] picks the room or object.
//! - [`walkable_surface`] grows the surface a legged robot can walk on from
//!   a seed, over the up-facing splats of a scan, step by step, with
//!   headroom: one [`robot_navigation::HeightField`] per floor, stairs
//!   included, although the floors lie above one another.
//! - [`Door`]s are quasi-static obstacles a robot can open:
//!   [`Mission::door_closing`] finds how a door scanned open closes, and
//!   [`MissionPlan::open_doors`] adds a stop to open each closed door a
//!   plan passes through.
//! - [`parse_errand`] and [`Mission::plan_errand`] fetch and carry: "bring
//!   me the book from upstairs" is a plan to the nearest book the robot can
//!   carry and reach, a stop to pick it up, the way back, and a stop to hand
//!   it over ([`ErrandPlan`]).
//! - [`llm`]: words the grammar does not know ("grab me something to read
//!   from the kids' room"), rewritten by Claude into the same commands and
//!   errands, limited to the building's own rooms and objects and checked
//!   against them (sending the request needs the `llm` feature).
//! - [`Mission`] plans the legs: to the stairs on one floor, up them, on to
//!   the goal on the next, each with robot-navigation's
//!   [`robot_navigation::TerrainSpaceTimeAstar`].

// The `ros2` feature is for examples/ros2_node.rs.
#[cfg(feature = "ros2")]
use ros2_client as _;

mod building;
mod catalog;
mod door;
mod language;
pub mod llm;
mod mission;
mod surface;

pub use building::{floor_name, Building, Floor, LiftStop, Room, Stairs, Target, TargetKind};
pub use catalog::{Catalog, CatalogObject};
pub use door::{first_crossing, Door};
pub use language::{
    parse_command, parse_errand, split_sequence, Command, Deliver, Errand, FloorQualifier,
};
pub use mission::{
    ErrandPlan, Leg, Level, Lift, Mission, MissionPlan, Opening, Ride, Via, MAX_ITEM_M, REACH_M,
};
pub use surface::{walkable_surface, Seed, SurfaceGrid, SurfaceParams};

/// Errors of the mission layer.
#[derive(Debug, thiserror::Error)]
pub enum MissionError {
    /// The command could not be understood.
    #[error("cannot parse command: {0}")]
    Parse(String),
    /// Nothing in the building matches the command.
    #[error("no match: {0}")]
    NoMatch(String),
    /// Bad input data.
    #[error("invalid input: {0}")]
    Invalid(String),
    /// A leg could not be planned.
    #[error("no plan: {0}")]
    NoPlan(String),
}
