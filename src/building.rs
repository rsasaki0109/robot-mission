//! Floors, rooms and stairs, inferred from a catalog.

use std::collections::BTreeMap;

use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::{Catalog, CatalogObject, Command, FloorQualifier, MissionError};

/// A floor of the building.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Floor {
    /// 0 for the lowest.
    pub index: usize,
    /// Height of its floor surface (m).
    pub z_m: f64,
}

/// A room: one of the scan's regions, named by what is in it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Room {
    /// The scan's region id.
    pub region: i64,
    /// "bedroom", "bathroom", "kitchen", "office", "living room", "dining
    /// room", "stairwell" or "room".
    pub name: String,
    /// The floor it is on.
    pub floor: usize,
    /// Its floor's extent, minimum corner (m).
    pub min: DVec2,
    /// Its floor's extent, maximum corner (m).
    pub max: DVec2,
}

impl Room {
    /// Centre of its floor (m).
    #[must_use]
    pub fn centre(&self) -> DVec2 {
        0.5 * (self.min + self.max)
    }
}

/// A flight of stairs between two floors.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stairs {
    /// The scan's object id.
    pub id: u64,
    /// Box corner, minimum (m).
    pub min: DVec3,
    /// Box corner, maximum (m).
    pub max: DVec3,
    /// The floor it starts from.
    pub lower: usize,
    /// The floor it leads to.
    pub upper: usize,
}

/// Where a lift stops: in front of its door on a floor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LiftStop {
    /// The floor.
    pub floor: usize,
    /// The middle of the door (m).
    pub door: DVec2,
}

/// What a command resolved to.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TargetKind {
    /// A room (by region id).
    Room(i64),
    /// An object (by object id).
    Object(u64),
    /// A floor ("go to the fifth floor"): its lift stop, or its largest
    /// patch of floor.
    Floor(usize),
    /// A point: where an errand was asked from ("bring me ...").
    Point,
}

/// A resolved goal: a room or an object on a floor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Target {
    /// Room or object.
    pub kind: TargetKind,
    /// "the bedroom on the first floor".
    pub description: String,
    /// The floor it is on.
    pub floor: usize,
    /// Where to head for: the room's centre or the object's (m). The
    /// planner stops at the nearest walkable point.
    pub point: DVec2,
}

/// Floors, rooms and stairs of a scanned building.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Building {
    /// Lowest first.
    pub floors: Vec<Floor>,
    /// Every region with a floor.
    pub rooms: Vec<Room>,
    /// Stairs between floors.
    pub stairs: Vec<Stairs>,
    /// Where the lift stops, one per floor it serves.
    pub lift_stops: Vec<LiftStop>,
    /// The catalog it was built from.
    pub objects: Vec<CatalogObject>,
}

fn is_floor(o: &CatalogObject) -> bool {
    o.category.eq_ignore_ascii_case("floor")
}

/// A room's name from the categories of what is in it.
fn room_name(categories: &[String]) -> &'static str {
    let has = |names: &[&str]| {
        categories
            .iter()
            .any(|c| names.iter().any(|n| c.eq_ignore_ascii_case(n)))
    };
    let count = |name: &str| {
        categories
            .iter()
            .filter(|c| c.eq_ignore_ascii_case(name))
            .count()
    };
    if has(&["stairs", "stair", "staircase"]) {
        "stairwell"
    } else if has(&["bed"]) {
        "bedroom"
    } else if has(&["toilet", "shower", "bathtub", "shower floor"]) {
        "bathroom"
    } else if has(&[
        "stove",
        "oven",
        "refrigerator",
        "fridge",
        "kitchen cabinet",
        "kitchen counter",
    ]) {
        "kitchen"
    } else if has(&["desk"]) {
        "office"
    } else if has(&["couch", "sofa"]) {
        "living room"
    } else if has(&["table", "dining table"]) && count("chair") >= 3 {
        "dining room"
    } else {
        "room"
    }
}

/// Ordinal name of a floor: "ground floor", "first floor", ...
#[must_use]
pub fn floor_name(index: usize) -> String {
    match index {
        0 => "ground floor".into(),
        1 => "first floor".into(),
        2 => "second floor".into(),
        3 => "third floor".into(),
        4 => "fourth floor".into(),
        5 => "fifth floor".into(),
        6 => "sixth floor".into(),
        7 => "seventh floor".into(),
        8 => "eighth floor".into(),
        9 => "ninth floor".into(),
        n => format!("floor {n}"),
    }
}

impl Building {
    /// Infers floors from the tops of the flat "floor" objects (levels more
    /// than 1 m apart), rooms from regions with a floor, and stairs from
    /// "stairs" objects spanning two floors.
    ///
    /// # Errors
    ///
    /// [`MissionError::Invalid`] if the catalog has no floor.
    pub fn from_catalog(catalog: &Catalog) -> Result<Self, MissionError> {
        // Floor levels: tops of flat floor patches, weighted by area.
        let mut tops: Vec<(f64, f64)> = catalog
            .objects
            .iter()
            .filter(|o| is_floor(o) && o.max.z - o.min.z < 0.3)
            .map(|o| (o.max.z, (o.max.x - o.min.x) * (o.max.y - o.min.y)))
            .collect();
        if tops.is_empty() {
            return Err(MissionError::Invalid("no floor objects".into()));
        }
        tops.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut levels: Vec<(f64, f64)> = Vec::new(); // (weighted sum z, weight)
        for (z, w) in tops {
            match levels.last_mut() {
                Some((sz, sw)) if z - *sz / *sw < 1.0 => {
                    *sz += z * w;
                    *sw += w;
                }
                _ => levels.push((z * w, w)),
            }
        }
        // A floor has at least 8 m² of floor; smaller levels are half
        // landings between flights of stairs.
        if levels.iter().any(|(_, w)| *w >= 8.0) {
            levels.retain(|(_, w)| *w >= 8.0);
        }
        let floors: Vec<Floor> = levels
            .iter()
            .enumerate()
            .map(|(index, (sz, sw))| Floor {
                index,
                z_m: sz / sw,
            })
            .collect();
        let floor_of = |z: f64| {
            floors
                .iter()
                .min_by(|a, b| (a.z_m - z).abs().total_cmp(&(b.z_m - z).abs()))
                .map_or(0, |f| f.index)
        };
        let mut by_region: BTreeMap<i64, Vec<&CatalogObject>> = BTreeMap::new();
        for o in &catalog.objects {
            by_region.entry(o.region).or_default().push(o);
        }
        let rooms = by_region
            .iter()
            .filter_map(|(region, objs)| {
                let floor_objs: Vec<&&CatalogObject> = objs
                    .iter()
                    .filter(|o| is_floor(o) && o.max.z - o.min.z < 0.3)
                    .collect();
                let first = floor_objs.first()?;
                let (mut min, mut max) = (first.min.truncate(), first.max.truncate());
                for o in &floor_objs {
                    min = min.min(o.min.truncate());
                    max = max.max(o.max.truncate());
                }
                let categories: Vec<String> = objs.iter().map(|o| o.category.clone()).collect();
                Some(Room {
                    region: *region,
                    name: room_name(&categories).into(),
                    floor: floor_of(first.max.z),
                    min,
                    max,
                })
            })
            .collect();
        let stairs = catalog
            .objects
            .iter()
            .filter(|o| {
                let c = o.category.to_ascii_lowercase();
                c == "stairs" || c == "stair" || c == "staircase"
            })
            .filter_map(|o| {
                let (lower, upper) = (floor_of(o.min.z), floor_of(o.max.z));
                (upper > lower).then_some(Stairs {
                    id: o.id,
                    min: o.min,
                    max: o.max,
                    lower,
                    upper,
                })
            })
            .collect();
        // Lift doors: a door is about 2.1 m tall, so its floor is the one
        // 2.1 m below its top (scan segments of a shaft's doors can run
        // down the shaft); the doors of one shaft share their place, the
        // median of theirs.
        let doors: Vec<&CatalogObject> = catalog
            .objects
            .iter()
            .filter(|o| {
                let c = o.category.to_ascii_lowercase();
                c == "elevator door" || c == "lift door" || c == "elevator"
            })
            .collect();
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v.get(v.len() / 2).copied().unwrap_or(0.0)
        };
        let door_xy = DVec2::new(
            median(doors.iter().map(|o| 0.5 * (o.min.x + o.max.x)).collect()),
            median(doors.iter().map(|o| 0.5 * (o.min.y + o.max.y)).collect()),
        );
        let mut lift_stops: Vec<LiftStop> = doors
            .iter()
            .map(|o| floor_of(o.max.z - 2.1))
            .filter(|f| (floors[*f].z_m - 0.0).is_finite())
            .map(|floor| LiftStop {
                floor,
                door: door_xy,
            })
            .collect();
        lift_stops.sort_by_key(|s| s.floor);
        lift_stops.dedup_by_key(|s| s.floor);
        Ok(Self {
            floors,
            rooms,
            stairs,
            lift_stops,
            objects: catalog.objects.clone(),
        })
    }

    /// The floor whose level is nearest `z`.
    #[must_use]
    pub fn floor_of(&self, z: f64) -> usize {
        self.floors
            .iter()
            .min_by(|a, b| (a.z_m - z).abs().total_cmp(&(b.z_m - z).abs()))
            .map_or(0, |f| f.index)
    }

    /// The floor an object at height `z` stands on: the highest floor not
    /// more than 0.3 m above it (an object on a high shelf is still on the
    /// floor below).
    #[must_use]
    pub fn floor_under(&self, z: f64) -> usize {
        self.floors
            .iter()
            .filter(|f| f.z_m <= z + 0.3)
            .max_by(|a, b| a.z_m.total_cmp(&b.z_m))
            .map_or_else(|| self.floor_of(z), |f| f.index)
    }

    /// The room or object a command names, on the floors it allows, nearest
    /// to `from` (a floor change counts as 10 m). Rooms are matched by
    /// name, objects by category.
    ///
    /// # Errors
    ///
    /// [`MissionError::NoMatch`] if nothing matches.
    pub fn resolve(&self, command: &Command, from: DVec3) -> Result<Target, MissionError> {
        self.candidates(command, from)
            .into_iter()
            .next()
            .ok_or_else(|| MissionError::NoMatch(command.target.clone()))
    }

    /// Every room or object a command names on the floors it allows,
    /// nearest first (a floor change counts as 10 m).
    #[must_use]
    pub fn candidates(&self, command: &Command, from: DVec3) -> Vec<Target> {
        let here = self.floor_of(from.z);
        let allowed = |floor: usize| match command.floor {
            FloorQualifier::Any => true,
            FloorQualifier::Up => floor > here,
            FloorQualifier::Down => floor < here,
            FloorQualifier::Floor(n) => floor == n,
        };
        let cost = |p: DVec2, floor: usize| {
            p.distance(from.truncate()) + 10.0 * (floor as f64 - here as f64).abs()
        };
        let want = command.target.as_str();
        if want == crate::language::FLOOR_TARGET {
            return self
                .floors
                .iter()
                .filter(|f| allowed(f.index))
                .map(|f| Target {
                    kind: TargetKind::Floor(f.index),
                    description: format!("the {}", floor_name(f.index)),
                    floor: f.index,
                    point: self.floor_point(f.index),
                })
                .collect();
        }
        let rooms = self
            .rooms
            .iter()
            .filter(|r| r.name == want && allowed(r.floor))
            .map(|r| {
                (
                    cost(r.centre(), r.floor),
                    Target {
                        kind: TargetKind::Room(r.region),
                        description: format!("the {} on the {}", r.name, floor_name(r.floor)),
                        floor: r.floor,
                        point: r.centre(),
                    },
                )
            });
        let objects = self
            .objects
            .iter()
            .filter(|o| o.category.eq_ignore_ascii_case(want))
            .map(|o| (o, self.floor_under(o.min.z)))
            .filter(|(_, f)| allowed(*f))
            .map(|(o, f)| {
                (
                    cost(o.centre().truncate(), f),
                    Target {
                        kind: TargetKind::Object(o.id),
                        description: format!("the {} on the {}", o.category, floor_name(f)),
                        floor: f,
                        point: o.centre().truncate(),
                    },
                )
            });
        let mut all: Vec<(f64, Target)> = rooms.chain(objects).collect();
        // "in the kitchen": inside a room of that name on the same floor.
        if let Some(room) = &command.in_room {
            all.retain(|(_, t)| {
                self.rooms.iter().any(|r| {
                    &r.name == room
                        && r.floor == t.floor
                        && t.point.x >= r.min.x
                        && t.point.x <= r.max.x
                        && t.point.y >= r.min.y
                        && t.point.y <= r.max.y
                })
            });
        }
        // "near the desk": ranked by distance to the nearest such object
        // on the same floor, instead of to the robot.
        if let Some(anchor) = &command.near {
            let anchors: Vec<(DVec2, usize)> = self
                .objects
                .iter()
                .filter(|o| o.category.eq_ignore_ascii_case(anchor))
                .map(|o| (o.centre().truncate(), self.floor_under(o.min.z)))
                .collect();
            all = all
                .into_iter()
                .filter_map(|(_, t)| {
                    anchors
                        .iter()
                        .filter(|(_, f)| *f == t.floor)
                        .map(|(p, _)| p.distance(t.point))
                        .min_by(f64::total_cmp)
                        .map(|d| (d, t))
                })
                .collect();
        }
        all.sort_by(|a, b| a.0.total_cmp(&b.0));
        let all: Vec<(f64, Target)> = all.into_iter().skip(command.ordinal).collect();
        all.into_iter().map(|(_, t)| t).collect()
    }

    /// Where on a floor to go for "the floor": its lift stop, else the
    /// centre of its largest patch of floor.
    #[must_use]
    pub fn floor_point(&self, floor: usize) -> DVec2 {
        if let Some(stop) = self.lift_stops.iter().find(|s| s.floor == floor) {
            return stop.door;
        }
        let z = self.floors[floor].z_m;
        self.objects
            .iter()
            .filter(|o| is_floor(o) && (o.max.z - z).abs() < 0.3)
            .max_by(|a, b| {
                let area = |o: &CatalogObject| (o.max.x - o.min.x) * (o.max.y - o.min.y);
                area(a).total_cmp(&area(b))
            })
            .map_or(DVec2::ZERO, |o| o.centre().truncate())
    }

    /// The room with this region id.
    #[must_use]
    pub fn room(&self, region: i64) -> Option<&Room> {
        self.rooms.iter().find(|r| r.region == region)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse_command;

    fn obj(id: u64, category: &str, region: i64, min: [f64; 3], max: [f64; 3]) -> CatalogObject {
        CatalogObject {
            id,
            category: category.into(),
            region,
            min: DVec3::from_array(min),
            max: DVec3::from_array(max),
        }
    }

    /// Two floors: a living room downstairs, a bedroom and an office up.
    fn house() -> Building {
        let c = Catalog {
            objects: vec![
                obj(1, "floor", 1, [0.0, 0.0, -0.02], [6.0, 4.0, 0.0]),
                obj(2, "couch", 1, [1.0, 1.0, 0.0], [3.0, 2.0, 0.8]),
                obj(3, "stairs", 2, [6.0, 0.0, 0.0], [7.0, 4.0, 2.8]),
                obj(4, "floor", 3, [0.0, 0.0, 2.78], [3.0, 4.0, 2.8]),
                obj(5, "bed", 3, [0.5, 0.5, 2.8], [2.5, 2.5, 3.4]),
                obj(6, "floor", 4, [3.0, 0.0, 2.78], [6.0, 4.0, 2.82]),
                obj(7, "desk", 4, [4.0, 3.0, 2.8], [5.0, 3.6, 3.5]),
                obj(8, "book", 1, [0.2, 0.2, 2.0], [0.4, 0.4, 2.2]),
            ],
        };
        Building::from_catalog(&c).unwrap()
    }

    #[test]
    fn floors_rooms_and_stairs() {
        let b = house();
        assert_eq!(b.floors.len(), 2);
        assert!((b.floors[1].z_m - 2.8).abs() < 0.05);
        let names: Vec<(&str, usize)> =
            b.rooms.iter().map(|r| (r.name.as_str(), r.floor)).collect();
        assert_eq!(
            names,
            vec![("living room", 0), ("bedroom", 1), ("office", 1)]
        );
        assert_eq!(b.stairs.len(), 1);
        assert_eq!((b.stairs[0].lower, b.stairs[0].upper), (0, 1));
    }

    #[test]
    fn resolves_rooms_and_objects_with_floor_words() {
        let b = house();
        let from = DVec3::new(1.0, 3.0, 0.0);
        let t = b
            .resolve(&parse_command("go to the bedroom upstairs").unwrap(), from)
            .unwrap();
        assert_eq!(t.kind, TargetKind::Room(3));
        assert_eq!(t.description, "the bedroom on the first floor");
        let t = b
            .resolve(&parse_command("go to the desk").unwrap(), from)
            .unwrap();
        assert_eq!(t.kind, TargetKind::Object(7));
        assert!(b
            .resolve(
                &parse_command("go to the bedroom downstairs").unwrap(),
                from
            )
            .is_err());
        // A book on a high shelf downstairs is nearer the floor above in
        // height, but it is on the ground floor.
        assert_eq!(b.floor_under(2.0), 0);
        let t = b
            .resolve(&parse_command("go to the book").unwrap(), from)
            .unwrap();
        assert_eq!((t.kind, t.floor), (TargetKind::Object(8), 0));
    }
}
