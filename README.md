# robot-mission

The mission layer over [robot-navigation](https://github.com/rsasaki0109/robot-navigation):
from "go to the bedroom upstairs" to timed paths, floor by floor, in a scanned
building.

<p align="center"><img src="docs/media/door_upstairs.gif" width="100%" alt="A Unitree Go2 told to go to the bedroom upstairs waits at the foot of the stairs for a person coming down, climbs, and opens the shut bedroom door with an arm on its back"></p>

**"Go to the bedroom upstairs."** A real two-storey house (a Matterport scan
from HM3D, with its semantic annotations); the robot is given words, not a
coordinate. The mission layer finds the floors, names the rooms by what is
in them and picks the nearest bedroom upstairs. Someone is coming down the
stairs, so it waits at the foot (legs planned in space and time around the
forecast person). The bedroom door, open in the scan, is shut today: the
robot opens it with an arm on its back (inverse kinematics,
robot-manipulation) and walks in. A costmap sees a wall.

<table>
<tr>
<td width="50%"><img src="docs/media/replan.gif" width="100%" alt="The robot sees the bedroom door shut, finds that bedroom shut in, and replans to the other bedroom upstairs while a costmap robot spins at the door"></td>
<td width="50%"><img src="docs/media/lift.gif" width="100%" alt="A Go2 calls a lift, rides it four floors up in a real apartment building and steps out"></td>
</tr>
<tr>
<td><b>When the map is wrong.</b> No arm this time. The robot sees the
bedroom door shut, regrows the floor with it closed, finds that bedroom
shut in and plans the same words again: the next bedroom upstairs. A
costmap robot handed the first bedroom's coordinates runs its recoveries
(grey) and fails.</td>
<td><b>"Take the lift to the fifth floor."</b> An apartment building's
lift lobby, five floors (HM3D 00803). The mission layer finds the lift's
stops from the scan's lift doors, calls the car, rides and gets out in
33.5 s; by the turning stairs it would take 86 s. One map per floor, as a
costmap navigator has, cannot do this.</td>
</tr>
<tr>
<td><img src="docs/media/two_robots.gif" width="100%" alt="Two robots with different missions sharing one staircase: one waits upstairs while the other climbs"></td>
<td><img src="docs/media/upstairs.gif" width="100%" alt="The Go2 crossing the ground floor, climbing the stairs and walking to the bedroom on the first floor"></td>
</tr>
<tr>
<td><b>Two robots, task sequences.</b> A: "go to the kitchen", then "go to
the bedroom upstairs". B, upstairs: "go to the living room". The stairs are
one robot wide; B is planned against A's plan as a reservation and waits
upstairs until A is up. Planned alone (grey), B meets A head-on on the
stairs at 13.6 s.</td>
<td><b>Floors, rooms, stairs from the scan.</b> The plain case: across the
ground floor, up the stairs, across the first floor to the bedroom, 33 s.
The view is cut away above the floor the robot is on.</td>
</tr>
<tr>
<td><img src="docs/media/lift_share.gif" width="100%" alt="Two robots in a lift lobby: A takes the lift to the fifth floor, B takes the turning stairs to the second floor rather than wait for the car"></td>
<td><img src="docs/media/errand.gif" width="100%" alt="A Go2 with an arm goes upstairs, picks a book off a shelf in the office, carries it down on its back and holds it out to the person who asked"></td>
</tr>
<tr>
<td><b>One lift, two robots.</b> A books the car to the fifth floor. B,
for the second floor, would wait for it to come back (63 s), so it takes
the turning stairs (28 s). Ignoring A's booking (grey), B would ride in
A's car.</td>
<td><b>"Bring me the book from upstairs."</b> An errand, not a goal: to
the nearest book the robot can carry and reach (the scan also calls a 6 m
shelf and books on a high shelf "book"), the arm takes it off the shelf
and folds it onto the robot's back, back down the stairs, and the arm
holds it out to whoever asked. 65 s.</td>
</tr>
<tr>
<td><img src="docs/media/errand_person.gif" width="100%" alt="On the way to fetch a book upstairs, the Go2 waits at the foot of the stairs while a person comes down, then climbs, fetches the book and hands it over"></td>
<td></td>
</tr>
<tr>
<td><b>An errand around a person.</b> The same errand from the living
room, while someone comes down the stairs. The robot plans the errand
on their forecast, waits by the foot of the stairs until they are down,
then climbs: the book at 34.7 s instead of 22.2 s, done in 63.1 s
instead of 50.2 s. Planned without the forecast (grey, "no forecast"),
it would be on the stairs with them.</td>
<td></td>
</tr>
</table>

A navigator plans between coordinates on one map. A costmap navigator such
as Nav2 has one floor per map and no idea what a room is. This crate adds:

- **`Catalog`:** a scan's annotated objects (category, region, bounding box),
  as written by robot-navigation's `scripts/splat/hm3d_semantics.py`.
- **`Building`:** floors from the floor surfaces, rooms from regions (named
  by their contents: a bed makes a bedroom, a desk an office, a toilet a
  bathroom, a couch a living room), and the stairs between floors.
- **`parse_command`:** a small, deterministic grammar ("go to / take me to /
  find", a target, "upstairs / downstairs / on the first floor"), and
  `Building::resolve`, which picks the nearest matching room or object on the
  floors the command allows.
- **`walkable_surface` / `SurfaceGrid`:** the surface a legged robot can walk
  on, grown over the up-facing splats of a scan from seeds, step by step, with
  head room. Floors stacked above one another stay apart because each cell
  keeps the level that reached it first; a flight of stairs is grown from its
  first tread before the floor beneath it (`SurfaceGrid::stairs_seed` picks
  the tread from which the surface climbs highest, not a pile of boxes beside
  it).
- **`Door`:** a quasi-static obstacle the robot can open.
  `Mission::door_closing` finds how a door scanned open closes (of the four
  ways its leaf can swing shut, the one that cuts off the most floor), and
  `MissionPlan::open_doors` adds a stop before each closed door on the way.
- **People and other robots:** with a forecast, each leg is planned in
  space and time (`TerrainSpaceTimeAstar`) on the surface near its spatial
  path; if the next floor's leg cannot start in time (someone on the stairs
  coming the other way), the robot waits short of the landing.
  `MissionPlan::as_agent` turns a plan into a forecast, so a second robot
  plans against the first's reservation; `Mission::plan_sequence` plans
  commands one after another.
- **Replanning:** when the robot finds the world not as the map said (a
  door shut), `Mission::regrow` and `Mission::set_level` update the floor,
  and `Mission::replan` plans the same command again from where it is.
  Targets it cannot reach are skipped (`MissionPlan::skipped`):
  `Mission::reachable_goal` checks that the goal is inside the room.
- **Lifts:** `Building::lift_stops` from the scan's lift doors; a floor
  goal ("the fifth floor", "floor 4"); `Mission::plan` tries the lift
  (`Lift`: car speed, doors, where the car waits) and the stairs and takes
  the sooner (`MissionPlan::rides`, `MissionPlan::alternative`;
  `Mission::plan_via` forces one). `Mission::book_lift` makes the car a
  shared resource for later plans.
- **Words:** ordinals ("the second bedroom"), places ("the table in the
  kitchen", "the chair near the desk"), synonyms ("restroom", "study",
  "lounge"), and sequences ("go to the kitchen, then the bedroom
  upstairs": `split_sequence`, `Mission::plan_text`). `examples/ask.rs`
  prints what commands resolve to, without rendering.
- **Errands:** `parse_errand` reads "bring me the book from upstairs",
  "fetch a towel", "take the pillow to the living room": an item (as a
  command target, "from the bedroom" as "in the bedroom") and where it
  goes (back to whoever asked, or a place). `Mission::plan_errand` fetches
  the nearest matching object at most `MAX_ITEM_M` long and within
  `REACH_M` of its floor, with stops to pick it up and to hand it over
  (`ErrandPlan`: `pick_s`, `drop_s`, `carrying`).
- **Words the grammar does not know** (`llm`): "could you pop upstairs
  and grab me something to read from the kids' room" parses (the grammar
  takes any leftover words as the target), but into words the building
  does not have. `llm::Vocabulary::of` lists the building's room names and
  object categories; `llm::request_body` asks Claude (Messages API,
  structured outputs: a JSON schema, adaptive thinking at low effort) to
  rewrite the text into the same `Command` / `Errand` steps using only
  those words; `llm::steps_from_response` checks every word against the
  building again before anything is planned, and turns "not understood"
  or a refusal into an error. `llm::interpret` uses the grammar when its
  words are the building's and asks the model only otherwise. Sending the
  request needs the `llm` feature (`ureq`) and `ANTHROPIC_API_KEY`;
  building and reading it do not, and are what the tests cover.
- **ROS 2** (`examples/ros2_node.rs`, feature `ros2`): a node that takes
  commands in words on `/mission/command` (`std_msgs/String`) and
  publishes `/mission/path` (`nav_msgs/Path`, frame `map`: every leg of
  every step across floors, each pose stamped with when the robot is
  planned to be there, so waits, lift rides and hand-overs are in it) and
  `/mission/status`. It speaks DDS through `ros2-client` (pure Rust, no ROS
  installation). `--self-test` runs a second node in the same process that
  sends commands and reads the replies over DDS. It plans; a path follower
  (Nav2's controller, or the robot's own) drives.
- **`Mission`:** one walkable surface per floor (with the stairs going up from
  it), the landing where two floors' surfaces meet, and plans in legs with
  robot-navigation's `TerrainAstar` (or `TerrainSpaceTimeAstar` around
  forecast people).

```toml
[dependencies]
robot_mission = { git = "https://github.com/rsasaki0109/robot-mission" }
```

```rust
let building = Building::from_catalog(&Catalog::from_json(&json)?)?;
let mission = Mission::new(building, &scene.splats, origin, nx, ny,
                           &SurfaceParams::quadruped(), vehicle)?;
let plan = mission.plan("go to the bedroom upstairs", start, 0.0, &forecast)?;
for leg in &plan.legs {
    println!("{} until {:.1} s", leg.description, leg.path.times_s.last().unwrap());
}
```

## The house in the GIFs

- **Scan:** HM3D example scene `00861-GLAQ4DNUx5U` (Habitat-Matterport 3D,
  Ramakrishnan et al., NeurIPS 2021), public, with its semantic
  annotations. HM3D is for academic, non-commercial research under
  Matterport's terms; the scan is not redistributed here, and the GIF is
  derived from it.
- **Building:** 2 floors (2.75 m apart), 20 rooms, 1 flight of stairs. The
  ground floor has a kitchen, a living room, a bedroom and bathrooms; the
  first floor two bedrooms, an office and bathrooms.
- **Robot:** the Go2 URDF from
  [example-robot-data](https://github.com/Gepetto/example-robot-data), as a
  legged vehicle that climbs 40 degrees and slows to about 0.3 m/s on
  stairs. The stairs here average 39 degrees (18 cm risers); on a 5 cm grid,
  smoothed over 0.45 m, they stay within 40.
- **Plan:** from the kitchen, 24.7 s across the ground floor and up the
  stairs, then 8.0 s to the bedroom: 32.7 s in all.

```bash
# in robot-navigation:
python3 scripts/splat/fetch_hm3d.py --example data/hm3d 00861-GLAQ4DNUx5U
python3 scripts/splat/hm3d_to_splats.py \
    data/hm3d/00861-GLAQ4DNUx5U/GLAQ4DNUx5U.glb data/house.ply \
    --box -12.2 2.6 -9.6 1.6 -1.9 3.4 --lift 1.62 --spacing 0.03
python3 scripts/splat/fetch_hm3d.py --example --semantics data/hm3d 00861-GLAQ4DNUx5U
python3 scripts/splat/hm3d_semantics.py \
    data/hm3d/00861-GLAQ4DNUx5U/GLAQ4DNUx5U.semantic.glb \
    data/hm3d/00861-GLAQ4DNUx5U/GLAQ4DNUx5U.semantic.txt data/house.ply \
    data/house_static.ply data/house_objects.ply data/house.json --lift 1.62
python3 scripts/fetch_go2.py data/example-robot-data
# here:
cargo run --release --example upstairs -- data/house.ply data/house.json \
    data/example-robot-data upstairs.gif "go to the bedroom upstairs"
```

## People, doors and two robots

- **People and doors** (`examples/door_upstairs.rs`): the house split with
  its doors as quasi-static objects (robot-navigation's
  `hm3d_semantics.py --also door`). The bedroom door (object 463) is open
  in the scan; closed, it cuts off 2,240 cells (5.6 m²) of the first
  floor, so the bedroom has no other way in. Today it is shut: its splats
  are turned about the hinge. A person comes down the stairs from 0 s to
  10.5 s; the robot reaches the foot first and waits. At the door it stands
  0.71 m from the handle; a 6-DoF arm (0.7 m reach, about a Unitree Z1)
  reaches the handle by damped-least-squares IK (`SerialChain`), follows
  it round while it is in reach, and folds back: 7.5 s. Arrival 42.8 s.
- **Two robots** (`examples/two_robots.rs`): A is planned first; B against
  A's plan as a forecast. B holds on its first leg until its leg down the
  stairs can start; it arrives at 45.0 s, never closer than 0.21 m to A
  (after both bodies). Planned alone it arrives at 18.9 s, through A.

```bash
python3 scripts/splat/hm3d_semantics.py ... --lift 1.62 --also door  # in robot-navigation
cargo run --release --example door_upstairs -- data/house_static_d.ply \
    data/house_objects_d.ply data/house_d.json data/example-robot-data door_upstairs.gif
cargo run --release --example two_robots -- data/house.ply data/house.json \
    data/example-robot-data two_robots.gif
```

## Replanning and the lift

- **Replanning** (`examples/replan.rs`): the house as above, doors split
  out, and no arm. The map has the bedroom door open; at 16.6 s the robot
  is within 2.5 m and sees it shut. The first floor is regrown with the
  door closed, the nearest bedroom is shut in (skipped), and the robot goes
  to the other bedroom upstairs: there at 24.7 s instead of 22.6 s. A
  navigator given the first bedroom's coordinates stops at the door at
  19.1 s with no path; the grey robot acts out Nav2's default recoveries
  (spin, back up, wait) and fails.
- **Lift** (`examples/lift.rs`): HM3D minival scene `00803-k1cupFYWXJ6`
  (needs a Matterport token), a stairwell and lift lobby over eight
  levels. Levels under 8 m² are half landings, not floors; the lift serves
  floors 1 to 5. From the first floor: 3.5 s to the lift, the car comes up
  from the ground floor (doors open at 11.6 s), rides 13.9 m and is out at
  33.5 s. By the stairs, four turning flights, it would be 86.2 s.
- **Turning stairs:** where half landings lie between two floors, the
  flights and landings from a floor are grown as one way up, from the floor
  itself (the floor below a flight that goes down is left to the floor
  beneath). In a stairwell the floor above the stairs' top is the floor
  below's ceiling, so the two floors meet at the top tread and the floor
  cell beside it; of those, the first that both floors' surfaces can walk
  to is the landing.
- **Errand** (`examples/errand.rs`): the house, "bring me the book from
  upstairs". The arm (as in `door_upstairs.rs`) reaches for the book by
  position IK, folds onto the robot's back with it, and at the end holds it
  out at hand height to the person, who stands on open floor beside where
  the robot stops. The book's own splats move with the gripper.
- **Errand around a person** (`examples/errand.rs --person`): asked from
  the living room by the stairs while the person of `door_upstairs.rs`
  comes down them, forecast along their way (`RouteForecaster`). The way
  back is planned on the same forecast, made at the start; by then its
  uncertainty has grown large where the person sits down, so the robot
  is asked from a spot a little away from there (planning the way back on
  a fresh forecast, as a robot would, is not done here).
- **One lift, two robots** (`examples/lift_share.rs`): A, "take the lift
  to the fifth floor", books the car (`Mission::book_lift`); B, two
  seconds later, "go to the second floor". With the car taken until 33.5 s
  and coming back down from the fifth floor, the lift would get B there at
  63.1 s; the stairs at 28.0 s, so it takes the stairs. Ignoring A's
  booking (grey), B gets in A's car at 13.6 s.

```bash
cargo run --release --example replan -- data/house_static_d.ply \
    data/house_objects_d.ply data/house_d.json data/example-robot-data replan.gif
cargo run --release --example lift -- data/tower.ply data/tower.json \
    data/example-robot-data lift.gif   # see the example's header for the scan
cargo run --release --example lift_share -- data/tower.ply data/tower.json \
    data/example-robot-data lift_share.gif
cargo run --release --example errand -- data/house.ply data/house.json \
    data/example-robot-data errand.gif "bring me the book from upstairs"
cargo run --release --example errand -- data/house.ply data/house.json \
    data/example-robot-data errand_person.gif --person
cargo run --release --example ros2_node --features ros2 -- \
    data/house.ply data/house.json   # --self-test: talk to itself over DDS
cargo run --release --example ask -- data/house.ply data/house.json \
    "go to the second bedroom upstairs" "take me to the table in the kitchen" \
    "bring me the book from upstairs"
```

## Planning once or replanning among people

`examples/mission_crowd.rs`: commands in words ("go to the kitchen", "go
to the office upstairs", ...) from random spots in the house, with four
people walking about the ground floor and three upstairs (random walks
along the floor, 0.9-1.3 m/s, pauses). The same mission planner, carried
out three ways: planned **once** on a constant-velocity forecast (6 s
ahead), **replanned** every second on a fresh forecast
(`Mission::replan`), or replanned every second with the people standing
**still** where they are, as a costmap has them. A collision is the robot
within 0.5 m of a person. 60 missions, the same ones in every row
(`results/mission_crowd_60.txt`):

| setting | once | replan | still | replan: mean time |
| --- | --- | --- | --- | --- |
| people do not react | 65.0 % | 53.3 % | 55.0 % | 26.6 s |
| ... and with no safe plan, the least risky one (`--least-risk`) | 63.3 % | 48.3 % | 55.0 % | 27.8 s |
| people step aside, robot stops when no safe plan (`--react --wait`) | 56.7 % | 43.3 % | 53.3 % | 36.6 s (9.3 s stopped) |

Replanning on a fresh forecast is the lowest in every setting, but on 60
missions **not significantly** (McNemar, against `once`: p = 0.09, 0.06,
0.10; against `still`: p = 1.0, 0.45, 0.18), and every method still hits
people in about half the missions.

What does not explain it: failed replans. Without `--least-risk`, 30 % of
replans find no safe path and the robot goes on with its old plan; with
it, 7 % fail, and the same missions' collisions with `replan` go from 32
to 29 (p = 0.51).

What does, from a log of every first collision on 30 missions
(`CROWD_HITLOG=1`, `results/mission_crowd_30_hits.txt`): almost all are
head-on, the robot walking at 0.6-0.8 m/s and the person at 0.9-1.3 m/s
towards it, none on the stairs. The forecast is the weak link: a
constant-velocity forecast runs straight on through walls, so someone
coming round a corner, or turning into the corridor the robot is in, is
not predicted there until it is too late for a robot slower than they are.

### A forecast that follows the floor plan

![The same mission planned once, replanned every second, and replanned with the people as still obstacles](docs/media/mission_crowd.gif)

Mission 11 of the 60 below ("go to the kitchen", people wandering,
the earlier floor-plan forecast `--map-forecast`, least-risk plan), the same people and clock in each
tile: planned once (left) and replanned with the people standing still as
a costmap has them (right), the robot walks into someone at 4.7 s and
4.9 s; replanned every second on the forecast (middle, orange: each
person's forecast ways), it swerves round them and is in the kitchen at
12.8 s instead of 10.3 s. Made with `CROWD_TRACE=11`, `crowd_replay.rs`
and robot-stack's `gif_montage`.


`--floor-plan` forecasts people with `robot_navigation::FloorPlanForecaster`:
each walking person is expected to keep walking at their speed along
shortest ways over the floor (round corners, along corridors, into rooms),
straightened where they can see ahead: up to three ways that start out
roughly the way they are heading, weighted by how well they do; someone
standing, to stay. (`--map-forecast` is the example's earlier version of
the same idea, kept for comparison.) The people walk shortest ways too, so
to keep the forecast from knowing their walks, `--wander` sends half the
walks by a random spot on the way and makes every walk sway 0.15 m from
side to side. Forecast errors over 1161 walking people
(`CROWD_FDE=1 ... --wander`):

| forecast | most likely way, 3 s / 6 s | nearest of its ways, 3 s / 6 s |
| --- | --- | --- |
| straight (constant velocity) | 2.03 m / 5.10 m | 2.03 m / 5.10 m |
| floor plan, earlier (`--map-forecast`) | 1.61 m / 3.40 m | 0.73 m / 2.35 m |
| **floor plan (`--floor-plan`)** | **1.08 m / 2.57 m** | 0.78 m / 1.74 m |

With people wandering, 60 missions (`results/mission_crowd_wander_60.txt`):

| forecast | once | replan | still | replan: mean time |
| --- | --- | --- | --- | --- |
| floor plan | 55.0 % | 53.3 % | 50.0 % | 21.7 s |
| straight, `--least-risk` | 46.7 % | 40.0 % | 50.0 % | 25.1 s |
| floor plan, earlier, `--least-risk` | 48.3 % | 31.7 % | 50.0 % | 22.7 s |
| **floor plan, `--least-risk`** | 43.3 % | **26.7 %** | 50.0 % | 23.2 s |

- The floor-plan forecast on its own does nothing: it spreads each person
  over up to three ways, and 65 % of replans then find no path under the
  risk threshold, so the robot keeps a plan made without them.
- With the least risky plan when there is no safe one, replanning on the
  floor-plan forecast **hits people in 16 of 60 missions, against 26 for
  planning once (only once 12, only replan 2: p = 0.013) and 30 for the
  costmap's still people (15 against 1: p = 0.0005)**, and takes 0.7 s
  longer than the costmap (23.2 s against 22.5 s).
- With the straight forecast instead, replanning is not significantly
  better than the costmap (24 against 30; p = 0.18). Against each other
  the two forecasts differ by 24 to 16 (only straight 11, only floor plan
  3: p = 0.057), and the straight one is 1.9 s slower. The earlier
  version of the floor plan does about as well as this one (19 against
  16, p = 0.55).
- Still a quarter of missions hit someone: the people do not react, and
  the robot is slower than they are.

When the wandering people also step aside (`--react`,
`results/mission_crowd_wander_react_60.txt`):

| forecast, `--least-risk` | once | replan | still | replan: mean time |
| --- | --- | --- | --- | --- |
| straight | 38.3 % | **18.3 %** | 40.0 % | 25.3 s |
| floor plan | 36.7 % | **23.3 %** | 40.0 % | 23.3 s |

- Replanning still beats the costmap's still people with either forecast
  (straight: 15 against 2, p = 0.002; floor plan: 14 against 4,
  p = 0.031), and planning once (straight: 14 against 2, p = 0.004; floor
  plan: 12 against 4, p = 0.077).
- The forecasts no longer differ (floor plan 14, straight 11; only one 9,
  only the other 6, p = 0.61). People who make room for the robot take
  away what the floor plan added; the floor plan is still 2 s faster.

```bash
cargo run --release --example mission_crowd -- data/house.ply data/house.json 60 \
    [--react] [--wait] [--least-risk] [--wander] [--floor-plan | --map-forecast]
CROWD_TRACE=11 CROWD_TRACE_OUT=trace.json cargo run --release --example mission_crowd -- \
    data/house.ply data/house.json 60 --wander --map-forecast --least-risk
cargo run --release --example crowd_replay -- data/house.ply data/house.json \
    data/example-robot-data trace.json crowd   # crowd_once.gif, crowd_replan.gif, crowd_still.gif
```

## Limits

- Rooms are named by simple rules from what is in them; a room with
  nothing telling stays "room".
- The ROS 2 node has been checked against ROS 2 Jazzy (Fast DDS) on
  Ubuntu 24.04: `ros2 topic list -t` shows its topics with their types,
  `ros2 topic pub` and an `rclpy` node send it commands, and an `rclpy`
  subscriber reads the whole `nav_msgs/Path` (287 poses to the bedroom
  upstairs, frame `map`, stamps in order, z from the ground floor to the
  first). It has not driven a robot through Nav2: a follower that reads
  the stamps (or ignores them) is the robot's side.
- The language model only chooses words; it does not plan. Its answers
  are not deterministic, and the tests do not call it (they check the
  request it would get and how an answer is read and checked).
- The command grammar is small and fixed, though it has ordinals, "in the
  <room>", "near the <object>", a few synonyms and "then"; anything else
  does not parse.
- Opening a door is a scripted arm motion on IK, not a contact
  simulation; the door's hinge side is inferred from the floor it cuts off.
- Picking up and handing over are scripted arm motions on IK, timed stops
  in the plan, not grasp planning; "carryable" is the annotated box's size
  and height, not its weight.
- Two robots are planned by priority (B around A), not jointly.
- Stairs are found by the scan's "stairs" annotation (and, for turning
  stairs, the half landings between floors).
- The lift is booked first come, first served, one rider at a time; it does
  not pick up a second rider on the way.
- Narrow doorways can be closed to the robot by its width and roll limit.

## License

MIT or Apache-2.0, at your option.
