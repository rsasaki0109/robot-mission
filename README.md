# robot-mission

The mission layer over [robot-navigation](https://github.com/rsasaki0109/robot-navigation):
from "go to the bedroom upstairs" to timed paths, floor by floor, in a scanned
building.

<p align="center"><img src="docs/media/upstairs.gif" width="100%" alt="A Unitree Go2 told to go to the bedroom upstairs, crossing a real ground floor, climbing the stairs and walking to the bedroom on the first floor"></p>

**"Go to the bedroom upstairs."** A real two-storey house (a Matterport scan
from HM3D, with its semantic annotations). The robot is not given a
coordinate. The mission layer finds the floors, names the rooms by what is in
them, picks the nearest bedroom on a floor above, and plans two legs: across
the ground floor and up the stairs, then across the first floor to the
bedroom. The view is cut away above the floor the robot is on.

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

## The house in the GIF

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
- **Plan:** from the kitchen, 25.4 s across the ground floor and up the
  stairs, then 7.6 s to the bedroom: 33.0 s in all.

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

## Limits

- Rooms are named by simple rules from what is in them; a room with
  nothing telling stays "room".
- The command grammar is small and fixed: no synonyms, no "the second
  bedroom", no sequences of tasks yet.
- Stairs are found by the scan's "stairs" annotation, one flight per pair
  of floors; landings between flights and lifts are not modelled.
- Doors are taken as they were scanned. Narrow doorways can be closed to the
  robot by its width and roll limit: on the first floor of this house, the
  bathrooms are out of reach.

## License

MIT or Apache-2.0, at your option.
