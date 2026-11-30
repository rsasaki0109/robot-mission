//! Just enough URDF and mesh loading to draw a robot: links, joints
//! (fixed, revolute, continuous), visual origins, and mesh geometry from
//! COLLADA (`.dae`, with material colours) or STL files.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use glam::{DMat4, DQuat, DVec3};

/// One triangle of a visual, in its link's frame.
#[derive(Clone, Debug)]
pub(crate) struct Tri {
    pub(crate) p: [DVec3; 3],
    pub(crate) colour: [f32; 3],
    /// Name of the mesh material it came from (empty for STL).
    #[allow(dead_code)] // not every example looks at it
    pub(crate) material: String,
}

struct Visual {
    origin: DMat4,
    tris: Vec<Tri>,
}

struct Joint {
    parent: String,
    child: String,
    origin: DMat4,
    axis: DVec3,
    moving: bool,
    name: String,
}

/// A robot model loaded from URDF.
pub(crate) struct Robot {
    #[allow(dead_code)]
    pub(crate) name: String,
    root: String,
    visuals: HashMap<String, Vec<Visual>>,
    joints: Vec<Joint>,
}

fn xyz(s: Option<&str>) -> DVec3 {
    let v: Vec<f64> = s
        .unwrap_or("0 0 0")
        .split_whitespace()
        .filter_map(|x| x.parse().ok())
        .collect();
    DVec3::new(
        v.first().copied().unwrap_or(0.0),
        v.get(1).copied().unwrap_or(0.0),
        v.get(2).copied().unwrap_or(0.0),
    )
}

fn origin_of(node: roxmltree::Node) -> DMat4 {
    let Some(o) = node.children().find(|c| c.has_tag_name("origin")) else {
        return DMat4::IDENTITY;
    };
    let t = xyz(o.attribute("xyz"));
    let r = xyz(o.attribute("rpy"));
    // URDF rpy: fixed axes X, then Y, then Z.
    let q = DQuat::from_rotation_z(r.z) * DQuat::from_rotation_y(r.y) * DQuat::from_rotation_x(r.x);
    DMat4::from_rotation_translation(q, t)
}

impl Robot {
    /// Loads `urdf`; `package://<pkg>/<rest>` mesh paths resolve to
    /// `<package_root>/<rest>`, other relative paths to the URDF's folder.
    pub(crate) fn load(urdf: &Path, package_root: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(urdf).map_err(|e| format!("{}: {e}", urdf.display()))?;
        let doc = roxmltree::Document::parse(&text).map_err(|e| e.to_string())?;
        let robot = doc.root_element();
        let resolve = |f: &str| -> PathBuf {
            if let Some(rest) = f.strip_prefix("package://") {
                let rest = rest.split_once('/').map_or(rest, |(_, r)| r);
                package_root.join(rest)
            } else {
                urdf.parent().unwrap_or(Path::new(".")).join(f)
            }
        };
        let mut visuals = HashMap::new();
        let mut links = Vec::new();
        for link in robot.children().filter(|n| n.has_tag_name("link")) {
            let name = link.attribute("name").unwrap_or_default().to_string();
            links.push(name.clone());
            let mut vs = Vec::new();
            for vis in link.children().filter(|n| n.has_tag_name("visual")) {
                let Some(mesh) = vis.descendants().find(|n| n.has_tag_name("mesh")) else {
                    continue;
                };
                let file = resolve(mesh.attribute("filename").unwrap_or_default());
                let scale = mesh.attribute("scale").map_or(DVec3::ONE, |s| xyz(Some(s)));
                let colour = vis
                    .descendants()
                    .find(|n| n.has_tag_name("color"))
                    .and_then(|c| c.attribute("rgba"))
                    .map(|s| {
                        let v = xyz(Some(s));
                        [v.x as f32, v.y as f32, v.z as f32]
                    });
                let mut tris = load_mesh(&file, colour)?;
                for t in &mut tris {
                    for p in &mut t.p {
                        *p *= scale;
                    }
                }
                vs.push(Visual {
                    origin: origin_of(vis),
                    tris,
                });
            }
            visuals.insert(name, vs);
        }
        let mut joints = Vec::new();
        for j in robot.children().filter(|n| n.has_tag_name("joint")) {
            let child_of = |tag: &str| {
                j.children()
                    .find(|c| c.has_tag_name(tag))
                    .and_then(|c| c.attribute("link"))
                    .unwrap_or_default()
                    .to_string()
            };
            let kind = j.attribute("type").unwrap_or("fixed");
            joints.push(Joint {
                name: j.attribute("name").unwrap_or_default().to_string(),
                parent: child_of("parent"),
                child: child_of("child"),
                origin: origin_of(j),
                axis: j
                    .children()
                    .find(|c| c.has_tag_name("axis"))
                    .map_or(DVec3::X, |a| xyz(a.attribute("xyz"))),
                moving: matches!(kind, "revolute" | "continuous"),
            });
        }
        let root = links
            .iter()
            .find(|l| !joints.iter().any(|j| &j.child == *l))
            .cloned()
            .ok_or("no root link")?;
        Ok(Self {
            name: robot.attribute("name").unwrap_or_default().to_string(),
            root,
            visuals,
            joints,
        })
    }

    /// Every visual triangle in the root link's frame, with the moving
    /// joints at `angle(joint name)` radians.
    pub(crate) fn triangles(&self, angle: &dyn Fn(&str) -> f64) -> Vec<Tri> {
        let mut out = Vec::new();
        let mut stack = vec![(self.root.clone(), DMat4::IDENTITY)];
        while let Some((link, pose)) = stack.pop() {
            for v in self.visuals.get(&link).into_iter().flatten() {
                let m = pose * v.origin;
                out.extend(v.tris.iter().map(|t| Tri {
                    p: t.p.map(|p| m.transform_point3(p)),
                    ..t.clone()
                }));
            }
            for j in self.joints.iter().filter(|j| j.parent == link) {
                let q = if j.moving {
                    DQuat::from_axis_angle(j.axis.normalize(), angle(&j.name))
                } else {
                    DQuat::IDENTITY
                };
                stack.push((j.child.clone(), pose * j.origin * DMat4::from_quat(q)));
            }
        }
        out
    }
}

fn load_mesh(path: &Path, colour: Option<[f32; 3]>) -> Result<Vec<Tri>, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    match ext.as_str() {
        "stl" => Ok(load_stl(&bytes, colour.unwrap_or([0.6; 3]))),
        "dae" => load_dae(&String::from_utf8_lossy(&bytes), colour),
        _ => Err(format!("{}: unsupported mesh format", path.display())),
    }
}

fn load_stl(b: &[u8], colour: [f32; 3]) -> Vec<Tri> {
    let mut out = Vec::new();
    if b.len() > 84 {
        let n = u32::from_le_bytes([b[80], b[81], b[82], b[83]]) as usize;
        if b.len() >= 84 + 50 * n {
            for i in 0..n {
                let f = |k: usize| {
                    f64::from(f32::from_le_bytes(
                        b[84 + 50 * i + 4 * k..84 + 50 * i + 4 * k + 4]
                            .try_into()
                            .unwrap(),
                    ))
                };
                let v = |k: usize| DVec3::new(f(3 + 3 * k), f(4 + 3 * k), f(5 + 3 * k));
                out.push(Tri {
                    p: [v(0), v(1), v(2)],
                    colour,
                    material: String::new(),
                });
            }
            return out;
        }
    }
    // ASCII STL.
    let text = String::from_utf8_lossy(b);
    let vs: Vec<DVec3> = text
        .lines()
        .filter_map(|l| l.trim().strip_prefix("vertex"))
        .map(|r| xyz(Some(r)))
        .collect();
    for c in vs.chunks(3).filter(|c| c.len() == 3) {
        out.push(Tri {
            p: [c[0], c[1], c[2]],
            colour,
            material: String::new(),
        });
    }
    out
}

fn floats(s: &str) -> Vec<f64> {
    s.split_whitespace()
        .filter_map(|x| x.parse().ok())
        .collect()
}

fn load_dae(text: &str, colour: Option<[f32; 3]>) -> Result<Vec<Tri>, String> {
    let doc = roxmltree::Document::parse(text).map_err(|e| e.to_string())?;
    let by_id = |id: &str| {
        doc.descendants()
            .find(|n| n.attribute("id") == Some(id.trim_start_matches('#')))
    };
    let unit = doc
        .descendants()
        .find(|n| n.has_tag_name("unit"))
        .and_then(|n| n.attribute("meter"))
        .and_then(|m| m.parse().ok())
        .unwrap_or(1.0);
    // material id -> diffuse colour
    let diffuse = |material_id: &str| -> Option<[f32; 3]> {
        by_id(material_id)
            .and_then(|m| m.descendants().find(|n| n.has_tag_name("instance_effect")))
            .and_then(|e| by_id(e.attribute("url").unwrap_or_default()))
            .and_then(|e| e.descendants().find(|n| n.has_tag_name("diffuse")))
            .and_then(|d| d.descendants().find(|n| n.has_tag_name("color")))
            .map(|c| {
                let v = floats(c.text().unwrap_or_default());
                [v[0] as f32, v[1] as f32, v[2] as f32]
            })
    };
    let mut out = Vec::new();
    for inst in doc
        .descendants()
        .filter(|n| n.has_tag_name("instance_geometry"))
    {
        // Node transform: product of translate / rotate / scale / matrix in order.
        let mut m = DMat4::IDENTITY;
        if let Some(node) = inst.parent() {
            for t in node.children().filter(|c| c.is_element()) {
                let v = floats(t.text().unwrap_or_default());
                m *= match t.tag_name().name() {
                    "translate" => DMat4::from_translation(DVec3::new(v[0], v[1], v[2])),
                    "rotate" => DMat4::from_axis_angle(
                        DVec3::new(v[0], v[1], v[2]).normalize_or(DVec3::Z),
                        v[3].to_radians(),
                    ),
                    "scale" => DMat4::from_scale(DVec3::new(v[0], v[1], v[2])),
                    "matrix" if v.len() == 16 => {
                        DMat4::from_cols_array(&v.try_into().unwrap()).transpose()
                    }
                    _ => DMat4::IDENTITY,
                };
            }
        }
        let m = DMat4::from_scale(DVec3::splat(unit)) * m;
        let symbols: HashMap<String, String> = inst
            .descendants()
            .filter(|n| n.has_tag_name("instance_material"))
            .map(|n| {
                (
                    n.attribute("symbol").unwrap_or_default().to_string(),
                    n.attribute("target").unwrap_or_default().to_string(),
                )
            })
            .collect();
        let Some(geom) = by_id(inst.attribute("url").unwrap_or_default()) else {
            continue;
        };
        for prims in geom
            .descendants()
            .filter(|n| n.has_tag_name("polylist") || n.has_tag_name("triangles"))
        {
            let inputs: Vec<_> = prims
                .children()
                .filter(|c| c.has_tag_name("input"))
                .collect();
            let stride = inputs
                .iter()
                .filter_map(|i| i.attribute("offset")?.parse::<usize>().ok())
                .max()
                .unwrap_or(0)
                + 1;
            let vin = inputs
                .iter()
                .find(|i| i.attribute("semantic") == Some("VERTEX"))
                .ok_or("no VERTEX input")?;
            let voff: usize = vin.attribute("offset").unwrap_or("0").parse().unwrap_or(0);
            let verts = by_id(vin.attribute("source").unwrap_or_default()).ok_or("no vertices")?;
            let pos_src = verts
                .children()
                .find(|c| c.has_tag_name("input"))
                .and_then(|c| by_id(c.attribute("source").unwrap_or_default()))
                .ok_or("no positions")?;
            let pos = floats(
                pos_src
                    .descendants()
                    .find(|n| n.has_tag_name("float_array"))
                    .and_then(|n| n.text())
                    .unwrap_or_default(),
            );
            let p: Vec<usize> = prims
                .children()
                .find(|c| c.has_tag_name("p"))
                .and_then(|c| c.text())
                .unwrap_or_default()
                .split_whitespace()
                .filter_map(|x| x.parse().ok())
                .collect();
            let counts: Vec<usize> = match prims.children().find(|c| c.has_tag_name("vcount")) {
                Some(v) => v
                    .text()
                    .unwrap_or_default()
                    .split_whitespace()
                    .filter_map(|x| x.parse().ok())
                    .collect(),
                None => vec![3; p.len() / stride / 3],
            };
            let symbol = prims.attribute("material").unwrap_or_default();
            let target = symbols.get(symbol).cloned().unwrap_or_default();
            // The mesh's own material colours win over the URDF's single
            // `<color>`, which is often a placeholder (white).
            let c = diffuse(&target).or(colour).unwrap_or([0.6; 3]);
            let vertex = |k: usize| {
                let i = p[k * stride + voff];
                m.transform_point3(DVec3::new(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]))
            };
            let mut k = 0;
            for n in counts {
                // Fan-triangulate each polygon.
                for j in 1..n.saturating_sub(1) {
                    out.push(Tri {
                        p: [vertex(k), vertex(k + j), vertex(k + j + 1)],
                        colour: c,
                        material: target.trim_start_matches('#').to_string(),
                    });
                }
                k += n;
            }
        }
    }
    Ok(out)
}
