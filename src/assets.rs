use glam::{Mat4, Vec3};
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Debug, Clone, Deserialize)]
pub struct HeightBand {
    pub n: usize,
    pub size: f32,
    pub lo: f32,
    pub hi: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TrackJson {
    pub length: f32,
    pub n: usize,
    pub x: Vec<f32>,
    pub z: Vec<f32>,
    pub y: Vec<f32>,
    pub half: Vec<f32>,
    pub near: HeightBand,
    pub far: HeightBand,
}

pub struct RgbaMap {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl RgbaMap {
    pub fn from_webp(bytes: &[u8]) -> Result<Self, String> {
        let img = image::load_from_memory(bytes)
            .map_err(|e| format!("image decode error: {e}"))?
            .to_rgba8();
        let (w, h) = img.dimensions();
        Ok(Self {
            width: w as usize,
            height: h as usize,
            data: img.into_raw(),
        })
    }

    pub fn sample_norm(&self, world_x: f32, world_z: f32, size: f32) -> [f32; 4] {
        let u = ((world_x / size + 0.5) * self.width as f32).clamp(0.0, self.width as f32 - 1.001);
        let v = ((world_z / size + 0.5) * self.height as f32).clamp(0.0, self.height as f32 - 1.001);
        let x0 = u as usize;
        let y0 = v as usize;
        let idx = (y0 * self.width + x0) * 4;
        [
            self.data[idx] as f32 / 255.0,
            self.data[idx + 1] as f32 / 255.0,
            self.data[idx + 2] as f32 / 255.0,
            self.data[idx + 3] as f32 / 255.0,
        ]
    }
}

pub struct SurfaceSample {
    pub road: f32,
    pub worn: f32,
    pub loose: f32,
    pub rock: f32,
    pub water: f32,
}

pub struct TerrainData {
    pub near_h: Vec<f32>,
    pub far_h: Vec<f32>,
    pub near: HeightBand,
    pub far: HeightBand,
    pub splat: RgbaMap,
    pub aux: RgbaMap,
    pub track: TrackJson,
}

impl TerrainData {
    pub fn decode(height_bytes: &[u8], track: TrackJson, splat: RgbaMap, aux: RgbaMap) -> Self {
        let mut offset = 0usize;
        let mut decode_band = |band: &HeightBand| -> Vec<f32> {
            let n = band.n;
            let count = n * n;
            let mut out = vec![0.0f32; count];
            let mut prev = vec![0u16; count];
            let scale = (band.hi - band.lo) / 65535.0;
            for r in 0..n {
                for c in 0..n {
                    let m = r * n + c;
                    let lo_b = height_bytes[offset + m] as u32;
                    let hi_b = height_bytes[offset + count + m] as u32;
                    let p = lo_b | (hi_b << 8);
                    let pred: i32 = if c > 0 && r > 0 {
                        prev[m - 1] as i32 + prev[m - n] as i32 - prev[m - n - 1] as i32
                    } else if c > 0 {
                        prev[m - 1] as i32
                    } else if r > 0 {
                        prev[m - n] as i32
                    } else {
                        0
                    };
                    let delta: i32 = if (p & 1) != 0 {
                        65536 - ((p + 1) >> 1) as i32
                    } else {
                        (p >> 1) as i32
                    };
                    let val = ((pred + delta) & 0xFFFF) as u16;
                    prev[m] = val;
                    out[m] = band.lo + (val as f32) * scale;
                }
            }
            offset += count * 2;
            out
        };

        let near_h = decode_band(&track.near);
        let far_h = decode_band(&track.far);
        Self {
            near_h,
            far_h,
            near: track.near.clone(),
            far: track.far.clone(),
            splat,
            aux,
            track,
        }
    }

    fn samp(buf: &[f32], n: usize, size: f32, x: f32, z: f32) -> f32 {
        let u = ((x / size + 0.5) * n as f32 - 0.5).clamp(0.0, n as f32 - 1.001);
        let v = ((z / size + 0.5) * n as f32 - 0.5).clamp(0.0, n as f32 - 1.001);
        let x0 = u as usize;
        let y0 = v as usize;
        let fx = u - x0 as f32;
        let fy = v - y0 as f32;
        let d = y0 * n + x0;
        let a = buf[d] * (1.0 - fx) + buf[d + 1] * fx;
        let b = buf[d + n] * (1.0 - fx) + buf[d + n + 1] * fx;
        a * (1.0 - fy) + b * fy
    }

    pub fn height(&self, x: f32, z: f32) -> f32 {
        if x.abs() < 511.5 && z.abs() < 511.5 {
            Self::samp(&self.near_h, self.near.n, self.near.size, x, z)
        } else {
            Self::samp(&self.far_h, self.far.n, self.far.size, x, z)
        }
    }

    pub fn normal(&self, x: f32, z: f32) -> Vec3 {
        let eps = 0.45;
        let dx = self.height(x - eps, z) - self.height(x + eps, z);
        let dz = self.height(x, z - eps) - self.height(x, z + eps);
        Vec3::new(dx, 2.0 * eps, dz).normalize()
    }

    pub fn surface(&self, x: f32, z: f32) -> SurfaceSample {
        let sp = self.splat.sample_norm(x, z, self.near.size);
        let ax = self.aux.sample_norm(x, z, self.near.size);
        SurfaceSample {
            road: sp[0],
            worn: sp[1],
            loose: sp[2],
            rock: sp[3],
            water: (ax[0] - 0.5).max(0.0) * 0.12,
        }
    }

    pub fn start_pose(&self) -> (Vec3, f32) {
        let x0 = self.track.x[0];
        let z0 = self.track.z[0];
        let x1 = self.track.x[1];
        let z1 = self.track.z[1];
        let y0 = self.height(x0, z0);
        let yaw = (x1 - x0).atan2(z1 - z0);
        (Vec3::new(x0, y0 + 0.5, z0), yaw)
    }
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MeshVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4], // rgb = base tint, a = material kind (0=paint, 1=trim, 2=glass, 3=wheel)
}

pub struct LoadedMesh {
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
}

pub struct CarModels {
    pub body: LoadedMesh,
    pub wheel: LoadedMesh,
}

fn node_world_transforms(doc: &gltf::Document) -> HashMap<usize, Mat4> {
    let mut map = HashMap::new();
    fn visit(node: gltf::Node, parent: Mat4, map: &mut HashMap<usize, Mat4>) {
        let local = Mat4::from_cols_array_2d(&node.transform().matrix());
        let world = parent * local;
        map.insert(node.index(), world);
        for child in node.children() {
            visit(child, world, map);
        }
    }
    if let Some(scene) = doc.default_scene().or_else(|| doc.scenes().next()) {
        for node in scene.nodes() {
            visit(node, Mat4::IDENTITY, &mut map);
        }
    }
    map
}

fn read_accessor_f32s(
    doc: &gltf::Document,
    bin: &[u8],
    accessor_idx: usize,
    comps: usize,
) -> Vec<f32> {
    let Some(acc) = doc.accessors().nth(accessor_idx) else { return Vec::new() };
    let Some(view) = acc.view() else { return vec![0.0; acc.count() * comps] };
    let base = view.offset() + acc.offset();
    let count = acc.count();
    let norm = acc.normalized();
    let comp_size = match acc.data_type() {
        gltf::accessor::DataType::F32 => 4,
        gltf::accessor::DataType::U32 => 4,
        gltf::accessor::DataType::I16 | gltf::accessor::DataType::U16 => 2,
        gltf::accessor::DataType::I8 | gltf::accessor::DataType::U8 => 1,
    };
    let stride = view.stride().unwrap_or(comp_size * comps);
    let mut out = Vec::with_capacity(count * comps);
    for i in 0..count {
        let p = base + i * stride;
        for c in 0..comps {
            let off = p + c * comp_size;
            if off + comp_size > bin.len() {
                out.push(0.0);
                continue;
            }
            let v = match acc.data_type() {
                gltf::accessor::DataType::F32 => {
                    f32::from_le_bytes([bin[off], bin[off + 1], bin[off + 2], bin[off + 3]])
                }
                gltf::accessor::DataType::I16 => {
                    let x = i16::from_le_bytes([bin[off], bin[off + 1]]) as f32;
                    if norm { (x / 32767.0).max(-1.0) } else { x }
                }
                gltf::accessor::DataType::U16 => {
                    let x = u16::from_le_bytes([bin[off], bin[off + 1]]) as f32;
                    if norm { x / 65535.0 } else { x }
                }
                gltf::accessor::DataType::I8 => {
                    let x = (bin[off] as i8) as f32;
                    if norm { (x / 127.0).max(-1.0) } else { x }
                }
                gltf::accessor::DataType::U8 => {
                    let x = bin[off] as f32;
                    if norm { x / 255.0 } else { x }
                }
                gltf::accessor::DataType::U32 => {
                    u32::from_le_bytes([bin[off], bin[off + 1], bin[off + 2], bin[off + 3]]) as f32
                }
            };
            out.push(v);
        }
    }
    out
}

fn read_indices_u32(doc: &gltf::Document, bin: &[u8], accessor_idx: usize) -> Vec<u32> {
    let Some(acc) = doc.accessors().nth(accessor_idx) else { return Vec::new() };
    let Some(view) = acc.view() else { return Vec::new() };
    let base = view.offset() + acc.offset();
    let count = acc.count();
    let comp_size = match acc.data_type() {
        gltf::accessor::DataType::U32 => 4,
        gltf::accessor::DataType::U16 => 2,
        gltf::accessor::DataType::U8 => 1,
        _ => 2,
    };
    let stride = view.stride().unwrap_or(comp_size);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = base + i * stride;
        if off + comp_size > bin.len() {
            out.push(0);
            continue;
        }
        let v = match acc.data_type() {
            gltf::accessor::DataType::U32 => u32::from_le_bytes([bin[off], bin[off + 1], bin[off + 2], bin[off + 3]]),
            gltf::accessor::DataType::U16 => u16::from_le_bytes([bin[off], bin[off + 1]]) as u32,
            gltf::accessor::DataType::U8 => bin[off] as u32,
            _ => 0,
        };
        out.push(v);
    }
    out
}

pub fn load_car_glb(bytes: &[u8]) -> Result<CarModels, String> {
    let glb = gltf::Glb::from_slice(bytes).map_err(|e| format!("glb parse: {e}"))?;
    let gltf_root = gltf::Gltf::from_slice_without_validation(&glb.json)
        .map_err(|e| format!("gltf json: {e}"))?;
    let bin = glb.bin.as_deref().ok_or("glb missing bin chunk")?;
    let doc = gltf_root.document;
    let worlds = node_world_transforms(&doc);

    let mut body_v = Vec::new();
    let mut body_i = Vec::new();
    let mut wheel_v = Vec::new();
    let mut wheel_i = Vec::new();

    // Find wheel_fr world transform to localize wheel vertices around (0,0,0)
    let mut wheel_fr_inv = Mat4::IDENTITY;
    for node in doc.nodes() {
        if node.name() == Some("wheel_fr") {
            if let Some(w) = worlds.get(&node.index()) {
                wheel_fr_inv = w.inverse();
            }
            break;
        }
    }

    for node in doc.nodes() {
        let Some(mesh) = node.mesh() else { continue };
        let name = node.name().unwrap_or("");
        if !name.starts_with("lod2_") && !name.starts_with("lod1_") && !name.contains("wheel") {
            continue;
        }
        let is_wheel = name.contains("wheel_fr") || (name.starts_with("lod2_") && is_child_of_wheel_fr(&doc, node.index()));
        if name.contains("wheel_") && !name.contains("wheel_fr") {
            continue;
        }
        if name.starts_with("lod1_") && !is_wheel {
            continue;
        }
        if name.contains("codriver") || name.contains("caliper") {
            continue;
        }

        let world = *worlds.get(&node.index()).unwrap_or(&Mat4::IDENTITY);
        let xform = if is_wheel { wheel_fr_inv * world } else { world };
        let nmat = glam::Mat3::from_mat4(xform);

        let kind = if is_wheel {
            3.0
        } else if name.contains("paint") {
            0.0
        } else if name.contains("glass") || name.contains("windscreen") {
            2.0
        } else {
            1.0
        };

        let base_col = if is_wheel {
            [0.14, 0.14, 0.15, kind]
        } else if name.contains("paint") {
            [0.85, 0.16, 0.12, kind]
        } else if name.contains("glass") || name.contains("windscreen") {
            [0.12, 0.18, 0.24, kind]
        } else {
            [0.15, 0.16, 0.18, kind]
        };

        for prim in mesh.primitives() {
            let Some(pos_acc) = prim.get(&gltf::Semantic::Positions) else { continue };
            let pos_data = read_accessor_f32s(&doc, bin, pos_acc.index(), 3);
            let vert_count = pos_data.len() / 3;
            let norm_data = prim
                .get(&gltf::Semantic::Normals)
                .map(|a| read_accessor_f32s(&doc, bin, a.index(), 3));
            let uv_data = prim
                .get(&gltf::Semantic::TexCoords(0))
                .map(|a| read_accessor_f32s(&doc, bin, a.index(), 2));

            let (target_v, target_i) = if is_wheel {
                (&mut wheel_v, &mut wheel_i)
            } else {
                (&mut body_v, &mut body_i)
            };

            let base_idx = target_v.len() as u32;
            for idx in 0..vert_count {
                let p = [pos_data[idx * 3], pos_data[idx * 3 + 1], pos_data[idx * 3 + 2]];
                let n = if let Some(nd) = &norm_data {
                    [nd[idx * 3], nd[idx * 3 + 1], nd[idx * 3 + 2]]
                } else {
                    [0.0, 1.0, 0.0]
                };
                let uv = if let Some(ud) = &uv_data {
                    [ud[idx * 2], ud[idx * 2 + 1]]
                } else {
                    [0.0, 0.0]
                };
                let wp = xform.transform_point3(Vec3::from_array(p));
                let wn = (nmat * Vec3::from_array(n)).normalize_or_zero();
                target_v.push(MeshVertex {
                    pos: wp.to_array(),
                    normal: wn.to_array(),
                    uv,
                    color: base_col,
                });
            }

            if let Some(idx_acc) = prim.indices() {
                for ix in read_indices_u32(&doc, bin, idx_acc.index()) {
                    target_i.push(base_idx + ix);
                }
            } else {
                for ix in 0..vert_count as u32 {
                    target_i.push(base_idx + ix);
                }
            }
        }
    }

    Ok(CarModels {
        body: LoadedMesh {
            vertices: body_v,
            indices: body_i,
        },
        wheel: LoadedMesh {
            vertices: wheel_v,
            indices: wheel_i,
        },
    })
}

fn is_child_of_wheel_fr(doc: &gltf::Document, target: usize) -> bool {
    for node in doc.nodes() {
        if node.name() == Some("wheel_fr") {
            fn contains(n: gltf::Node, target: usize) -> bool {
                if n.index() == target {
                    return true;
                }
                n.children().any(|c| contains(c, target))
            }
            return contains(node, target);
        }
    }
    false
}

#[cfg(not(target_os = "android"))]
pub fn read_asset_fs(name: &str) -> Result<Vec<u8>, String> {
    let candidates = [
        format!("android/app/src/main/assets/{name}"),
        format!("assets/{name}"),
        format!("../Burnout2-web/assets/{name}"),
    ];
    for path in &candidates {
        if let Ok(bytes) = std::fs::read(path) {
            return Ok(bytes);
        }
    }
    Err(format!("missing asset {name} in {:?}", candidates))
}
