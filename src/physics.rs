use crate::assets::{MeshVertex, TerrainData};
use glam::{Mat4, Quat, Vec3};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Weather {
    Rain,
    Storm,
    Dawn,
    GoldenHour,
    Snow,
}

impl Weather {
    pub fn next(self) -> Self {
        match self {
            Self::Rain => Self::Storm,
            Self::Storm => Self::Dawn,
            Self::Dawn => Self::GoldenHour,
            Self::GoldenHour => Self::Snow,
            Self::Snow => Self::Rain,
        }
    }

    pub fn sun_dir(self) -> Vec3 {
        let (elev, rot): (f32, f32) = match self {
            Self::Rain => (58.0, -0.19),
            Self::Storm => (40.0, -0.15),
            Self::Dawn => (21.0, -0.05),
            Self::GoldenHour => (8.0, -0.12),
            Self::Snow => (28.0, -0.08),
        };
        let e = elev.to_radians();
        Vec3::new(rot.sin() * e.cos(), e.sin(), rot.cos() * e.cos()).normalize()
    }

    pub fn sun_color(self) -> [f32; 3] {
        match self {
            Self::Rain => [0.96, 0.98, 1.0],
            Self::Storm => [0.75, 0.85, 1.0],
            Self::Dawn => [1.0, 0.83, 0.63],
            Self::GoldenHour => [1.0, 0.62, 0.30],
            Self::Snow => [0.95, 0.97, 1.05],
        }
    }

    pub fn fog_color(self) -> [f32; 3] {
        match self {
            Self::Rain => [0.74, 0.80, 0.84],
            Self::Storm => [0.46, 0.52, 0.58],
            Self::Dawn => [0.92, 0.84, 0.76],
            Self::GoldenHour => [1.05, 0.84, 0.62],
            Self::Snow => [0.88, 0.93, 1.0],
        }
    }

    pub fn params(self) -> (f32, f32, f32, f32) {
        // (wet, snow, fog_density, sun_intensity)
        match self {
            Self::Rain => (1.0, 0.0, 0.0022, 1.6),
            Self::Storm => (1.0, 0.0, 0.0042, 0.9),
            Self::Dawn => (0.8, 0.0, 0.0026, 2.8),
            Self::GoldenHour => (0.35, 0.0, 0.0036, 3.6),
            Self::Snow => (0.25, 1.0, 0.0032, 2.4),
        }
    }
}

#[derive(Default, Copy, Clone)]
pub struct DriveInput {
    pub throttle: f32,
    pub brake: f32,
    pub steer: f32, // -1 (left) .. +1 (right)
    pub handbrake: bool,
}

#[derive(Copy, Clone, Default)]
pub struct WheelState {
    pub local_pos: Vec3,
    pub steer: f32,
    pub ang: f32,
    pub mud: f32,
    pub snow: f32,
    pub last_trail: Option<[f32; 3]>,
}

pub struct CarPhysics {
    pub pos: Vec3,
    pub vel: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    pub steer_angle: f32,
    pub car_mud: f32,
    pub wheels: [WheelState; 4],
    pub trail_verts: Vec<MeshVertex>,
    pub trail_indices: Vec<u32>,
    trail_head: usize,
}

const MAX_TRAIL_SEGS: usize = 512;

impl CarPhysics {
    pub fn new(terrain: &TerrainData) -> Self {
        let (pos, yaw) = terrain.start_pose();
        let wheel_offsets = [
            Vec3::new(-0.79, 0.33, 1.28),  // FL
            Vec3::new(0.79, 0.33, 1.28),   // FR
            Vec3::new(-0.79, 0.33, -1.27), // RL
            Vec3::new(0.79, 0.33, -1.27),  // RR
        ];
        Self {
            pos,
            vel: Vec3::ZERO,
            yaw,
            pitch: 0.0,
            roll: 0.0,
            steer_angle: 0.0,
            car_mud: 0.0,
            wheels: wheel_offsets.map(|local_pos| WheelState {
                local_pos,
                ..Default::default()
            }),
            trail_verts: vec![
                MeshVertex {
                    pos: [0.0; 3],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0; 2],
                    color: [0.0; 4],
                };
                MAX_TRAIL_SEGS * 4
            ],
            trail_indices: {
                let mut idx = Vec::with_capacity(MAX_TRAIL_SEGS * 6);
                for s in 0..MAX_TRAIL_SEGS as u32 {
                    let b = s * 2;
                    idx.extend_from_slice(&[b, b + 1, b + 2, b + 2, b + 1, b + 3]);
                }
                idx
            },
            trail_head: 0,
        }
    }

    pub fn reset(&mut self, terrain: &TerrainData) {
        let (pos, yaw) = terrain.start_pose();
        self.pos = pos;
        self.vel = Vec3::ZERO;
        self.yaw = yaw;
        self.pitch = 0.0;
        self.roll = 0.0;
        self.car_mud = 0.0;
        for w in &mut self.wheels {
            w.last_trail = None;
            w.mud = 0.0;
            w.snow = 0.0;
        }
    }

    pub fn step(&mut self, dt: f32, input: DriveInput, terrain: &TerrainData, weather: Weather) {
        let dt = dt.clamp(0.001, 0.05);
        let (wet, snow_lvl, _, _) = weather.params();

        let fwd = Vec3::new(self.yaw.sin(), 0.0, self.yaw.cos());
        let right = Vec3::new(fwd.z, 0.0, -fwd.x);

        let v_fwd = self.vel.dot(fwd);
        let v_side = self.vel.dot(right);
        let speed = self.vel.length();

        let target_steer = input.steer * 0.52 / (1.0 + speed * 0.028);
        self.steer_angle += (target_steer - self.steer_angle) * (dt * 10.0).min(1.0);

        let mut avg_mud = 0.0;
        let mut avg_snow = 0.0;
        let mut avg_grip = 0.0;

        for (i, w) in self.wheels.iter_mut().enumerate() {
            let wx = self.pos.x + right.x * w.local_pos.x + fwd.x * w.local_pos.z;
            let wz = self.pos.z + right.z * w.local_pos.x + fwd.z * w.local_pos.z;
            let surf = terrain.surface(wx, wz);

            let mud = (((1.0 - surf.road) * 0.85
                + surf.loose * 0.65
                + surf.worn * surf.road * 0.75
                + surf.water * 6.0)
                * (0.25 + 0.75 * wet))
                .clamp(0.0, 1.0);
            let snw = if snow_lvl > 0.0 {
                ((1.0 - surf.road * 0.28 + surf.loose * 0.5 + surf.worn * 0.4) * snow_lvl)
                    .clamp(0.0, 1.0)
            } else {
                0.0
            };

            w.mud = mud;
            w.snow = snw;
            w.steer = if i < 2 { -self.steer_angle } else { 0.0 };
            w.ang = (w.ang + (v_fwd / 0.33) * dt) % std::f32::consts::TAU;

            let grip = (1.0 - 0.28 * mud - 0.24 * snw).max(0.35);
            avg_mud += mud * 0.25;
            avg_snow += snw * 0.25;
            avg_grip += grip * 0.25;
        }

        // Accumulate mud on car body
        self.car_mud = (self.car_mud + dt * avg_mud * (speed / 25.0).min(1.0) * 0.15)
            .clamp(0.0, 0.92);

        // Drive, brake, drag, and lateral grip
        let engine_force = input.throttle * 19.5 * (0.75 + 0.25 * avg_grip);
        let brake_force = if input.brake > 0.05 {
            if v_fwd > 0.8 {
                -input.brake * 28.0
            } else {
                -input.brake * 10.5
            }
        } else {
            0.0
        };
        let mud_snow_drag = (avg_mud * 0.14 + avg_snow * 0.15) * speed;
        let aero_drag = 0.008 * v_fwd * v_fwd.abs() + 0.35 * v_fwd;

        let new_fwd = v_fwd + (engine_force + brake_force - aero_drag - mud_snow_drag) * dt;
        let lat_damp = if input.handbrake { 2.2 } else { 7.5 * avg_grip };
        let new_side = v_side * (-lat_damp * dt).exp();

        self.vel = fwd * new_fwd + right * new_side;
        self.pos += self.vel * dt;

        // Yaw rate from steering
        let turn_factor = (v_fwd / 2.8).clamp(-1.0, 1.0);
        let hb_boost = if input.handbrake { 1.45 } else { 1.0 };
        self.yaw += self.steer_angle * turn_factor * 2.65 * hb_boost * dt;

        // Snap to terrain height & align pitch/roll
        let ground_y = terrain.height(self.pos.x, self.pos.z);
        let n = terrain.normal(self.pos.x, self.pos.z);
        self.pos.y = ground_y;

        let target_pitch = -n.dot(fwd).asin();
        let target_roll = n.dot(right).asin();
        self.pitch += (target_pitch - self.pitch) * (dt * 12.0).min(1.0);
        self.roll += (target_roll - self.roll) * (dt * 12.0).min(1.0);

        // Emit tire trails only on brakes OR in snow
        let braking = input.brake > 0.15 || input.handbrake;
        for w in &mut self.wheels {
            if braking || w.snow > 0.15 {
                let wx = self.pos.x + right.x * w.local_pos.x + fwd.x * w.local_pos.z;
                let wz = self.pos.z + right.z * w.local_pos.x + fwd.z * w.local_pos.z;
                let wy = terrain.height(wx, wz) + 0.03;
                let cur = [wx, wy, wz];
                if let Some(prev) = w.last_trail {
                    let dx = cur[0] - prev[0];
                    let dz = cur[2] - prev[2];
                    let dist = (dx * dx + dz * dz).sqrt();
                    if dist > 0.35 && dist < 4.0 {
                        let nx = -dz / dist * 0.14;
                        let nz = dx / dist * 0.14;
                        let seg = self.trail_head % MAX_TRAIL_SEGS;
                        self.trail_head += 1;
                        let base = seg * 2;
                        let trail_col = if w.snow > 0.15 {
                            [0.62, 0.72, 0.86, 0.75]
                        } else {
                            [0.06, 0.06, 0.07, 0.70]
                        };
                        self.trail_verts[base] = MeshVertex {
                            pos: [cur[0] - nx, cur[1], cur[2] - nz],
                            normal: [0.0, 1.0, 0.0],
                            uv: [0.0, 0.0],
                            color: trail_col,
                        };
                        self.trail_verts[base + 1] = MeshVertex {
                            pos: [cur[0] + nx, cur[1], cur[2] + nz],
                            normal: [0.0, 1.0, 0.0],
                            uv: [1.0, 0.0],
                            color: trail_col,
                        };
                    }
                }
                w.last_trail = Some(cur);
            } else {
                w.last_trail = None;
            }
        }
    }

    pub fn body_matrix(&self) -> Mat4 {
        let rot = Quat::from_euler(glam::EulerRot::YXZ, self.yaw, self.pitch, self.roll);
        Mat4::from_rotation_translation(rot, self.pos)
    }

    pub fn wheel_matrix(&self, idx: usize) -> Mat4 {
        let w = &self.wheels[idx];
        let body = self.body_matrix();
        let snk = w.snow * 0.09;
        let flip = if w.local_pos.x < 0.0 {
            std::f32::consts::PI
        } else {
            0.0
        };
        let local = Mat4::from_translation(Vec3::new(w.local_pos.x, w.local_pos.y - snk, w.local_pos.z))
            * Mat4::from_rotation_y(w.steer + flip)
            * Mat4::from_rotation_x(if w.local_pos.x < 0.0 { -w.ang } else { w.ang });
        body * local
    }
}
