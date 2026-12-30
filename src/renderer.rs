use crate::assets::{CarModels, MeshVertex, TerrainData};
use crate::physics::{CarPhysics, Weather};
use glam::{Mat4, Vec3};
use std::sync::Arc;
use wgpu::util::DeviceExt;
use winit::window::Window;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    vp: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    sun_dir: [f32; 4],
    sun_col: [f32; 4],
    fog_col: [f32; 4],
    extra: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct UiVertex {
    pub pos: [f32; 2],
    pub color: [f32; 4],
}

struct GpuMesh {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    index_count: u32,
}

pub struct Renderer {
    pub surface: wgpu::Surface<'static>,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub config: wgpu::SurfaceConfiguration,
    depth_view: wgpu::TextureView,
    pipeline_opaque: wgpu::RenderPipeline,
    pipeline_trail: wgpu::RenderPipeline,
    pipeline_ui: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    uniform_stride: u64,
    bind_group: wgpu::BindGroup,
    terrain_mesh: Option<GpuMesh>,
    body_mesh: Option<GpuMesh>,
    wheel_mesh: Option<GpuMesh>,
    trail_vb: wgpu::Buffer,
    trail_ib: wgpu::Buffer,
    trail_index_count: u32,
    ui_vb: wgpu::Buffer,
    ui_vert_count: u32,
}

impl Renderer {
    pub fn new(window: Arc<Window>) -> Result<Self, String> {
        let size = window.inner_size();
        let mut selected = None;
        for backends in [wgpu::Backends::VULKAN, wgpu::Backends::GL] {
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends,
                ..Default::default()
            });
            let Ok(surface) = instance.create_surface(window.clone()) else { continue };
            let Some(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })) else { continue };
            let caps = surface.get_capabilities(&adapter);
            if caps.formats.is_empty() {
                continue;
            }
            let Ok((device, queue)) = pollster::block_on(adapter.request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("burnout2-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits()),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )) else { continue };
            selected = Some((surface, caps, device, queue));
            break;
        }
        let (surface, caps, device, queue) = selected.ok_or("No suitable Vulkan or GLES GPU adapter found")?;
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: caps.present_modes.first().copied().unwrap_or(wgpu::PresentMode::Fifo),
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let depth_view = Self::create_depth(&device, config.width, config.height);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("burnout2-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let align = device.limits().min_uniform_buffer_offset_alignment as u64;
        let uniform_size = std::mem::size_of::<Uniforms>() as u64;
        let uniform_stride = uniform_size.div_ceil(align) * align;

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniforms"),
            size: uniform_stride * 8,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(uniform_size),
                },
                count: None,
            }],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniform_buf,
                    offset: 0,
                    size: wgpu::BufferSize::new(uniform_size),
                }),
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<MeshVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 24, shader_location: 2 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 32, shader_location: 3 },
            ],
        };

        let pipeline_opaque = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("opaque"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[vbuf_layout.clone()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let pipeline_trail = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("trail"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[vbuf_layout],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: wgpu::DepthBiasState {
                    constant: -2,
                    slope_scale: -1.0,
                    clamp: 0.0,
                },
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let ui_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ui-pl"),
            bind_group_layouts: &[],
            push_constant_ranges: &[],
        });

        let pipeline_ui = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ui"),
            layout: Some(&ui_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_ui"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<UiVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 0, shader_location: 0 },
                        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 8, shader_location: 1 },
                    ],
                }],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_ui"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Always,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let trail_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trail-vb"),
            size: (512 * 4 * std::mem::size_of::<MeshVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let trail_ib = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trail-ib"),
            size: (512 * 6 * 4) as u64,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let ui_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ui-vb"),
            size: (256 * std::mem::size_of::<UiVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Ok(Self {
            surface,
            device,
            queue,
            config,
            depth_view,
            pipeline_opaque,
            pipeline_trail,
            pipeline_ui,
            uniform_buf,
            uniform_stride,
            bind_group,
            terrain_mesh: None,
            body_mesh: None,
            wheel_mesh: None,
            trail_vb,
            trail_ib,
            trail_index_count: 0,
            ui_vb,
            ui_vert_count: 0,
        })
    }

    pub fn set_world(&mut self, terrain: &TerrainData, car: &CarModels) {
        self.terrain_mesh = Self::build_terrain_mesh(&self.device, terrain);
        self.body_mesh = Self::upload_mesh(&self.device, &car.body.vertices, &car.body.indices);
        self.wheel_mesh = Self::upload_mesh(&self.device, &car.wheel.vertices, &car.wheel.indices);
    }

    fn create_depth(device: &wgpu::Device, w: u32, h: u32) -> wgpu::TextureView {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth"),
            size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        tex.create_view(&Default::default())
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.depth_view = Self::create_depth(&self.device, width, height);
    }

    fn upload_mesh(device: &wgpu::Device, verts: &[MeshVertex], indices: &[u32]) -> Option<GpuMesh> {
        if verts.is_empty() || indices.is_empty() {
            return None;
        }
        let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh-vb"),
            contents: bytemuck::cast_slice(verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh-ib"),
            contents: bytemuck::cast_slice(indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        Some(GpuMesh { vb, ib, index_count: indices.len() as u32 })
    }

    fn build_terrain_mesh(device: &wgpu::Device, terrain: &TerrainData) -> Option<GpuMesh> {
        let grid = 160usize;
        let size = terrain.near.size;
        let half = size * 0.5;
        let step = size / grid as f32;

        let mut verts = Vec::with_capacity((grid + 1) * (grid + 1));
        for gz in 0..=grid {
            let z = -half + gz as f32 * step;
            for gx in 0..=grid {
                let x = -half + gx as f32 * step;
                let y = terrain.height(x, z);
                let n = terrain.normal(x, z);
                let surf = terrain.surface(x, z);
                verts.push(MeshVertex {
                    pos: [x, y, z],
                    normal: n.to_array(),
                    uv: [gx as f32 / grid as f32, gz as f32 / grid as f32],
                    color: [surf.road, surf.worn, surf.loose, surf.rock],
                });
            }
        }

        let mut indices = Vec::with_capacity(grid * grid * 6);
        let stride = (grid + 1) as u32;
        for gz in 0..grid as u32 {
            for gx in 0..grid as u32 {
                let a = gz * stride + gx;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }

        Self::upload_mesh(device, &verts, &indices)
    }

    pub fn update_ui(&mut self, rects: &[([f32; 4], [f32; 4])]) {
        let mut verts = Vec::with_capacity(rects.len() * 6);
        for (r, c) in rects {
            let [x0, y0, x1, y1] = *r;
            verts.push(UiVertex { pos: [x0, y0], color: *c });
            verts.push(UiVertex { pos: [x1, y0], color: *c });
            verts.push(UiVertex { pos: [x1, y1], color: *c });
            verts.push(UiVertex { pos: [x0, y0], color: *c });
            verts.push(UiVertex { pos: [x1, y1], color: *c });
            verts.push(UiVertex { pos: [x0, y1], color: *c });
        }
        self.ui_vert_count = verts.len() as u32;
        if !verts.is_empty() {
            self.queue.write_buffer(&self.ui_vb, 0, bytemuck::cast_slice(&verts));
        }
    }

    pub fn render(&mut self, car: Option<&CarPhysics>, weather: Weather, cockpit: bool) -> Result<(), wgpu::SurfaceError> {
        let frame = self.surface.get_current_texture()?;
        let view = frame.texture.create_view(&Default::default());

        let fc = weather.fog_color();
        if let Some(car) = car {
            let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
            let proj = Mat4::perspective_rh(62.0f32.to_radians(), aspect, 0.25, 1600.0);

            let fwd = Vec3::new(car.yaw.sin(), 0.0, car.yaw.cos());
            let cam_pos = if cockpit {
                car.pos + Vec3::new(0.0, 1.15, 0.0) + fwd * 0.22
            } else {
                car.pos - fwd * 5.8 + Vec3::new(0.0, 2.35, 0.0)
            };
            let cam_target = if cockpit {
                cam_pos + fwd * 12.0 + Vec3::new(0.0, -0.3, 0.0)
            } else {
                car.pos + fwd * 4.0 + Vec3::new(0.0, 0.85, 0.0)
            };
            let view_mat = Mat4::look_at_rh(cam_pos, cam_target, Vec3::Y);
            let vp = (proj * view_mat).to_cols_array_2d();

            let (wet, snow, fog_d, sun_i) = weather.params();
            let sd = weather.sun_dir();
            let sc = weather.sun_color();

            let write_u = |slot: u64, model: Mat4, extra: [f32; 4]| {
                let u = Uniforms {
                    vp,
                    model: model.to_cols_array_2d(),
                    cam_pos: [cam_pos.x, cam_pos.y, cam_pos.z, 1.0],
                    sun_dir: [sd.x, sd.y, sd.z, sun_i],
                    sun_col: [sc[0], sc[1], sc[2], wet],
                    fog_col: [fc[0], fc[1], fc[2], fog_d],
                    extra,
                };
                self.queue.write_buffer(&self.uniform_buf, slot * self.uniform_stride, bytemuck::bytes_of(&u));
            };

            write_u(0, Mat4::IDENTITY, [snow, 0.0, 1.0, 0.0]);
            write_u(1, car.body_matrix(), [snow, car.car_mud, 0.0, 0.0]);
            for w in 0..4 {
                write_u(2 + w as u64, car.wheel_matrix(w), [snow, car.car_mud, 0.0, 0.0]);
            }
            write_u(6, Mat4::IDENTITY, [snow, 0.0, 0.0, 1.0]);

            self.queue.write_buffer(&self.trail_vb, 0, bytemuck::cast_slice(&car.trail_verts));
            self.queue.write_buffer(&self.trail_ib, 0, bytemuck::cast_slice(&car.trail_indices));
            self.trail_index_count = car.trail_indices.len() as u32;
        }

        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: fc[0] as f64 * 0.7,
                            g: fc[1] as f64 * 0.7,
                            b: fc[2] as f64 * 0.7,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            if car.is_some() {
                rp.set_pipeline(&self.pipeline_opaque);
                if let Some(tm) = &self.terrain_mesh {
                    rp.set_bind_group(0, &self.bind_group, &[0]);
                    rp.set_vertex_buffer(0, tm.vb.slice(..));
                    rp.set_index_buffer(tm.ib.slice(..), wgpu::IndexFormat::Uint32);
                    rp.draw_indexed(0..tm.index_count, 0, 0..1);
                }

                if let Some(bm) = &self.body_mesh {
                    rp.set_bind_group(0, &self.bind_group, &[self.uniform_stride as u32]);
                    rp.set_vertex_buffer(0, bm.vb.slice(..));
                    rp.set_index_buffer(bm.ib.slice(..), wgpu::IndexFormat::Uint32);
                    rp.draw_indexed(0..bm.index_count, 0, 0..1);
                }

                if let Some(wm) = &self.wheel_mesh {
                    rp.set_vertex_buffer(0, wm.vb.slice(..));
                    rp.set_index_buffer(wm.ib.slice(..), wgpu::IndexFormat::Uint32);
                    for w in 0..4 {
                        rp.set_bind_group(0, &self.bind_group, &[((2 + w) as u64 * self.uniform_stride) as u32]);
                        rp.draw_indexed(0..wm.index_count, 0, 0..1);
                    }
                }

                if self.trail_index_count > 0 {
                    rp.set_pipeline(&self.pipeline_trail);
                    rp.set_bind_group(0, &self.bind_group, &[(6 * self.uniform_stride) as u32]);
                    rp.set_vertex_buffer(0, self.trail_vb.slice(..));
                    rp.set_index_buffer(self.trail_ib.slice(..), wgpu::IndexFormat::Uint32);
                    rp.draw_indexed(0..self.trail_index_count, 0, 0..1);
                }
            }

            if self.ui_vert_count > 0 {
                rp.set_pipeline(&self.pipeline_ui);
                rp.set_vertex_buffer(0, self.ui_vb.slice(..));
                rp.draw(0..self.ui_vert_count, 0..1);
            }
        }

        self.queue.submit(Some(encoder.finish()));
        frame.present();
        Ok(())
    }
}
