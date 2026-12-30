pub mod assets;
pub mod physics;
pub mod renderer;

use assets::{load_car_glb, RgbaMap, TerrainData, TrackJson};
use physics::{CarPhysics, DriveInput, Weather};
use renderer::Renderer;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, TouchPhase, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

struct GameApp {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    terrain: Option<TerrainData>,
    car_models: Option<assets::CarModels>,
    car: Option<CarPhysics>,
    weather: Weather,
    cockpit: bool,
    keys: HashMap<KeyCode, bool>,
    touches: HashMap<u64, [f32; 2]>, // normalized 0..1 screen coords
    last_frame: Instant,
}

impl GameApp {
    fn load_with(read_fn: impl Fn(&str) -> Result<Vec<u8>, String>) -> Result<(TerrainData, assets::CarModels, CarPhysics), String> {
        let track_bytes = read_fn("track.json")?;
        let track: TrackJson = serde_json::from_slice(&track_bytes).map_err(|e| e.to_string())?;
        let height_bytes = read_fn("height.bin")?;
        let splat = RgbaMap::from_webp(&read_fn("splat.webp")?)?;
        let aux = RgbaMap::from_webp(&read_fn("aux.webp")?)?;
        let terrain = TerrainData::decode(&height_bytes, track, splat, aux);
        let car_models = load_car_glb(&read_fn("rally.glb")?)?;
        let car = CarPhysics::new(&terrain);
        Ok((terrain, car_models, car))
    }

    fn new(read_fn: impl Fn(&str) -> Result<Vec<u8>, String>) -> Self {
        match Self::load_with(read_fn) {
            Ok((terrain, car_models, car)) => Self {
                window: None,
                renderer: None,
                terrain: Some(terrain),
                car_models: Some(car_models),
                car: Some(car),
                weather: Weather::GoldenHour,
                cockpit: false,
                keys: HashMap::new(),
                touches: HashMap::new(),
                last_frame: Instant::now(),
            },
            Err(e) => {
                log::error!("Asset load failed: {e}");
                Self {
                    window: None,
                    renderer: None,
                    terrain: None,
                    car_models: None,
                    car: None,
                    weather: Weather::GoldenHour,
                    cockpit: false,
                    keys: HashMap::new(),
                    touches: HashMap::new(),
                    last_frame: Instant::now(),
                }
            }
        }
    }

    fn gather_input(&self) -> DriveInput {
        let mut inp = DriveInput::default();
        if *self.keys.get(&KeyCode::KeyW).unwrap_or(&false) || *self.keys.get(&KeyCode::ArrowUp).unwrap_or(&false) {
            inp.throttle = 1.0;
        }
        if *self.keys.get(&KeyCode::KeyS).unwrap_or(&false) || *self.keys.get(&KeyCode::ArrowDown).unwrap_or(&false) {
            inp.brake = 1.0;
        }
        if *self.keys.get(&KeyCode::KeyA).unwrap_or(&false) || *self.keys.get(&KeyCode::ArrowLeft).unwrap_or(&false) {
            inp.steer -= 1.0;
        }
        if *self.keys.get(&KeyCode::KeyD).unwrap_or(&false) || *self.keys.get(&KeyCode::ArrowRight).unwrap_or(&false) {
            inp.steer += 1.0;
        }
        if *self.keys.get(&KeyCode::Space).unwrap_or(&false) {
            inp.handbrake = true;
        }

        for &[nx, ny] in self.touches.values() {
            if ny > 0.55 {
                if nx < 0.20 {
                    inp.steer = -1.0;
                } else if nx < 0.40 {
                    inp.steer = 1.0;
                } else if nx > 0.80 {
                    inp.throttle = 1.0;
                } else if nx > 0.60 {
                    if ny < 0.78 {
                        inp.handbrake = true;
                    } else {
                        inp.brake = 1.0;
                    }
                }
            }
        }
        inp
    }

    fn build_touch_ui(&self, inp: DriveInput) -> Vec<([f32; 4], [f32; 4])> {
        let active = [1.0, 0.76, 0.12, 0.55];
        let idle = [0.12, 0.14, 0.18, 0.42];
        vec![
            // Left steer
            ([-0.94, -0.90, -0.68, -0.50], if inp.steer < -0.5 { active } else { idle }),
            // Right steer
            ([-0.64, -0.90, -0.38, -0.50], if inp.steer > 0.5 { active } else { idle }),
            // Brake
            ([0.36, -0.90, 0.60, -0.58], if inp.brake > 0.5 { active } else { idle }),
            // Handbrake
            ([0.36, -0.54, 0.60, -0.26], if inp.handbrake { active } else { idle }),
            // Throttle
            ([0.64, -0.90, 0.94, -0.38], if inp.throttle > 0.5 { active } else { idle }),
            // Top bar: Reset, Camera, Weather
            ([-0.22, 0.78, -0.08, 0.94], [0.15, 0.16, 0.20, 0.48]),
            ([-0.05, 0.78, 0.09, 0.94], if self.cockpit { active } else { [0.15, 0.16, 0.20, 0.48] }),
            ([0.12, 0.78, 0.28, 0.94], [0.22, 0.42, 0.68, 0.55]),
        ]
    }
}

impl ApplicationHandler for GameApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            let attrs = Window::default_attributes().with_title("Burnout 2 Rust");
            if let Ok(win) = event_loop.create_window(attrs) {
                let win = Arc::new(win);
                match Renderer::new(win.clone()) {
                    Ok(mut r) => {
                        if let (Some(terrain), Some(car_models)) = (&self.terrain, &self.car_models) {
                            r.set_world(terrain, car_models);
                        }
                        self.renderer = Some(r);
                    }
                    Err(e) => log::error!("Renderer init failed: {e}"),
                }
                win.request_redraw();
                self.window = Some(win);
            }
        }
    }

    fn suspended(&mut self, _event_loop: &ActiveEventLoop) {
        self.renderer = None;
        self.window = None;
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(r) = &mut self.renderer {
                    r.resize(size.width, size.height);
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    let pressed = event.state == ElementState::Pressed;
                    if pressed && !event.repeat {
                        match code {
                            KeyCode::KeyC => self.cockpit = !self.cockpit,
                            KeyCode::KeyV => self.weather = self.weather.next(),
                            KeyCode::KeyR => {
                                if let (Some(car), Some(terrain)) = (&mut self.car, &self.terrain) {
                                    car.reset(terrain);
                                }
                            }
                            _ => {}
                        }
                    }
                    self.keys.insert(code, pressed);
                }
            }
            WindowEvent::Touch(t) => {
                if let Some(win) = &self.window {
                    let s = win.inner_size();
                    let nx = (t.location.x as f32) / (s.width.max(1) as f32);
                    let ny = (t.location.y as f32) / (s.height.max(1) as f32);
                    match t.phase {
                        TouchPhase::Started => {
                            if ny < 0.14 {
                                if (0.39..0.46).contains(&nx) {
                                    if let (Some(car), Some(terrain)) = (&mut self.car, &self.terrain) {
                                        car.reset(terrain);
                                    }
                                } else if (0.47..0.55).contains(&nx) {
                                    self.cockpit = !self.cockpit;
                                } else if (0.56..0.65).contains(&nx) {
                                    self.weather = self.weather.next();
                                }
                            }
                            self.touches.insert(t.id, [nx, ny]);
                        }
                        TouchPhase::Moved => {
                            self.touches.insert(t.id, [nx, ny]);
                        }
                        TouchPhase::Ended | TouchPhase::Cancelled => {
                            self.touches.remove(&t.id);
                        }
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - self.last_frame).as_secs_f32();
                self.last_frame = now;

                let inp = self.gather_input();
                let mut ui = self.build_touch_ui(inp);
                if let (Some(car), Some(terrain)) = (&mut self.car, &self.terrain) {
                    car.step(dt, inp, terrain, self.weather);
                } else {
                    // Red status bar if assets failed to load
                    ui.push(([-0.5, 0.4, 0.5, 0.6], [0.9, 0.15, 0.1, 0.95]));
                }
                if let Some(r) = &mut self.renderer {
                    if let Some(w) = &self.window {
                        let s = w.inner_size();
                        if s.width > 0 && s.height > 0 && (s.width != r.config.width || s.height != r.config.height) {
                            r.resize(s.width, s.height);
                        }
                    }
                    r.update_ui(&ui);
                    match r.render(self.car.as_ref(), self.weather, self.cockpit) {
                        Ok(()) => {}
                        Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                            if let Some(w) = &self.window {
                                let s = w.inner_size();
                                r.resize(s.width, s.height);
                            }
                        }
                        Err(e) => log::warn!("render err: {e:?}"),
                    }
                }
                if let Some(w) = &self.window {
                    w.request_redraw();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }
}

#[cfg(not(target_os = "android"))]
pub fn run_event_loop(event_loop: EventLoop<()>) {
    let mut app = GameApp::new(assets::read_asset_fs);
    let _ = event_loop.run_app(&mut app);
}

#[cfg(target_os = "android")]
#[no_mangle]
pub extern "C" fn android_main(app: winit::platform::android::activity::AndroidApp) {
    use std::io::Read;
    use winit::platform::android::EventLoopBuilderExtAndroid;
    android_logger::init_once(
        android_logger::Config::default().with_max_level(log::LevelFilter::Info),
    );
    std::panic::set_hook(Box::new(|info| {
        log::error!("PANIC: {info}");
    }));
    let am = app.asset_manager();
    let mut game = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        GameApp::new(|name| {
            let cname = std::ffi::CString::new(name).map_err(|e| e.to_string())?;
            let mut asset = am
                .open(&cname)
                .ok_or_else(|| format!("missing android asset: {name}"))?;
            let mut buf = Vec::new();
            asset.read_to_end(&mut buf).map_err(|e| e.to_string())?;
            Ok(buf)
        })
    })) {
        Ok(g) => g,
        Err(_) => {
            log::error!("Caught panic during GameApp::new");
            GameApp::new(|_| Err("panic during asset load".to_string()))
        }
    };
    if let Ok(event_loop) = EventLoop::builder().with_android_app(app).build() {
        let _ = event_loop.run_app(&mut game);
    }
}
