use winit::event_loop::EventLoop;

fn main() {
    let event_loop = EventLoop::new().expect("event loop");
    burnout2_rust::run_event_loop(event_loop);
}
