const GRAVITY_GDM: f32 = 0.0981;

struct Aircraft {
    pos: vec3<f32>,
    hdg: f32,
    pitch: f32,
    speed: f32,
    hdg_cmd: f32,
    level_cmd: f32,
    g_cmd: f32,
    max_speed: f32,
    max_g: f32,
    max_level: f32,
    min_level: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
}

struct Params {
    n_outer: u32,
    count: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read_write> aircraft: array<Aircraft>;
@group(0) @binding(1) var<uniform> params: Params;

fn clamp_hdg(hdg: f32) -> f32 {
    var x = hdg + 180.0;
    x = x - floor(x / 360.0) * 360.0;
    if (x < 0.0) {
        x = x + 360.0;
    }
    var h = x - 180.0;
    if (h <= -180.0) {
        h = h + 360.0;
    }
    return h;
}

fn alt_speed_factor(alt: f32) -> f32 {
    return 0.2 * alt / 76.2 + 0.8;
}

fn alt_g_factor(alt: f32) -> f32 {
    return max(-0.5 * alt / 76.2 + 1.5, 0.3);
}

fn tick_aircraft(a: ptr<function, Aircraft>, dt: f32) {
    let hdg_diff = clamp_hdg((*a).hdg_cmd - (*a).hdg);
    let g_lim = clamp((*a).g_cmd, 1.0, (*a).max_g * alt_g_factor((*a).pos.y));
    let turn_rate = degrees(g_lim * GRAVITY_GDM / max((*a).speed, 1e-3));
    let step = clamp(hdg_diff, -turn_rate * dt, turn_rate * dt);
    (*a).hdg = clamp_hdg((*a).hdg + step);
    let level_diff = (*a).level_cmd - (*a).pos.y;
    let desired_pitch = clamp(level_diff, -15.0, 35.0);
    (*a).pitch = (*a).pitch + clamp(desired_pitch - (*a).pitch, -0.5, 0.5);
    let v_top = (*a).max_speed * alt_speed_factor((*a).pos.y);
    let omega = abs(step / max(dt, 1e-9)) * 0.017453292;
    let n_turn = omega * (*a).speed / GRAVITY_GDM;
    let accel = (v_top - (*a).speed) / 25.0
        - 0.0019 * n_turn * n_turn
        - GRAVITY_GDM * sin(radians((*a).pitch));
    (*a).speed = clamp((*a).speed + accel * dt, 0.45 * v_top, 1.05 * v_top);
    let rad = radians((*a).hdg);
    (*a).pos.x = (*a).pos.x + sin(rad) * (*a).speed * dt;
    (*a).pos.y = clamp(
        (*a).pos.y + sin(radians((*a).pitch)) * (*a).speed * dt,
        (*a).min_level,
        (*a).max_level,
    );
    (*a).pos.z = (*a).pos.z - cos(rad) * (*a).speed * dt;
}

@compute @workgroup_size(64)
fn aircraft_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.count) {
        return;
    }
    var a = aircraft[i];
    for (var s = 0u; s < params.n_outer; s = s + 1u) {
        tick_aircraft(&a, 0.05);
    }
    aircraft[i] = a;
}
