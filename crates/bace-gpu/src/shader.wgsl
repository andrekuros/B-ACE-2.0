// Fixed-capacity batch of the generic medium-range missile and the energy aircraft.
// The Rust copy in model.rs is the same arithmetic in f32. bace-core remains f64.

const GDM2M: f32 = 100.0;
const G0: f32 = 9.80665;
const H_SUB: f32 = 0.01;

struct Flyout {
    pos: vec3<f32>,
    alive: f32,
    vel: vec3<f32>,
    mass: f32,
    acc: vec3<f32>,
    time_alive: f32,
    est_pos: vec3<f32>,
    pitbull: f32,
    est_vel: vec3<f32>,
    has_support: f32,
    tgt_pos: vec3<f32>,
    opening: f32,
    tgt_vel: vec3<f32>,
    hit: f32,
    hdg: f32,
    mach: f32,
    miss: f32,
    pad: f32,
}

struct Params {
    n_outer: u32,
    count: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read_write> flyouts: array<Flyout>;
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

fn air_at(h_m: f32) -> vec2<f32> {
    let z = clamp(h_m, 0.0, 20000.0);
    let r_earth = 6356766.0;
    let h = r_earth * z / (r_earth + z);
    let t0 = 288.15;
    let p0 = 101325.0;
    let lapse = 0.0065;
    let gas_r = 287.05287;
    let h_tropo = 11000.0;
    let t_tropo = t0 - lapse * h_tropo;
    var t: f32;
    var p: f32;
    if (h <= h_tropo) {
        t = t0 - lapse * h;
        p = p0 * pow(t / t0, G0 / (gas_r * lapse));
    } else {
        let p11 = p0 * pow(t_tropo / t0, G0 / (gas_r * lapse));
        t = t_tropo;
        p = p11 * exp(-G0 * (h - h_tropo) / (gas_r * t_tropo));
    }
    let rho = p / (gas_r * t);
    return vec2<f32>(rho, sqrt(1.4 * gas_r * t));
}

fn cd0(mach: f32) -> f32 {
    let m = max(mach, 0.0);
    if (m < 0.8) {
        return 0.30;
    }
    if (m < 1.1) {
        return 0.30 + (m - 0.8) / 0.3 * 0.40;
    }
    return 0.70 * pow(1.1 / m, 0.65);
}

fn closest_approach(r0: vec3<f32>, r1: vec3<f32>) -> f32 {
    let d = r1 - r0;
    let dd = dot(d, d);
    if (dd < 1e-12) {
        return length(r0);
    }
    let t = clamp(-dot(r0, d) / dd, 0.0, 1.0);
    return length(r0 + d * t);
}

fn die(m: ptr<function, Flyout>, code: f32) {
    (*m).alive = 0.0;
    (*m).miss = code;
}

fn step_missile(m: ptr<function, Flyout>, h: f32, tgt_pos: vec3<f32>, tgt_vel: vec3<f32>) -> bool {
    (*m).time_alive = (*m).time_alive + h;
    if ((*m).time_alive > 100.0) {
        die(m, 1.0);
        return false;
    }
    let pos_m = (*m).pos * GDM2M;
    let tgt_m = tgt_pos * GDM2M;
    let speed = max(length((*m).vel), 1.0);
    let vhat = (*m).vel / speed;
    let true_rel = tgt_m - pos_m;
    let true_range = length(true_rel);
    let off_bore = degrees(acos(clamp(dot(true_rel, vhat) / max(true_range, 1e-6), -1.0, 1.0)));
    let seeker_sees = true_range < (10.0 * 1852.0) * 1.2 && off_bore <= 45.0;
    if ((*m).pitbull > 0.5) {
        if (seeker_sees) {
            (*m).est_pos = tgt_pos;
            (*m).est_vel = tgt_vel;
        } else {
            (*m).est_pos = (*m).est_pos + (*m).est_vel * (h / GDM2M);
        }
    } else {
        if ((*m).has_support > 0.5) {
            (*m).est_pos = tgt_pos;
            (*m).est_vel = tgt_vel;
        } else {
            (*m).est_pos = (*m).est_pos + (*m).est_vel * (h / GDM2M);
        }
        let est_range = length((*m).est_pos * GDM2M - pos_m);
        if (est_range < 10.0 * 1852.0 && true_range < 10.0 * 1852.0 && seeker_sees) {
            (*m).pitbull = 1.0;
        }
    }

    let est_m = (*m).est_pos * GDM2M;
    var aim = est_m;
    let horiz = length(vec2<f32>(est_m.x - pos_m.x, est_m.z - pos_m.z));
    if ((*m).pitbull < 0.5) {
        aim.y = aim.y + clamp(0.25 * (horiz - 15000.0), 0.0, 8000.0);
    }
    let r = aim - pos_m;
    let vrel = (*m).est_vel - (*m).vel;
    let r2 = max(dot(r, r), 1.0);
    let omega = cross(r, vrel) / r2;
    var a_cmd = cross(omega, (*m).vel) * 4.0;
    let up = vec3<f32>(0.0, G0, 0.0);
    a_cmd = a_cmd + (up - vhat * dot(up, vhat));

    let air = air_at(pos_m.y);
    let q = 0.5 * air.x * speed * speed;
    let s = 3.14159265 * 0.178 * 0.178 / 4.0;
    let blend = min(h / 0.25, 1.0);
    (*m).acc = (*m).acc + (a_cmd - (*m).acc) * blend;
    (*m).acc = (*m).acc - vhat * dot((*m).acc, vhat);
    let a_lim = min(25.0 * q * s / (*m).mass, 40.0 * G0);
    let a_mag = length((*m).acc);
    if (a_mag > a_lim) {
        (*m).acc = (*m).acc * (a_lim / a_mag);
    }

    var thrust = 0.0;
    var mdot = 0.0;
    let t = (*m).time_alive;
    if (t < 4.0) {
        mdot = 30.0 / 4.0;
        thrust = 245.0 * G0 * mdot;
    } else if (t < 12.0) {
        mdot = 20.0 / 8.0;
        thrust = 245.0 * G0 * mdot;
    }
    let mach = speed / air.y;
    var cd = cd0(mach);
    if (thrust > 0.0) {
        cd = cd * 0.8;
    }
    let lat_force = (*m).mass * length((*m).acc);
    let drag = q * s * cd + 0.12 * lat_force * lat_force / max(q * s, 1.0);
    let axial = (thrust - drag) / (*m).mass;
    let accel = vhat * axial + (*m).acc + vec3<f32>(0.0, -G0, 0.0);
    let tgt_next = tgt_m + tgt_vel * h;
    (*m).vel = (*m).vel + accel * h;
    let new_pos_m = pos_m + (*m).vel * h;
    (*m).mass = max((*m).mass - mdot * h, 100.0);

    if (closest_approach(tgt_m - pos_m, tgt_next - new_pos_m) <= 12.0) {
        (*m).pos = new_pos_m / GDM2M;
        (*m).alive = 0.0;
        (*m).hit = 1.0;
        (*m).miss = 0.0;
        return true;
    }

    (*m).pos = new_pos_m / GDM2M;
    let v = length((*m).vel);
    (*m).mach = v / air.y;
    (*m).hdg = clamp_hdg(degrees(atan2((*m).vel.x, -(*m).vel.z)));
    if (new_pos_m.y <= 0.0) {
        die(m, 3.0);
    } else if (t > 12.0 && v < max(300.0, length(tgt_vel) * 1.05)) {
        die(m, 4.0);
    } else if ((*m).pitbull > 0.5) {
        let closing = -dot(tgt_next - new_pos_m, tgt_vel - (*m).vel) / max(true_range, 1.0);
        if (closing < 0.0) {
            (*m).opening = (*m).opening + h;
        } else {
            (*m).opening = 0.0;
        }
        if ((*m).opening > 1.0) {
            die(m, 5.0);
        }
    }
    return false;
}

fn outer_missile(m: ptr<function, Flyout>) {
    if ((*m).alive < 0.5) {
        return;
    }
    var tgt_pos = (*m).tgt_pos;
    let tgt_vel = (*m).tgt_vel;
    var hit = false;
    for (var i = 0u; i < 5u; i = i + 1u) {
        if ((*m).alive < 0.5) {
            break;
        }
        if (step_missile(m, H_SUB, tgt_pos, tgt_vel)) {
            hit = true;
            break;
        }
        if ((*m).alive < 0.5) {
            break;
        }
        tgt_pos = tgt_pos + tgt_vel * (H_SUB / GDM2M);
    }
    if (!hit) {
        (*m).tgt_pos = (*m).tgt_pos + tgt_vel * (0.05 / GDM2M);
    }
}

@compute @workgroup_size(64)
fn missile_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.count) {
        return;
    }
    var m = flyouts[i];
    for (var s = 0u; s < params.n_outer; s = s + 1u) {
        if (m.alive < 0.5) {
            break;
        }
        outer_missile(&m);
    }
    flyouts[i] = m;
}
