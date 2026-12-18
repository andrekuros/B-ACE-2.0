//! f32 batch of the generic missile and the energy aircraft.
//!
//! The arithmetic matches `shader.wgsl`. `bace-core` is the f64 reference the
//! tests compare both against.

use bytemuck::{Pod, Zeroable};

pub const MISS_NONE: f32 = 0.0;
pub const MISS_TIMEOUT: f32 = 1.0;
pub const MISS_GROUND: f32 = 3.0;
pub const MISS_ENERGY: f32 = 4.0;
pub const MISS_OVERSHOOT: f32 = 5.0;

const GDM2M: f32 = 100.0;
const G0: f32 = 9.80665;
const GRAVITY_GDM: f32 = 0.0981;
const H_SUB: f32 = 0.01;
const DT_OUTER: f32 = 0.05;

/// One in-flight generic missile and a constant-velocity target. 128 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Flyout {
    pub pos: [f32; 3],
    pub alive: f32,
    pub vel: [f32; 3],
    pub mass: f32,
    pub acc: [f32; 3],
    pub time_alive: f32,
    pub est_pos: [f32; 3],
    pub pitbull: f32,
    pub est_vel: [f32; 3],
    pub has_support: f32,
    pub tgt_pos: [f32; 3],
    pub opening: f32,
    pub tgt_vel: [f32; 3],
    pub hit: f32,
    pub hdg: f32,
    pub mach: f32,
    pub miss: f32,
    pub pad: f32,
}

/// One energy aircraft with its commanded heading, level and load factor.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Aircraft {
    pub pos: [f32; 3],
    pub hdg: f32,
    pub pitch: f32,
    pub speed: f32,
    pub hdg_cmd: f32,
    pub level_cmd: f32,
    pub g_cmd: f32,
    pub max_speed: f32,
    pub max_g: f32,
    pub max_level: f32,
    pub min_level: f32,
    pub pad0: f32,
    pub pad1: f32,
    pub pad2: f32,
}

const _: () = assert!(std::mem::size_of::<Flyout>() == 128);
const _: () = assert!(std::mem::size_of::<Aircraft>() == 64);

fn clamp_hdg(hdg: f32) -> f32 {
    let mut x = hdg + 180.0;
    x -= (x / 360.0).floor() * 360.0;
    if x < 0.0 {
        x += 360.0;
    }
    let mut h = x - 180.0;
    if h <= -180.0 {
        h += 360.0;
    }
    h
}

fn air_at(h_m: f32) -> (f32, f32) {
    let z = h_m.clamp(0.0, 20_000.0);
    let r_earth = 6_356_766.0;
    let h = r_earth * z / (r_earth + z);
    let t0 = 288.15;
    let p0 = 101_325.0;
    let lapse = 0.0065;
    let gas_r = 287.05287;
    let h_tropo = 11_000.0;
    let t_tropo = t0 - lapse * h_tropo;
    let (t, p) = if h <= h_tropo {
        let t = t0 - lapse * h;
        (t, p0 * (t / t0).powf(G0 / (gas_r * lapse)))
    } else {
        let p11 = p0 * (t_tropo / t0).powf(G0 / (gas_r * lapse));
        (
            t_tropo,
            p11 * (-G0 * (h - h_tropo) / (gas_r * t_tropo)).exp(),
        )
    };
    (p / (gas_r * t), (1.4 * gas_r * t).sqrt())
}

fn cd0(mach: f32) -> f32 {
    let m = mach.max(0.0);
    if m < 0.8 {
        0.30
    } else if m < 1.1 {
        0.30 + (m - 0.8) / 0.3 * 0.40
    } else {
        0.70 * (1.1 / m).powf(0.65)
    }
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn scale(a: [f32; 3], k: f32) -> [f32; 3] {
    [a[0] * k, a[1] * k, a[2] * k]
}
fn norm(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}

fn closest_approach(r0: [f32; 3], r1: [f32; 3]) -> f32 {
    let d = sub(r1, r0);
    let dd = dot(d, d);
    if dd < 1e-12 {
        return norm(r0);
    }
    let t = (-dot(r0, d) / dd).clamp(0.0, 1.0);
    norm(add(r0, scale(d, t)))
}

/// Straight-flying target. Positions are GDM, velocity is m/s, matching `bace-core`.
pub fn launch_flyout(
    shooter_pos: [f32; 3],
    shooter_hdg: f32,
    shooter_vel: [f32; 3],
    tgt_pos: [f32; 3],
    tgt_vel: [f32; 3],
    supported: bool,
) -> Flyout {
    let (_, sound) = air_at(shooter_pos[1] * GDM2M);
    Flyout {
        pos: shooter_pos,
        alive: 1.0,
        vel: shooter_vel,
        mass: 150.0,
        acc: [0.0; 3],
        time_alive: 0.0,
        est_pos: tgt_pos,
        pitbull: 0.0,
        est_vel: tgt_vel,
        has_support: if supported { 1.0 } else { 0.0 },
        tgt_pos,
        opening: 0.0,
        tgt_vel,
        hit: 0.0,
        hdg: shooter_hdg,
        mach: norm(shooter_vel) / sound,
        miss: MISS_NONE,
        pad: 0.0,
    }
}

fn step_missile(m: &mut Flyout, h: f32, tgt_pos: [f32; 3], tgt_vel: [f32; 3]) -> bool {
    m.time_alive += h;
    if m.time_alive > 100.0 {
        m.alive = 0.0;
        m.miss = MISS_TIMEOUT;
        return false;
    }
    let pos_m = scale(m.pos, GDM2M);
    let tgt_m = scale(tgt_pos, GDM2M);
    let speed = norm(m.vel).max(1.0);
    let vhat = scale(m.vel, 1.0 / speed);
    let true_rel = sub(tgt_m, pos_m);
    let true_range = norm(true_rel);
    let off_bore = (dot(true_rel, vhat) / true_range.max(1e-6))
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees();
    let seeker_sees = true_range < (10.0 * 1852.0) * 1.2 && off_bore <= 45.0;
    if m.pitbull > 0.5 {
        if seeker_sees {
            m.est_pos = tgt_pos;
            m.est_vel = tgt_vel;
        } else {
            m.est_pos = add(m.est_pos, scale(m.est_vel, h / GDM2M));
        }
    } else if m.has_support > 0.5 {
        m.est_pos = tgt_pos;
        m.est_vel = tgt_vel;
        let est_range = norm(sub(scale(m.est_pos, GDM2M), pos_m));
        if est_range < 10.0 * 1852.0 && true_range < 10.0 * 1852.0 && seeker_sees {
            m.pitbull = 1.0;
        }
    } else {
        m.est_pos = add(m.est_pos, scale(m.est_vel, h / GDM2M));
        let est_range = norm(sub(scale(m.est_pos, GDM2M), pos_m));
        if est_range < 10.0 * 1852.0 && true_range < 10.0 * 1852.0 && seeker_sees {
            m.pitbull = 1.0;
        }
    }

    let est_m = scale(m.est_pos, GDM2M);
    let mut aim = est_m;
    let horiz = ((est_m[0] - pos_m[0]).powi(2) + (est_m[2] - pos_m[2]).powi(2)).sqrt();
    if m.pitbull < 0.5 {
        aim[1] += (0.25 * (horiz - 15_000.0)).clamp(0.0, 8_000.0);
    }
    let r = sub(aim, pos_m);
    let vrel = sub(m.est_vel, m.vel);
    let r2 = dot(r, r).max(1.0);
    let omega = scale(cross(r, vrel), 1.0 / r2);
    let mut a_cmd = scale(cross(omega, m.vel), 4.0);
    let up = [0.0, G0, 0.0];
    a_cmd = add(a_cmd, sub(up, scale(vhat, dot(up, vhat))));

    let (rho, sound) = air_at(pos_m[1]);
    let q = 0.5 * rho * speed * speed;
    let s = std::f32::consts::PI * 0.178 * 0.178 / 4.0;
    let blend = (h / 0.25).min(1.0);
    m.acc = add(m.acc, scale(sub(a_cmd, m.acc), blend));
    m.acc = sub(m.acc, scale(vhat, dot(m.acc, vhat)));
    let a_lim = (25.0 * q * s / m.mass).min(40.0 * G0);
    let a_mag = norm(m.acc);
    if a_mag > a_lim {
        m.acc = scale(m.acc, a_lim / a_mag);
    }

    let t = m.time_alive;
    let (thrust, mdot) = if t < 4.0 {
        let mdot = 30.0 / 4.0;
        (245.0 * G0 * mdot, mdot)
    } else if t < 12.0 {
        let mdot = 20.0 / 8.0;
        (245.0 * G0 * mdot, mdot)
    } else {
        (0.0, 0.0)
    };
    let mach = speed / sound;
    let mut cd = cd0(mach);
    if thrust > 0.0 {
        cd *= 0.8;
    }
    let lat_force = m.mass * norm(m.acc);
    let drag = q * s * cd + 0.12 * lat_force * lat_force / (q * s).max(1.0);
    let axial = (thrust - drag) / m.mass;
    let accel = add(add(scale(vhat, axial), m.acc), [0.0, -G0, 0.0]);
    let tgt_next = add(tgt_m, scale(tgt_vel, h));
    m.vel = add(m.vel, scale(accel, h));
    let new_pos_m = add(pos_m, scale(m.vel, h));
    m.mass = (m.mass - mdot * h).max(100.0);

    if closest_approach(sub(tgt_m, pos_m), sub(tgt_next, new_pos_m)) <= 12.0 {
        m.pos = scale(new_pos_m, 1.0 / GDM2M);
        m.alive = 0.0;
        m.hit = 1.0;
        m.miss = MISS_NONE;
        return true;
    }

    m.pos = scale(new_pos_m, 1.0 / GDM2M);
    let v = norm(m.vel);
    m.mach = v / sound;
    m.hdg = clamp_hdg(m.vel[0].atan2(-m.vel[2]).to_degrees());
    if new_pos_m[1] <= 0.0 {
        m.alive = 0.0;
        m.miss = MISS_GROUND;
    } else if t > 12.0 && v < 300.0_f32.max(norm(tgt_vel) * 1.05) {
        m.alive = 0.0;
        m.miss = MISS_ENERGY;
    } else if m.pitbull > 0.5 {
        let closing = -dot(sub(tgt_next, new_pos_m), sub(tgt_vel, m.vel)) / true_range.max(1.0);
        m.opening = if closing < 0.0 { m.opening + h } else { 0.0 };
        if m.opening > 1.0 {
            m.alive = 0.0;
            m.miss = MISS_OVERSHOOT;
        }
    }
    false
}

/// One 0.05 s physics tick: five 10 ms substeps, then the target moves 0.05 s
/// unless the missile hit during the tick.
pub fn outer_missile(m: &mut Flyout) {
    if m.alive < 0.5 {
        return;
    }
    let mut tgt_pos = m.tgt_pos;
    let tgt_vel = m.tgt_vel;
    let mut hit = false;
    for _ in 0..5 {
        if m.alive < 0.5 {
            break;
        }
        if step_missile(m, H_SUB, tgt_pos, tgt_vel) {
            hit = true;
            break;
        }
        if m.alive < 0.5 {
            break;
        }
        tgt_pos = add(tgt_pos, scale(tgt_vel, H_SUB / GDM2M));
    }
    if !hit {
        m.tgt_pos = add(m.tgt_pos, scale(tgt_vel, DT_OUTER / GDM2M));
    }
}

/// Integrate until the missile is dead or `max_outer` ticks have run.
pub fn fly_cpu(m: &mut Flyout, max_outer: u32) {
    for _ in 0..max_outer {
        if m.alive < 0.5 {
            break;
        }
        outer_missile(m);
    }
}

fn alt_speed_factor(alt: f32) -> f32 {
    0.2 * alt / 76.2 + 0.8
}

fn alt_g_factor(alt: f32) -> f32 {
    (-0.5 * alt / 76.2 + 1.5).max(0.3)
}

pub fn tick_aircraft(a: &mut Aircraft, dt: f32) {
    let hdg_diff = clamp_hdg(a.hdg_cmd - a.hdg);
    let g_lim = a.g_cmd.clamp(1.0, a.max_g * alt_g_factor(a.pos[1]));
    let turn_rate = (g_lim * GRAVITY_GDM / a.speed.max(1e-3)).to_degrees();
    let step = hdg_diff.clamp(-turn_rate * dt, turn_rate * dt);
    a.hdg = clamp_hdg(a.hdg + step);
    let level_diff = a.level_cmd - a.pos[1];
    let desired_pitch = level_diff.clamp(-15.0, 35.0);
    a.pitch += (desired_pitch - a.pitch).clamp(-0.5, 0.5);
    let v_top = a.max_speed * alt_speed_factor(a.pos[1]);
    let omega = (step / dt.max(1e-9)).to_radians().abs();
    let n_turn = omega * a.speed / GRAVITY_GDM;
    let accel = (v_top - a.speed) / 25.0
        - 0.0019 * n_turn * n_turn
        - GRAVITY_GDM * a.pitch.to_radians().sin();
    a.speed = (a.speed + accel * dt).clamp(0.45 * v_top, 1.05 * v_top);
    let rad = a.hdg.to_radians();
    a.pos[0] += rad.sin() * a.speed * dt;
    a.pos[1] = (a.pos[1] + a.pitch.to_radians().sin() * a.speed * dt).clamp(a.min_level, a.max_level);
    a.pos[2] += -rad.cos() * a.speed * dt;
}

pub fn fly_aircraft_cpu(a: &mut Aircraft, ticks: u32) {
    for _ in 0..ticks {
        tick_aircraft(a, DT_OUTER);
    }
}

pub fn miss_name(code: f32) -> &'static str {
    if (code - MISS_TIMEOUT).abs() < 0.1 {
        "timeout"
    } else if (code - MISS_GROUND).abs() < 0.1 {
        "ground"
    } else if (code - MISS_ENERGY).abs() < 0.1 {
        "energy"
    } else if (code - MISS_OVERSHOOT).abs() < 0.1 {
        "overshoot"
    } else {
        ""
    }
}
