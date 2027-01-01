//! What is in the ship: two decks with cabins, stores and the plant that
//! drives it, and the bridge in its nose with the crew in their seats.
use engine::prelude::*;
use engine::rng::SplitMix64;

/// The bridge: its floor, and where the eyes of the third seat are.
pub const BRIDGE_FLOOR: f32 = -1.2;
pub const EYE: Vec3 = Vec3::new(0.0, 0.15, 14.6);

/// What it is made of: metal, cloth and skin, and what glows.
#[derive(Default)]
pub struct Inside {
    pub metal: Mesh,
    pub soft: Mesh,
    /// What covers the decks and the bridge from above.
    pub roof: Mesh,
    pub glow: Mesh,
    /// Screens, which show something.
    pub screens: Mesh,
}

fn rod(mesh: &mut Mesh, a: Vec3, b: Vec3, r: f32, sides: u32, color: Color) -> EngineResult<()> {
    let rod = Mesh::cylinder((a + b) * 0.5, b - a, r, (b - a).length(), sides, color)?;
    mesh.append_translated(&rod, Vec3::ZERO)
}

/// A limb: a rod with round ends.
fn limb(mesh: &mut Mesh, a: Vec3, b: Vec3, r: f32, color: Color) -> EngineResult<()> {
    rod(mesh, a, b, r, 14, color)?;
    for p in [a, b] {
        mesh.append_translated(&Mesh::ball(p, r, color)?, Vec3::ZERO)?;
    }
    Ok(())
}

fn block(mesh: &mut Mesh, at: Vec3, size: Vec3, color: Color) -> EngineResult<()> {
    mesh.append_translated(&Mesh::box_at(at, size, color)?, Vec3::ZERO)
}

fn pale() -> Color {
    Color::rgb(168, 170, 168)
}
fn grey() -> Color {
    Color::rgb(98, 102, 106)
}
fn dark() -> Color {
    Color::rgb(38, 40, 44)
}
fn warm() -> Color {
    Color::rgb(255, 206, 150)
}
fn cold() -> Color {
    Color::rgb(170, 214, 255)
}

/// A floor with its beams and the lights under it.
fn deck(out: &mut Inside, y: f32, from: f32, to: f32, half: f32) -> EngineResult<()> {
    let long = to - from;
    let mid = (to + from) * 0.5;
    block(
        &mut out.metal,
        Vec3::new(0.0, y, mid),
        Vec3::new(half * 2.0, 0.08, long),
        grey(),
    )?;
    let mut z = from + 0.6;
    while z < to {
        let beam = Vec3::new(half * 2.0, 0.22, 0.12);
        block(&mut out.metal, Vec3::new(0.0, y - 0.14, z), beam, dark())?;
        for side in [-1.0, 1.0] {
            let strip = Vec3::new(0.10, 0.03, 0.9);
            block(
                &mut out.glow,
                Vec3::new(side * 0.8, y - 0.27, z),
                strip,
                warm(),
            )?;
        }
        z += 1.2;
    }
    // Pipes and cables under the floor.
    for (i, x) in [-4.9f32, -4.5, -2.2, 2.0, 2.4, 4.6].into_iter().enumerate() {
        let r = 0.05 + 0.035 * (i % 3) as f32;
        let c = [pale(), Color::rgb(150, 92, 54), grey()][i % 3];
        rod(
            &mut out.metal,
            Vec3::new(x, y - 0.32, from),
            Vec3::new(x, y - 0.32, to),
            r,
            10,
            c,
        )?;
    }
    Ok(())
}

/// A wall across the ship with a doorway in its middle.
fn bulkhead(out: &mut Inside, z: f32, y: f32, tall: f32, half: f32) -> EngineResult<()> {
    let side = half - 0.6;
    for s in [-1.0, 1.0] {
        let at = Vec3::new(s * (0.6 + side * 0.5), y + tall * 0.5, z);
        block(&mut out.metal, at, Vec3::new(side, tall, 0.10), pale())?;
        let post = Vec3::new(s * 0.6, y + 1.05, z);
        block(&mut out.metal, post, Vec3::new(0.14, 2.1, 0.22), dark())?;
        let rib = Vec3::new(s * (0.6 + side * 0.5), y + tall * 0.5, z);
        block(&mut out.metal, rib, Vec3::new(0.12, tall, 0.2), grey())?;
    }
    let over = Vec3::new(0.0, y + 2.1 + (tall - 2.1) * 0.5, z);
    block(
        &mut out.metal,
        over,
        Vec3::new(1.3, tall - 2.1, 0.10),
        pale(),
    )
}

/// Cabins on both sides of a passage.
fn cabin(out: &mut Inside, side: f32, y: f32, z: f32, rng: &mut SplitMix64) -> EngineResult<()> {
    let wall = Vec3::new(side * 1.05, y + 1.3, z);
    block(
        &mut out.metal,
        wall + Vec3::Z * 0.9,
        Vec3::new(0.08, 2.6, 1.6),
        pale(),
    )?;
    // Two bunks, one over the other, with their bedding.
    for up in [0.45, 1.5] {
        let bunk = Vec3::new(side * 4.4, y + up, z);
        block(&mut out.metal, bunk, Vec3::new(1.0, 0.10, 2.1), grey())?;
        let cloth = [Color::rgb(92, 104, 122), Color::rgb(128, 112, 88)][rng.int(0, 1) as usize];
        block(
            &mut out.soft,
            bunk + Vec3::Y * 0.13,
            Vec3::new(0.9, 0.16, 2.0),
            cloth,
        )?;
        let pillow = bunk + Vec3::new(0.0, 0.26, 0.78);
        block(&mut out.soft, pillow, Vec3::new(0.6, 0.12, 0.36), pale())?;
    }
    // A locker, a folding desk and its lamp.
    block(
        &mut out.metal,
        Vec3::new(side * 1.7, y + 1.0, z - 1.0),
        Vec3::new(0.9, 2.0, 0.5),
        grey(),
    )?;
    block(
        &mut out.metal,
        Vec3::new(side * 2.7, y + 0.78, z - 1.0),
        Vec3::new(0.9, 0.05, 0.55),
        pale(),
    )?;
    block(
        &mut out.glow,
        Vec3::new(side * 2.7, y + 1.5, z - 1.2),
        Vec3::new(0.6, 0.04, 0.05),
        warm(),
    )
}

/// Crates and drums, held down.
fn stores(out: &mut Inside, y: f32, from: f32, to: f32, rng: &mut SplitMix64) -> EngineResult<()> {
    let mut z = from + 0.8;
    while z < to - 0.6 {
        for side in [-1.0f32, 1.0] {
            let mut x = 1.6;
            while x < 4.9 {
                let w = rng.range(0.7, 1.1);
                let high = rng.range(0.6, 1.9);
                let hue = rng.unit();
                let c = match hue {
                    h if h < 0.4 => Color::rgb(112, 116, 104),
                    h if h < 0.7 => Color::rgb(146, 126, 90),
                    _ => grey(),
                };
                let at = Vec3::new(side * (x + w * 0.5), y + high * 0.5 + 0.04, z);
                if hue > 0.85 {
                    let up = Vec3::Y * high * 0.5;
                    rod(&mut out.metal, at - up, at + up, w * 0.42, 20, c)?;
                } else {
                    block(&mut out.metal, at, Vec3::new(w, high, 0.95), c)?;
                    for k in [0.25, 0.75] {
                        let band = at + Vec3::Y * high * (k - 0.5);
                        block(
                            &mut out.metal,
                            band,
                            Vec3::new(w + 0.03, 0.05, 0.98),
                            dark(),
                        )?;
                    }
                }
                x += w + 0.12;
            }
        }
        z += 1.15;
    }
    Ok(())
}

/// The plant: a core in hoops, tanks round it, and pipes between them.
fn plant(out: &mut Inside, from: f32, to: f32) -> EngineResult<()> {
    let bronze = Color::rgb(150, 98, 58);
    let (a, b) = (Vec3::new(0.0, 0.0, from), Vec3::new(0.0, 0.0, to));
    rod(&mut out.metal, a, b, 1.25, 40, dark())?;
    let n = 11;
    for i in 0..n {
        let z = from + (to - from) * (i as f32 + 0.5) / n as f32;
        let (p, q) = (Vec3::new(0.0, 0.0, z - 0.16), Vec3::new(0.0, 0.0, z + 0.16));
        rod(
            &mut out.metal,
            p,
            q,
            1.62,
            40,
            if i % 3 == 1 { bronze } else { grey() },
        )?;
        let gap = Vec3::Z * 0.34;
        rod(
            &mut out.glow,
            p + gap,
            p + gap + Vec3::Z * 0.06,
            1.30,
            40,
            cold(),
        )?;
    }
    for i in 0..8 {
        let turn = (i as f32 + 0.5) / 8.0 * std::f32::consts::TAU;
        let way = Vec3::new(turn.cos() * 1.35, turn.sin(), 0.0);
        let at = way * 3.1;
        let (p, q) = (at + Vec3::Z * (from + 0.8), at + Vec3::Z * (to - 1.4));
        limb(
            &mut out.metal,
            p,
            q,
            0.55,
            if i % 2 == 0 { pale() } else { grey() },
        )?;
        for k in 0..4 {
            let z = Vec3::Z * (from + 1.1 + (to - from - 2.8) * k as f32 / 3.0);
            rod(
                &mut out.metal,
                at + z,
                at + z + Vec3::Z * 0.12,
                0.61,
                24,
                dark(),
            )?;
            rod(&mut out.metal, way * 1.5 + z, at + z, 0.09, 10, bronze)?;
        }
    }
    Ok(())
}

/// A seat that holds one in, and who sits in it, fallen forward.
fn seat(out: &mut Inside, at: Vec3, lean: f32, suit: Color) -> EngineResult<()> {
    let black = Color::rgb(30, 31, 34);
    block(
        &mut out.metal,
        at + Vec3::Y * 0.2,
        Vec3::new(0.16, 0.4, 0.3),
        dark(),
    )?;
    block(
        &mut out.soft,
        at + Vec3::Y * 0.46,
        Vec3::new(0.56, 0.14, 0.56),
        black,
    )?;
    let back = at + Vec3::new(0.0, 0.95, -0.30);
    // Padded rolls on a bent frame, with a rest for the head.
    for i in 0..7 {
        let y = -0.38 + 0.125 * i as f32;
        let bow = Vec3::new(0.0, y, -0.05 * (y * 3.0).cos());
        let half = Vec3::X * (0.235 - 0.05 * y.max(0.0));
        limb(
            &mut out.soft,
            back + bow - half,
            back + bow + half,
            0.082,
            black,
        )?;
    }
    for side in [-1.0f32, 1.0] {
        let x = Vec3::X * side;
        let (low, high) = (
            back + x * 0.30 - Vec3::Y * 0.5,
            back + x * 0.24 + Vec3::Y * 0.48,
        );
        limb(
            &mut out.metal,
            low - Vec3::Z * 0.06,
            high - Vec3::Z * 0.08,
            0.020,
            grey(),
        )?;
        let neck = back + x * 0.07 + Vec3::new(0.0, 0.44, -0.07);
        limb(&mut out.metal, neck, neck + Vec3::Y * 0.2, 0.014, grey())?;
    }
    for y in [0.60, 0.69] {
        let rest = back + Vec3::new(0.0, y, -0.04);
        limb(
            &mut out.soft,
            rest - Vec3::X * 0.11,
            rest + Vec3::X * 0.11,
            0.055,
            black,
        )?;
    }
    for side in [-1.0, 1.0] {
        let arm = at + Vec3::new(side * 0.34, 0.72, 0.0);
        block(&mut out.metal, arm, Vec3::new(0.08, 0.06, 0.46), dark())?;
    }
    let (skin, hair) = (Color::rgb(190, 142, 112), Color::rgb(52, 40, 32));
    let hip = at + Vec3::new(0.0, 0.64, -0.10);
    let up = Vec3::new(0.0, lean.cos(), lean.sin());
    let chest = hip + up * 0.42;
    limb(&mut out.soft, hip, chest, 0.155, suit)?;
    for side in [-1.0f32, 1.0] {
        let x = Vec3::X * side;
        limb(
            &mut out.soft,
            hip + x * 0.10,
            hip + x * 0.13 + Vec3::new(0.0, 0.02, 0.44),
            0.085,
            suit,
        )?;
        let knee = hip + x * 0.13 + Vec3::new(0.0, 0.02, 0.44);
        limb(
            &mut out.soft,
            knee,
            knee + Vec3::new(0.0, -0.46, 0.08),
            0.06,
            suit,
        )?;
        let shoulder = chest + x * 0.20;
        let elbow = shoulder + Vec3::new(side * 0.04, -0.28, 0.06);
        limb(&mut out.soft, chest + x * 0.1, shoulder, 0.09, suit)?;
        limb(&mut out.soft, shoulder, elbow, 0.055, suit)?;
        limb(
            &mut out.soft,
            elbow,
            elbow + Vec3::new(-side * 0.05, -0.16, 0.18),
            0.042,
            suit,
        )?;
    }
    let neck = chest + up * 0.17;
    let fall = Vec3::new(0.05, 0.08, 0.13 + 0.1 * lean);
    limb(&mut out.soft, neck, neck + fall * 0.5, 0.055, skin)?;
    limb(
        &mut out.soft,
        neck + fall,
        neck + fall + Vec3::new(0.0, 0.03, 0.03),
        0.095,
        skin,
    )?;
    limb(
        &mut out.soft,
        neck + fall + Vec3::new(0.0, 0.05, -0.03),
        neck + fall + Vec3::new(0.0, 0.08, 0.0),
        0.10,
        hair,
    )
}

/// The nose: a lined room with a wide window to the front.
fn bridge(out: &mut Inside) -> EngineResult<()> {
    let f = BRIDGE_FLOOR;
    let (back, front) = (12.6, 20.4);
    let long = front - back;
    let mid = (front + back) * 0.5;
    block(
        &mut out.metal,
        Vec3::new(0.0, f - 0.05, mid),
        Vec3::new(8.0, 0.1, long),
        dark(),
    )?;
    for z in [14.0, 15.6, 17.2, 18.8] {
        // Frames that carry the nose, and padding between them.
        for side in [-1.0, 1.0] {
            block(
                &mut out.metal,
                Vec3::new(side * 3.9, f + 1.4, z),
                Vec3::new(0.22, 2.9, 0.24),
                grey(),
            )?;
            block(
                &mut out.soft,
                Vec3::new(side * 4.0, f + 1.9, z + 0.8),
                Vec3::new(0.10, 1.7, 1.28),
                pale(),
            )?;
            block(
                &mut out.metal,
                Vec3::new(side * 3.7, f + 0.55, z + 0.8),
                Vec3::new(0.7, 1.1, 1.3),
                grey(),
            )?;
            block(
                &mut out.screens,
                Vec3::new(side * 3.33, f + 0.8, z + 0.8),
                Vec3::new(0.03, 0.42, 1.0),
                cold(),
            )?;
            block(
                &mut out.glow,
                Vec3::new(side * 2.5, f + 2.78, z + 0.8),
                Vec3::new(0.05, 0.03, 1.1),
                warm(),
            )?;
        }
        block(
            &mut out.roof,
            Vec3::new(0.0, f + 2.9, z),
            Vec3::new(8.0, 0.22, 0.24),
            grey(),
        )?;
        block(
            &mut out.roof,
            Vec3::new(0.0, f + 2.98, z + 0.8),
            Vec3::new(7.8, 0.1, 1.28),
            pale(),
        )?;
    }
    // The long desk under the window, sloped towards the seats.
    block(
        &mut out.metal,
        Vec3::new(0.0, f + 0.4, 19.3),
        Vec3::new(6.4, 0.8, 0.9),
        grey(),
    )?;
    block(
        &mut out.metal,
        Vec3::new(0.0, f + 0.84, 19.1),
        Vec3::new(6.5, 0.06, 1.0),
        dark(),
    )?;
    for i in -3..=3 {
        let x = i as f32 * 0.86;
        block(
            &mut out.screens,
            Vec3::new(x, f + 1.0, 19.35),
            Vec3::new(0.72, 0.30, 0.03),
            cold(),
        )?;
        for k in 0..5 {
            let p = Vec3::new(x - 0.26 + 0.13 * k as f32, f + 0.89, 18.8);
            let c = if (i + k) % 4 == 0 { warm() } else { cold() };
            block(&mut out.glow, p, Vec3::new(0.05, 0.015, 0.04), c)?;
        }
    }
    // Hatches and grilles in the desk's front, and plates on the floor.
    for i in -3..=3 {
        let x = i as f32 * 0.86;
        let front = Vec3::new(x, f + 0.42, 18.845);
        block(&mut out.metal, front, Vec3::new(0.78, 0.58, 0.03), pale())?;
        if i % 2 == 0 {
            for k in 0..6 {
                let slot = front + Vec3::new(0.0, -0.18 + 0.07 * k as f32, -0.016);
                block(&mut out.metal, slot, Vec3::new(0.56, 0.03, 0.01), dark())?;
            }
        } else {
            let grip = front + Vec3::new(0.0, 0.2, -0.03);
            block(
                &mut out.metal,
                grip,
                Vec3::new(0.3, 0.03, 0.05),
                Color::rgb(210, 110, 40),
            )?;
        }
    }
    for i in 0..5 {
        for k in 0..4 {
            let at = Vec3::new(-2.7 + 1.35 * i as f32, f + 0.008, 13.6 + 1.3 * k as f32);
            block(&mut out.metal, at, Vec3::new(1.30, 0.02, 1.25), grey())?;
        }
    }
    // The window's frame: sill, head and raked posts.
    let (low, high, z) = (f + 1.12, f + 2.75, 20.4);
    block(
        &mut out.metal,
        Vec3::new(0.0, low - 0.15, z),
        Vec3::new(8.0, 0.34, 0.5),
        dark(),
    )?;
    block(
        &mut out.metal,
        Vec3::new(0.0, high + 0.15, z),
        Vec3::new(8.0, 0.4, 0.5),
        dark(),
    )?;
    for x in [-3.7f32, -1.25, 1.25, 3.7] {
        rod(
            &mut out.metal,
            Vec3::new(x, low, z),
            Vec3::new(x * 0.94, high, z),
            0.085,
            10,
            dark(),
        )?;
    }
    for side in [-1.0, 1.0] {
        block(
            &mut out.metal,
            Vec3::new(side * 3.95, f + 1.9, 20.1),
            Vec3::new(0.3, 1.9, 1.0),
            grey(),
        )?;
    }
    let grey = Color::rgb(86, 92, 100);
    seat(out, Vec3::new(-1.35, f, 17.3), 0.55, grey)?;
    seat(out, Vec3::new(1.35, f, 17.3), 0.28, Color::rgb(74, 82, 96))
}

pub fn inside(seed: u64) -> EngineResult<Inside> {
    let mut rng = SplitMix64::new(seed);
    let mut out = Inside::default();
    let (low, high) = (-3.5, 0.0);
    deck(&mut out, high, -4.0, 12.6, 5.2)?;
    deck(&mut out, low, -4.0, 12.6, 5.2)?;
    block(
        &mut out.roof,
        Vec3::new(0.0, 3.4, 4.3),
        Vec3::new(8.4, 0.08, 16.6),
        grey(),
    )?;
    for z in [-4.0, 1.5, 7.0, 12.6] {
        bulkhead(&mut out, z, high, 3.1, 5.2)?;
        bulkhead(&mut out, z, low, 3.2, 5.2)?;
    }
    for z in [-0.9, 4.2, 9.8] {
        for side in [-1.0, 1.0] {
            cabin(&mut out, side, high + 0.04, z, &mut rng)?;
        }
    }
    stores(&mut out, low + 0.04, -3.8, 6.8, &mut rng)?;
    // The boat in its bay, under the bridge.
    let boat = Vec3::new(0.0, low + 1.2, 9.8);
    limb(
        &mut out.metal,
        boat - Vec3::Z * 1.4,
        boat + Vec3::Z * 1.2,
        0.85,
        pale(),
    )?;
    for side in [-1.0, 1.0] {
        let foot = boat + Vec3::new(side * 1.0, -0.9, 0.0);
        block(&mut out.metal, foot, Vec3::new(0.14, 0.14, 3.0), dark())?;
    }
    plant(&mut out, -15.2, -4.6)?;
    bridge(&mut out)?;
    Ok(out)
}
