//! What stands about on the six floors: each thing is built about its own
//! feet, front to +z, and the room says where that is on a wall.
use engine::prelude::*;

/// Shapes in one kind of stuff, added up.
#[derive(Default)]
struct Heap(Mesh);

impl Heap {
    fn block(
        &mut self,
        at: (f32, f32, f32),
        size: (f32, f32, f32),
        color: Color,
    ) -> EngineResult<&mut Self> {
        self.0
            .append_translated(&Shape::box_at(at, size, color)?, Vec3::ZERO)?;
        Ok(self)
    }
    fn post(
        &mut self,
        at: (f32, f32, f32),
        radius: f32,
        long: f32,
        color: Color,
    ) -> EngineResult<&mut Self> {
        let post = Shape::cylinder(at, Vec3::Y, radius, long, 20, color)?;
        self.0.append_translated(&post, Vec3::ZERO)?;
        Ok(self)
    }
}

/// One thing: its parts, each in its own stuff, and whether it is in the way.
pub struct Thing {
    pub parts: Vec<Mesh>,
    pub solid: bool,
}

fn in_stuff(
    mut heap: Heap,
    stuff: impl Into<engine::texgen::Layer>,
    tile: f32,
) -> EngineResult<Mesh> {
    texture_layer(stuff).apply_scaled(&mut heap.0, tile)?;
    Ok(heap.0)
}

fn wood(heap: Heap) -> EngineResult<Mesh> {
    in_stuff(heap, MedievalLayer::Oak, 1.1)
}

fn cloth(heap: Heap) -> EngineResult<Mesh> {
    in_stuff(heap, MedievalLayer::Canvas, 0.5)
}

fn oak() -> Color {
    rgb(196, 150, 104)
}
fn dark() -> Color {
    rgb(120, 82, 56)
}
/// Red, blue, ochre, green, cream and plum: books, quilts and rugs.
pub fn dye(i: usize) -> Color {
    let (r, g, b) = [
        (142, 48, 40),
        (44, 78, 92),
        (182, 134, 52),
        (62, 92, 58),
        (206, 190, 158),
        (86, 54, 88),
    ][i % 6];
    rgb(r, g, b)
}

/// A long table with two benches, laid for supper.
pub fn table() -> EngineResult<Thing> {
    let (mut frame, mut laid) = (Heap::default(), Heap::default());
    for i in 0..4 {
        frame.block(
            (-0.375 + 0.25 * i as f32, 0.78, 0.0),
            (0.24, 0.07, 2.2),
            oak(),
        )?;
    }
    for z in [-0.85, 0.85] {
        frame.block((0.0, 0.38, z), (0.7, 0.74, 0.1), dark())?;
        for x in [-0.85, 0.85] {
            frame.block((x, 0.21, z * 0.85), (0.26, 0.42, 0.07), dark())?;
        }
    }
    for x in [-0.85, 0.85] {
        frame.block((x, 0.45, 0.0), (0.34, 0.06, 2.1), oak())?;
    }
    for (i, z) in [-0.75, -0.1, 0.6].into_iter().enumerate() {
        for x in [-0.32, 0.32] {
            laid.post((x, 0.825, z), 0.12, 0.02, rgb(214, 204, 184))?;
            laid.post((x * 0.6, 0.875, z + 0.2), 0.04, 0.12, dye(i))?;
        }
    }
    laid.post((0.0, 0.93, 0.25), 0.09, 0.24, rgb(92, 116, 122))?;
    Ok(Thing {
        parts: vec![wood(frame)?, in_stuff(laid, FacadeLayer::Plaster, 0.6)?],
        solid: true,
    })
}

/// A tall case full of books, no two alike.
pub fn shelf(seed: u64) -> EngineResult<Thing> {
    let mut rng = engine::rng::SplitMix64::new(seed);
    let (mut case, mut books) = (Heap::default(), Heap::default());
    for x in [-0.72, 0.72] {
        case.block((x, 1.1, 0.0), (0.07, 2.2, 0.42), dark())?;
    }
    case.block((0.0, 1.1, -0.19), (1.4, 2.2, 0.03), dark())?;
    for shelf in 0..5 {
        let y = 0.08 + shelf as f32 * 0.52;
        case.block((0.0, y, 0.0), (1.4, 0.05, 0.4), oak())?;
        let mut x = -0.66;
        while shelf < 4 && x < 0.58 {
            let (wide, tall) = (rng.range(0.035, 0.085), rng.range(0.26, 0.42));
            if rng.range(0.0, 1.0) > 0.1 {
                let color = dye((rng.range(0.0, 5.99)) as usize);
                let deep = rng.range(0.22, 0.3);
                books.block(
                    (x + wide * 0.5, y + 0.026 + tall * 0.5, 0.02),
                    (wide * 0.94, tall, deep),
                    color,
                )?;
            }
            x += wide;
        }
    }
    Ok(Thing {
        parts: vec![wood(case)?, cloth(books)?],
        solid: true,
    })
}

/// A bed with a quilt of patches, somebody's slippers before it.
pub fn bed() -> EngineResult<Thing> {
    let (mut frame, mut soft) = (Heap::default(), Heap::default());
    frame.block((0.0, 0.24, 0.0), (1.5, 0.2, 2.2), oak())?;
    frame.block((0.0, 0.62, -1.12), (1.6, 1.24, 0.09), dark())?;
    frame.block((0.0, 0.4, 1.12), (1.6, 0.8, 0.09), dark())?;
    soft.block((0.0, 0.43, 0.0), (1.42, 0.2, 2.1), rgb(222, 212, 190))?;
    for (i, x) in [-0.35, 0.35].into_iter().enumerate() {
        soft.block((x, 0.59, -0.8), (0.58, 0.14, 0.4), dye(4 - 2 * i))?;
    }
    for i in 0..5 {
        for j in 0..5 {
            let at = (-0.6 + 0.3 * i as f32, 0.55, -0.35 + 0.3 * j as f32);
            soft.block(at, (0.285, 0.07, 0.285), dye(i * 2 + j * 3))?;
        }
    }
    for x in [0.95, 1.1] {
        soft.block((x, 0.04, 0.5), (0.1, 0.08, 0.26), dye(0))?;
    }
    Ok(Thing {
        parts: vec![wood(frame)?, cloth(soft)?],
        solid: true,
    })
}

/// A standing lamp: the shade's middle is [`SHADE`] over its foot.
pub fn lamp() -> EngineResult<Thing> {
    let mut post = Heap::default();
    post.post((0.0, 0.04, 0.0), 0.22, 0.08, dark())?;
    post.post((0.0, 0.95, 0.0), 0.03, 1.8, dark())?;
    let mut shade = Heap::default();
    shade.post((0.0, SHADE, 0.0), 0.2, 0.34, rgb(255, 206, 130))?;
    let mut shade = shade.0;
    shade.set_surface_material(SurfaceMaterial {
        emission: 2.6,
        ..SurfaceMaterial::DEFAULT
    });
    Ok(Thing {
        parts: vec![wood(post)?, shade],
        solid: true,
    })
}
pub const SHADE: f32 = 1.95;

/// A round pot; what grows in it is one of Engine's plants.
pub fn pot() -> EngineResult<Thing> {
    let mut pot = Heap::default();
    for (i, r) in [0.24, 0.28, 0.31, 0.33, 0.36].into_iter().enumerate() {
        pot.post((0.0, 0.05 + 0.1 * i as f32, 0.0), r, 0.1, rgb(170, 92, 62))?;
    }
    pot.post((0.0, 0.5, 0.0), 0.3, 0.02, rgb(60, 44, 34))?;
    Ok(Thing {
        parts: vec![in_stuff(pot, FacadeLayer::Plaster, 0.9)?],
        solid: true,
    })
}

/// A woven rug: a border in steps round a field of lozenges.
pub fn rug(size: (f32, f32), ground: Color, seam: Color) -> EngineResult<Thing> {
    let mut rug = Heap::default();
    let gold = rgb(202, 156, 82);
    for (i, color) in [seam, gold, seam, ground].into_iter().enumerate() {
        let less = [0.0, 0.16, 0.24, 0.5][i];
        let high = 0.012 + 0.006 * i as f32;
        rug.block(
            (0.0, high * 0.5, 0.0),
            (size.0 - less, high, size.1 - less),
            color,
        )?;
    }
    let (nx, nz) = ((size.0 / 0.55) as i32 - 1, (size.1 / 0.55) as i32 - 1);
    for i in 0..nx {
        for j in 0..nz {
            let at = |n: i32, of: i32| (n as f32 - (of - 1) as f32 * 0.5) * 0.55;
            for (k, s) in [0.32, 0.2, 0.09].into_iter().enumerate() {
                let color = [gold, seam, rgb(222, 208, 176)][k];
                let color = if (i + j) % 2 == 0 && k == 0 {
                    dye(1)
                } else {
                    color
                };
                let high = 0.036 + 0.005 * k as f32;
                rug.block((at(i, nx), high * 0.5, at(j, nz)), (s, high, s), color)?;
            }
        }
    }
    Ok(Thing {
        parts: vec![cloth(rug)?],
        solid: false,
    })
}

/// The posts and the beam round a gate `size` wide and high.
pub fn gate(size: (f32, f32)) -> EngineResult<Thing> {
    let mut frame = Heap::default();
    let (w, h) = size;
    for x in [-1.0, 1.0] {
        frame.block(
            (x * (w * 0.5 + 0.14), h * 0.5, 0.0),
            (0.28, h, 0.4),
            rgb(206, 194, 172),
        )?;
        frame.block(
            (x * (w * 0.5 + 0.16), 0.14, 0.0),
            (0.44, 0.28, 0.56),
            rgb(186, 172, 150),
        )?;
    }
    frame.block(
        (0.0, h + 0.16, 0.0),
        (w + 0.8, 0.32, 0.5),
        rgb(196, 184, 160),
    )?;
    frame.block(
        (0.0, h + 0.38, 0.0),
        (w + 0.3, 0.14, 0.4),
        rgb(206, 194, 172),
    )?;
    Ok(Thing {
        parts: vec![in_stuff(frame, MedievalLayer::Blockwork, 1.2)?],
        solid: true,
    })
}
