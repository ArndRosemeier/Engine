//! Small robed figures for scale, built entirely from the example's profiles.
use crate::crossing::rib;
use engine::prelude::*;

pub fn keeper(mesh: &mut Mesh, p: Vec3, d: Vec3, style: usize) -> EngineResult<()> {
    let y = Vec3::Y;
    let side = y.cross(d);
    let robe = [
        rgb(37, 76, 98),
        rgb(149, 66, 50),
        rgb(42, 101, 82),
        rgb(98, 70, 126),
    ][style];
    let gold = rgb(210, 155, 70);
    let skin = rgb(180, 126, 93);
    let hair = if style.is_multiple_of(2) {
        rgb(241, 215, 164)
    } else {
        rgb(65, 35, 28)
    };
    let shoulder = p + y * 1.47;
    rib(
        mesh,
        &[
            (p + y * 0.03, 0.39),
            (p + y * 0.56, 0.27),
            (p + y * 0.93, 0.201),
            (p + y * 1.13, 0.163),
            (shoulder, 0.238),
            (shoulder + y * 0.071, 0.156),
        ],
        robe,
    )?;
    for (h, r) in [(0.064, 0.393), (1.095, 0.18), (1.145, 0.179), (1.50, 0.218)] {
        rib(mesh, &[(p + y * h, r), (p + y * (h + 0.026), r)], gold)?;
    }
    let head = p + y * 1.71 + d * 0.033;
    rib(
        mesh,
        &[
            (shoulder, 0.09),
            (head - y * 0.095, 0.124),
            (head + y * 0.063, 0.145),
            (head + y * 0.17, 0.066),
        ],
        skin,
    )?;
    rib(
        mesh,
        &[
            (head - y * 0.51 - d * 0.23, 0.08),
            (head - y * 0.18 - d * 0.125, 0.153),
            (head + y * 0.055 - d * 0.044, 0.173),
            (head + y * 0.16, 0.112),
            (head + y * 0.196, 0.029),
        ],
        hair,
    )?;
    for sign in [-1., 1.] {
        let s = side * sign;
        let elbow = shoulder + s * 0.267 - y * 0.29 + d * 0.059;
        let wrist = elbow + d * 0.256 - s * 0.105 + y * (sign * 0.073);
        rib(
            mesh,
            &[(shoulder + s * 0.13, 0.12), (elbow, 0.078), (wrist, 0.106)],
            robe,
        )?;
        rib(mesh, &[(wrist, 0.046), (wrist + d * 0.12, 0.038)], skin)?;
        rib(
            mesh,
            &[
                (head + s * 0.121, 0.048),
                (head + s * 0.19 + y * 0.09 - d * 0.04, 0.007),
            ],
            skin,
        )?;
        rib(
            mesh,
            &[
                (head + s * 0.033 + d * 0.127, 0.014),
                (head + s * 0.081 + d * 0.112 + y * 0.01, 0.008),
            ],
            rgb(45, 28, 33),
        )?;
    }
    Ok(())
}
