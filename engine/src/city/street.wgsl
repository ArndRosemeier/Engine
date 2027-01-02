// Paving under the street lamps, seen from so far that the lamps themselves no
// longer light it: by night it shines with what they throw on it.
fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {
    var o = base;
    let night = m.params[0].x;
    let far = smoothstep(60.0, 130.0, length(m.seen_pos));
    // Pools of light, until they are too small to be told apart.
    let p = m.object_pos.xz / 26.0;
    let fine = 1.0 - smoothstep(0.25, 0.7, max(fwidth(p.x), fwidth(p.y)));
    let pools = 0.5 + 0.5 * sin(p.x * 6.283) * sin(p.y * 6.283);
    let some = mix(0.5, pools, fine);
    // Trees and roofs hide more of it the farther off one looks.
    let hidden = mix(1.0, 0.4, smoothstep(700.0, 4000.0, length(m.seen_pos)));
    o.emission = base.color.rgb * vec3<f32>(1.0, 0.56, 0.24) * (0.35 + 0.9 * some) * night * far * hidden * m.params[0].y;
    return o;
}
