fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {
    var o = base;
    start(m);
    let row = row_of(m.uv.y);
    let wide = fwidth(m.uv);
    if row == 15 {
        // A lamp's own glass.
        o.color = vec4<f32>(0.75, 0.74, 0.70, 1.0);
        o.roughness = 0.35;
        o.metallic = 0.0;
        o.emission = vec3<f32>(1.0, 0.76, 0.5) * 9.0 * m_night;
        return o;
    }
    let p = pane(m, min(row, 7), m.uv, wide);
    o.color = vec4<f32>(p.color, 1.0);
    o.emission = p.glow;
    o.roughness = 0.05;
    // Panes are coated: they mirror more of the sky than plain glass.
    let coat = select(0.22, 0.5, row == 1);
    o.metallic = coat;
    o.color = vec4<f32>(mix(p.color / (1.0 - coat * 0.7), vec3<f32>(0.46, 0.5, 0.52), coat * 0.55), 1.0);
    return o;
}
