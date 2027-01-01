// A whole wall from farther off: the texture of its skin, with the openings,
// their shade and the slabs painted on.
fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {
    var o = base;
    start(m);
    let row = min(row_of(m.uv.y), 7);
    let wide = max(fwidth(m.uv), vec2<f32>(1e-4));
    let g = GLASS[row];
    let f = fract(m.uv);
    let deep = DEPTHS[row];
    let lo = vec2<f32>(g.x, g.z);
    let hi = vec2<f32>(g.y, g.w);
    let edge = smoothstep(lo - wide * 0.5, lo + wide * 0.5, f) * (1.0 - smoothstep(hi - wide * 0.5, hi + wide * 0.5, f));
    let fade = clamp((wide - vec2<f32>(0.35)) * 2.0, vec2<f32>(0.0), vec2<f32>(1.0));
    let open2 = mix(edge, hi - lo, fade);
    let open = open2.x * open2.y;
    let p = pane(m, row, m.uv, wide);
    // The reveal throws shade on the glass and hides some of it from the side.
    let s = SIZES[row];
    let shade = clamp((hi.y - f.y) * s.y / max(deep.x + deep.y * 0.6, 0.05), 0.0, 1.0);
    let dark = mix(0.5, 1.0, mix(shade, 0.7, max(fade.x, fade.y)));
    o.color = vec4<f32>(mix(base.color.rgb, p.color * dark, open), 1.0);
    o.emission = p.glow * open;
    // Panes are coated: they mirror the sky.
    o.roughness = mix(base.roughness, 0.1, open);
    o.metallic = open * 0.4;
    // Seen straight on, glass is dark; from the side it holds the sky. No two
    // panes hang quite alike, and groups of storeys differ.
    let side = pow(1.0 - clamp(abs(dot(normalize(m.normal), m.view_dir)), 0.0, 1.0), 2.0);
    let one = fract(sin(dot(floor(m.uv / vec2<f32>(SIZES[row].z, 1.0)), vec2<f32>(12.99, 78.23))) * 43758.5);
    let some = fract(sin(dot(floor(m.uv / vec2<f32>(6.0, 5.0)), vec2<f32>(39.35, 11.13))) * 24634.6);
    let vary = mix(mix(one, 0.5, max(fade.x, fade.y)), some, 0.35);
    // Tinted panes go with the building's own colour.
    let hue = base.color.rgb / max(max(base.color.r, base.color.g), max(base.color.b, 0.05));
    let held = mix(vec3<f32>(0.07, 0.12, 0.17), vec3<f32>(0.40, 0.52, 0.62), clamp(side + vary * 0.35, 0.0, 1.0)) * hue;
    o.color = vec4<f32>(mix(o.color.rgb, held, open * mix(0.3, 0.85, max(fade.x, fade.y))), 1.0);
    return o;
}
