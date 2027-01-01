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
    o.color = vec4<f32>(mix(o.color.rgb, vec3<f32>(0.46, 0.55, 0.62), open * mix(0.3, 0.75, max(fade.x, fade.y))), 1.0);
    return o;
}
