// Ice of a planet's rings: broken like stone (asteroid/ground.wgsl, in front
// of this), but light goes into it, round its edges and out again.

fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {
    var o = stone_material(m, base);
    let N = normalize(m.normal);
    let sun = sun_from(m.world_pos);
    let ndl = dot(N, sun);
    let p = astro_place(m);
    // Veins of clear blue ice, and frost between them.
    let big = astro_lumps(p, 1, 191u).w;
    let small = astro_lumps(p, 5, 193u).w;
    let clear = smoothstep(0.05, 0.5, big + 0.45 * small);
    let frost = base.color.rgb;
    let blue = frost * vec3<f32>(0.50, 0.72, 0.90);
    // What the stone made of cracks and grain, weaker: frost fills them.
    let grain = clamp(o.color.rgb / max(frost, vec3<f32>(1e-3)), vec3<f32>(0.0), vec3<f32>(2.0));
    let c = mix(frost, blue, clear * 0.55) * mix(vec3<f32>(1.0), grain, 0.85) * 1.3;
    o.color = vec4<f32>(min(c, vec3<f32>(0.96)), base.color.a);
    o.roughness = mix(0.72, 0.24, clear);
    o.metallic = 0.0;
    // Light that went in on the sunny side comes out all round, blue from
    // the long way; most where the chunk is thin, at its edges.
    let thin = pow(1.0 - clamp(dot(N, m.view_dir), 0.0, 1.0), 2.0);
    let against = pow(clamp(-dot(m.view_dir, sun), 0.0, 1.0), 3.0);
    let round_it = pow(clamp(ndl * 0.5 + 0.5, 0.0, 1.0), 1.5) * (1.0 - clamp(ndl, 0.0, 1.0));
    let glow = 0.13 * round_it + 0.012 + 0.6 * against * thin;
    o.emission = u.light_color * mix(frost, blue, 0.7) * glow * mix(0.6, 1.0, grain.x);
    o.soft = 0.3;
    return o;
}
