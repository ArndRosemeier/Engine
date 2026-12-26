// The clear railing uses U in [2,3]. Cut crystal uses two barycentric
// coordinates so the third edge of every triangular face catches light too.
// params[0].x, 0 to 1: how much it shines in its own colour (stained glass
// with the evening behind it) and not in the sky's.
fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {
    var o = base;
    let facing = clamp(abs(dot(m.normal, m.view_dir)), 0.0, 1.0);
    let fresnel = 0.04 + 0.96 * pow(1.0 - facing, 4.0);
    let railing = m.uv.x > 1.5;
    let facet = min(min(m.uv.x, m.uv.y), 1.0 - m.uv.x - m.uv.y);
    let dist = select(facet, min(m.uv.x - 2.0, 3.0 - m.uv.x), railing);
    let edge = 1.0 - smoothstep(0.0, select(0.023, 0.07, railing), dist);
    let ray = reflect(-m.view_dir, m.normal);
    let glint = pow(max(0.0, 1.0 - abs(ray.y)), 24.0);
    let sky = mix(vec3<f32>(0.12,0.28,0.49), vec3<f32>(0.72,0.92,1.0), 0.5 + 0.5 * ray.y);
    let a = base.color.a + fresnel * 0.4 + edge * 0.32;
    let own = clamp(m.params[0].x, 0.0, 1.0);
    let light = mix(sky, base.color.rgb, own);
    o.color = vec4<f32>(mix(base.color.rgb, sky, fresnel * (1.0 - 0.6 * own)), min(0.91, a));
    o.emission = light * (0.055 + own * 0.42 + edge * 0.48 + fresnel * 0.26 + glint * select(0.52,0.12,railing));
    o.roughness = 0.10;
    o.metallic = 0.18;
    return o;
}
