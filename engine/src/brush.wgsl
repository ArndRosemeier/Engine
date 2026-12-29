// Oil paint laid in strokes (see brush.rs). The shader that includes this
// supplies the motif, `fn brush_source(p: vec2<f32>) -> vec3<f32>`, linear
// light in any unit of length; `width` is a broad stroke's, in that unit.
struct Paint {
    color: vec3<f32>,
    // Which way the wet paint leans here (its ridges), for the light on it.
    lean: vec2<f32>,
    // A number of its own for the stroke on top, 0 to 1.
    id: f32,
};

fn brush_hash(c: vec2<f32>, k: f32) -> vec4<f32> {
    var q = fract(vec4<f32>(c.xyx, c.y + k) * vec4<f32>(0.1031, 0.1030, 0.0973, 0.1099));
    q += dot(q, q.wzxy + 33.33);
    return fract((q.xxyz + q.yzzw) * q.zywx);
}

fn brush_ridge(b: f32, seed: f32) -> f32 {
    // Hairs of the brush: a few broad, many fine.
    return 0.5 * sin(b * 9.0 + seed * 40.0) + 0.32 * sin(b * 23.0 + seed * 91.0) + 0.18 * sin(b * 51.0 + seed * 17.0);
}

fn brush_luma(c: vec3<f32>) -> f32 { return dot(c, vec3<f32>(0.3, 0.59, 0.11)); }

// Lays one coat of strokes `w` wide over `under`.
fn brush_coat(p: vec2<f32>, w: f32, coat: f32, clock: f32, stir: f32, fine: f32, under: Paint) -> Paint {
    var out = under;
    var top = -1.0;
    let cell = w * 1.25;
    let base = floor(p / cell);
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            let c = base + vec2<f32>(f32(i), f32(j));
            let r = brush_hash(c, coat * 7.0);
            if r.z <= top { continue; }
            let q = (c + 0.5 + (r.xy - 0.5) * 0.8) * cell;
            // Too far off for even its longest hair.
            let off = p - q;
            if dot(off, off) > w * w * (1.52 + stir) * (1.52 + stir) { continue; }
            let e = w * 0.6;
            let here = brush_source(q);
            let scale = brush_luma(here) + 0.03;
            let g = vec2<f32>(
                brush_luma(brush_source(q + vec2<f32>(e, 0.0)) - brush_source(q - vec2<f32>(e, 0.0))),
                brush_luma(brush_source(q + vec2<f32>(0.0, e)) - brush_source(q - vec2<f32>(0.0, e))));
            // Along the edges of the motif; where it has none, a slow swirl.
            let swirl = 1.3 * sin(q.x / w * 0.13 + coat) + 1.1 * cos(q.y / w * 0.17 - coat * 2.0);
            let strong = smoothstep(0.04, 0.4, length(g) / scale);
            var along = mix(vec2<f32>(cos(swirl), sin(swirl)), normalize(vec2<f32>(-g.y, g.x) + 1e-6), strong);
            along = normalize(along + (r.xy - 0.5) * 0.5 + 1e-6);
            let slide = stir * w * 0.7 * sin(clock * (0.7 + r.w) + r.x * 6.283);
            let d = off - along * slide;
            let a = dot(d, along) / (w * 1.25);
            let b = dot(d, vec2<f32>(-along.y, along.x)) / (w * 0.5);
            let hairs = brush_ridge(b, r.w);
            // Ragged ends where the hairs leave the canvas.
            let end = 1.0 - abs(a) + 0.16 * hairs;
            let side = 1.0 - abs(b) + 0.06 * sin(a * 7.0 + r.y * 9.0);
            if end < 0.0 || side < 0.0 { continue; }
            // The finer coats only where the broad one lost something.
            if fine > 0.0 && length(here - brush_kept(q, w)) < fine * (0.6 + 0.8 * r.y) * scale { continue; }
            top = r.z;
            out.color = here * (1.0 + 0.10 * hairs * (1.0 - 0.4 * fine) + 0.16 * (r.w - 0.5));
            let slope = brush_ridge(b + 0.06, r.w) - brush_ridge(b - 0.06, r.w);
            let rim = smoothstep(0.25, 0.0, side) * sign(b);
            let tip = smoothstep(0.2, 0.0, end) * sign(a);
            out.lean = vec2<f32>(-along.y, along.x) * (slope * 0.55 + rim) + along * tip * 0.8;
            out.id = r.y;
        }
    }
    return out;
}

// What a broad stroke makes of the motif at `q`: its mean round about.
fn brush_kept(q: vec2<f32>, w: f32) -> vec3<f32> {
    let e = w * 1.6;
    return 0.25 * (brush_source(q + vec2<f32>(e, e)) + brush_source(q + vec2<f32>(-e, e))
        + brush_source(q + vec2<f32>(e, -e)) + brush_source(q - vec2<f32>(e, e)));
}

fn brush(p: vec2<f32>, width: f32, clock: f32, stir: f32) -> Paint {
    var o = Paint(brush_source(p), vec2<f32>(0.0), 0.5);
    o = brush_coat(p, width, 1.0, clock, stir, 0.0, o);
    o = brush_coat(p, width * 0.55, 2.0, clock, stir, 0.3, o);
    o = brush_coat(p, width * 0.28, 3.0, clock, stir * 0.8, 0.28, o);
    return o;
}
