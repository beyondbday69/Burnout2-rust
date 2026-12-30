struct Uniforms {
    vp: mat4x4<f32>,
    model: mat4x4<f32>,
    cam_pos: vec4<f32>,
    sun_dir: vec4<f32>,     // xyz, w = sun_intensity
    sun_col: vec4<f32>,     // rgb, w = wet
    fog_col: vec4<f32>,     // rgb, w = fog_density
    extra: vec4<f32>,       // x = snow, y = car_mud, z = is_terrain (1/0), w = is_trail
};

@group(0) @binding(0)
var<uniform> u: Uniforms;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
};

struct VertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
};

@vertex
fn vs_main(in: VertIn) -> VertOut {
    var out: VertOut;
    let wp = (u.model * vec4<f32>(in.pos, 1.0)).xyz;
    out.clip_pos = u.vp * vec4<f32>(wp, 1.0);
    out.world_pos = wp;
    out.world_normal = normalize((u.model * vec4<f32>(in.normal, 0.0)).xyz);
    out.uv = in.uv;
    out.color = in.color;
    return out;
}

fn agx_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = x * (x + 0.0245786) - 0.000090537;
    let b = x * (0.983729 * x + 0.4329510) + 0.238081;
    return clamp(a / b, vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VertOut) -> @location(0) vec4<f32> {
    if (u.extra.w > 0.5) {
        // Tire trail
        let dist = length(u.cam_pos.xyz - in.world_pos);
        let fog_f = 1.0 - exp(-dist * u.fog_col.w);
        let col = mix(in.color.rgb, u.fog_col.rgb, clamp(fog_f, 0.0, 1.0));
        return vec4<f32>(pow(agx_tonemap(col), vec3<f32>(1.0 / 2.2)), in.color.a);
    }

    let n = normalize(in.world_normal);
    let v = normalize(u.cam_pos.xyz - in.world_pos);
    let l = normalize(u.sun_dir.xyz);
    let h = normalize(l + v);

    var albedo = in.color.rgb;
    var rough = 0.55;
    var spec_k = 0.25;

    if (u.extra.z > 0.5) {
        // Terrain: color.r = road, color.g = worn, color.b = loose, color.a = rock
        let road = in.color.r;
        let worn = in.color.g;
        let loose = in.color.b;
        let rock = in.color.a;

        let grass_col = vec3<f32>(0.10, 0.16, 0.07);
        let gravel_col = vec3<f32>(0.24, 0.21, 0.18);
        let road_col = mix(vec3<f32>(0.17, 0.16, 0.15), vec3<f32>(0.11, 0.09, 0.07), worn);
        let rock_col = vec3<f32>(0.26, 0.26, 0.27);

        var ground = mix(grass_col, gravel_col, clamp(loose * 1.2, 0.0, 1.0));
        ground = mix(ground, rock_col, clamp(rock * 1.1, 0.0, 1.0));
        ground = mix(ground, road_col, clamp(road, 0.0, 1.0));

        // Wetness darkening
        let wet = u.sun_col.w;
        ground *= mix(1.0, 0.65, wet * (0.4 + 0.6 * road));
        rough = mix(0.85, 0.22, wet * road);
        spec_k = mix(0.08, 0.55, wet * road);

        // Snow blanket
        if (u.extra.x > 0.01) {
            let n_var = sin(in.world_pos.x * 0.05) * cos(in.world_pos.z * 0.05) * 0.5 + 0.5;
            let snw = u.extra.x * smoothstep(0.50, 0.85, n.y + (n_var - 0.5) * 0.2) * mix(0.95, 0.78, road);
            ground = mix(ground, vec3<f32>(0.86, 0.91, 0.97), snw);
            rough = mix(rough, 0.75, snw);
        }
        albedo = ground;
    } else {
        // Car / Wheel
        let kind = in.color.a;
        if (kind < 0.5) {
            // Paint with clearcoat + mud
            rough = 0.18;
            spec_k = 0.95;
            let mud_mask = clamp(u.extra.y * (1.0 - smoothstep(0.25, 1.1, in.world_pos.y - u.model[3][1])), 0.0, 0.9);
            albedo = mix(albedo, vec3<f32>(0.16, 0.11, 0.07), mud_mask);
            rough = mix(rough, 0.82, mud_mask);
        } else if (kind > 2.5) {
            // Wheel
            rough = 0.68;
            spec_k = 0.18;
            let mud_mask = clamp(u.extra.y * 0.9, 0.0, 0.85);
            albedo = mix(albedo, vec3<f32>(0.14, 0.10, 0.06), mud_mask);
        }
        if (u.extra.x > 0.01) {
            let frost = u.extra.x * smoothstep(0.4, 0.9, n.y) * 0.35;
            albedo = mix(albedo, vec3<f32>(0.88, 0.92, 0.98), frost);
        }
    }

    let ndl = max(dot(n, l), 0.0);
    let ndh = max(dot(n, h), 0.0);
    let spec_pow = mix(128.0, 8.0, rough);
    let spec = pow(ndh, spec_pow) * spec_k;

    let sky_hemi = mix(vec3<f32>(0.14, 0.16, 0.20), u.fog_col.rgb * 0.55, n.y * 0.5 + 0.5);
    let lit = albedo * (sky_hemi + u.sun_col.rgb * u.sun_dir.w * ndl) + u.sun_col.rgb * u.sun_dir.w * spec;

    // Distance + golden hour volumetric-style height fog
    let dist = length(u.cam_pos.xyz - in.world_pos);
    let sun_align = pow(max(dot(-v, l), 0.0), 6.0);
    let fog_tint = u.fog_col.rgb + u.sun_col.rgb * (sun_align * 0.45 * u.sun_dir.w * 0.35);
    let fog_f = clamp(1.0 - exp(-dist * u.fog_col.w), 0.0, 1.0);
    let final_lin = mix(lit, fog_tint, fog_f);

    let mapped = pow(agx_tonemap(final_lin * 0.95), vec3<f32>(1.0 / 2.2));
    return vec4<f32>(mapped, 1.0);
}

// ---- UI / Touch Overlay Shader ----
struct UiVertIn {
    @location(0) pos: vec2<f32>,
    @location(1) color: vec4<f32>,
};

struct UiVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_ui(in: UiVertIn) -> UiVertOut {
    var out: UiVertOut;
    out.clip_pos = vec4<f32>(in.pos, 0.0, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_ui(in: UiVertOut) -> @location(0) vec4<f32> {
    return in.color;
}
