//! Starting the world afresh while the program runs: [`World::reset`].
//!
//! Part of `impl World`, split from `world.rs` by topic.

use super::*;

impl World {
    /// Start the world afresh, as if the program had just started: for a
    /// game that leaves a session for its menu, or switches characters,
    /// without starting the process again.
    ///
    /// Everything in the scene goes: entities and their components, models,
    /// LOD sets, lamps, terrain and the world stream, water, sky, air and
    /// weather, physics, characters, solids, navigation and crowds, spaces
    /// and portals, particles and other effects, decals, prefabs, textures,
    /// terrain and custom materials, the camera and the light. Playing
    /// sounds and music stop.
    ///
    /// What stays is what belongs to the program rather than the scene: the
    /// settings it started with and the display and quality settings as they
    /// are now (quality preset and what it set, TAA, tone map, render scale,
    /// view distance, vsync, full screen), close and Escape handling, the
    /// loading screen, the hitch log and crash reports, the changelog, the
    /// sound device with its volumes and mute, the game clock, and a verify
    /// run's checks and values.
    ///
    /// Ids keep counting: an [`EntityId`], lamp, texture or material id from
    /// before names nothing afterwards, so a kept id is an error
    /// ("unknown entity"), never another thing. The renderer notices the
    /// reset and drops every GPU copy of the old scene before the next
    /// frame. The old scene is freed on a background thread, so a large
    /// world does not stall the frame that leaves it.
    pub fn reset(&mut self) {
        let mut old = std::mem::take(self);
        // Every field is named here, so a new one cannot be forgotten: it is
        // either the program's (kept: swapped back in), a counter or epoch
        // (carried forward, so nothing old is mistaken for new), or the
        // scene's (`_`: starts as in a new world).
        let World {
            camera: _,
            camera_ride: _,
            light: _,
            clear_color: _,
            limits,
            next_id,
            entities: _,
            order: _,
            order_stale: _,
            render_epoch,
            animated: _,
            animated_order: _,
            chunk_entities: _,
            render_origin: _,
            anchored_entities: _,
            anchored_chunks: _,
            proc_terrain: _,
            height_field: _,
            textures: _,
            surface_maps: _,
            materials: _,
            next_texture_id,
            texture_ids_synced: _,
            next_material_id,
            water_materials: _,
            resource_epoch,
            reupload,
            gpu_check,
            gpu_info,
            renderer_rebuild,
            debug_shading,
            instance_epoch,
            touched: _,
            spawned: _,
            fresh: _,
            despawned: _,
            scene_epoch,
            render_bump_site: _,
            lods: _,
            next_lod,
            lod_follow: _,
            lod_bias,
            lod_fade,
            default_terrain_material: _,
            default_water_material: _,
            pointer_lock,
            fullscreen,
            fullscreen_shortcut,
            bind_listen,
            escape_quits,
            played_pointer: _,
            loading,
            spare,
            time,
            view_distance,
            haze: _,
            sky: _,
            physical_sky: _,
            sky_ticked: _,
            sky_moons_rev,
            sky_atmo_rev,
            atmosphere: _,
            volumetric_clouds: _,
            atmo_sky_light: _,
            globe: _,
            view_carried: _,
            space_sky: _,
            space_dome: _,
            moons: _,
            // An emitter of the particles, which are cleared below.
            weather_rain: _,
            rain_particles: _,
            lightnings: _,
            lightning_was_active: _,
            rain_breaches: _,
            next_rain_breach,
            rain_breach_rain: _,
            wetness: _,
            puddles: _,
            wetness_fixed: _,
            snow_cover: _,
            wet_settled: _,
            air_glow: _,
            light_shafts: _,
            under_land_light: _,
            floor_glow: _,
            wind: _,
            season: _,
            leaf_clearance: _,
            trodden: _,
            glow: _,
            texture_by_content: _,
            auto_textures: _,
            memory_budget,
            gpu_census,
            texture_sweep: _,
            texture_updates: _,
            live_textures: _,
            torch: _,
            lamps: _,
            next_lamp,
            lamp_shadow_budget,
            hierarchy: _,
            prefabs: _,
            prefab_instances: _,
            nav: _,
            shadows,
            shadow_cascade_refresh,
            lamp_shadow_refresh,
            shadow_cache,
            ground_store,
            bloom: _,
            depth_of_field: _,
            motion_blur: _,
            painted: _,
            dazed: _,
            ripples: _,
            ambient_occlusion,
            weathering: _,
            eye_adaptation: _,
            eye_adaptation_epoch,
            eye_adaptation_stops: _,
            materials_compiled: _,
            global_illumination,
            voxel_terrain: _,
            ground_map: _,
            ground_map_view: _,
            ground_map_far: _,
            land_top: _,
            land_top_epoch,
            ground_paint: _,
            stream: _,
            water_level: _,
            water_depth: _,
            still_waters: _,
            next_still_water,
            wake_s: _,
            voxel_baseline_rev: _,
            water: _,
            water_terrain_rev: _,
            fluids: _,
            physics: _,
            driven: _,
            solids: _,
            collider_box_solids: _,
            sim_clock: _,
            sim_tick: _,
            sim_alpha: _,
            sim_poses: _,
            buildings: _,
            element_states: _,
            falling: _,
            rubble: _,
            ragdolls: _,
            rooms: _,
            reflection_probes: _,
            decals: _,
            grading: _,
            crowds: _,
            making_way: _,
            ssr,
            entity_rooms: _,
            unseen: _,
            unseen_rev: _,
            land_curve: _,
            widened: _,
            shaped: _,
            round: _,
            lands: _,
            camera_land: _,
            next_land,
            land_shade: _,
            zfight: _,
            floating: _,
            walk_through: _,
            jitter: _,
            verify,
            components: _,
            settings,
            env_overrides,
            ground: _,
            cpu_meshes,
            entity_names: _,
            vsync,
            whats_new_button,
            game_changelog,
            shadow_contact: _,
            shadow_contact_epoch,
            hitch_spans,
            hitch_log,
            crash_reports,
            hitch_ms,
            step_spans,
            lod_members: _,
            level_copies: _,
            packing: _,
            remeshed: _,
            packed_ahead: _,
            lost_meshes: _,
            residency_wait: _,
            levels_coming: _,
            land_pending: _,
            bodies_behind: _,
            residency_seen: _,
            lods_seen: _,
            screenshot_queue,
            screenshots_written,
            close_request,
            exit_requested,
            ready,
            collision: _,
            space_by_name: _,
            next_space_id,
            spawn_space: _,
            live_space: _,
            environment_spaces: _,
            portals: _,
            next_portal_id,
            portal_recursion: _,
            portal_view_distance: _,
            portal_view_from: _,
            travel_prev: _,
            travel_gate: _,
            far_views: _,
            screen_view: _,
            camera_feed: _,
            feed_textures: _,
            particles,
            float_texts: _,
            custom_materials: _,
            asteroid_look: _,
            anim_events: _,
            labels_on_screen: _,
            destruction_effects: _,
            audio,
            auto_audio: _,
            ribbons: _,
            fx_volumes: _,
            fx_liquids: _,
            local_fog: _,
            plumes: _,
            interiors: _,
            comets: _,
            pieces: _,
            drifts: _,
            next_drift,
            body_fx: _,
            fx_lines: _,
            fx_player: _,
            quality,
            taa,
            render_scale,
            min_render_scale,
            occlusion_mode,
            occlusion_stats,
            tone_map,
            grass,
            auto_tune,
            generation,
        } = &mut old;

        // The program's: kept as they are.
        macro_rules! keep {
            ($($f:ident),* $(,)?) => { $( std::mem::swap(&mut self.$f, $f); )* };
        }
        keep!(
            limits,
            gpu_info,
            debug_shading,
            lod_bias,
            lod_fade,
            pointer_lock,
            fullscreen,
            fullscreen_shortcut,
            bind_listen,
            escape_quits,
            loading,
            spare,
            time,
            view_distance,
            memory_budget,
            gpu_census,
            lamp_shadow_budget,
            shadows,
            shadow_cascade_refresh,
            lamp_shadow_refresh,
            shadow_cache,
            ground_store,
            ambient_occlusion,
            global_illumination,
            ssr,
            verify,
            settings,
            env_overrides,
            cpu_meshes,
            vsync,
            whats_new_button,
            game_changelog,
            hitch_spans,
            hitch_log,
            crash_reports,
            hitch_ms,
            step_spans,
            screenshot_queue,
            screenshots_written,
            close_request,
            exit_requested,
            ready,
            audio,
            quality,
            taa,
            render_scale,
            min_render_scale,
            occlusion_mode,
            occlusion_stats,
            tone_map,
            grass,
            auto_tune,
        );
        // The z-fighting watch (ENGINE_ZFIGHT) starts again on the new scene.
        self.watch_z_fighting_from_env();
        self.watch_floating_from_env();
        self.watch_walk_through_from_env();
        self.watch_jitter_from_env();
        // Which CPU copies of meshes go stays; the old scene's waiting ones are gone.
        self.cpu_meshes.forget_scene();
        // Sounds of the old scene stop; the device, volumes and mute stay.
        self.audio.reset_scene();
        // Counters and epochs go on from where they were, one step further,
        // so the renderer never takes something new for something it holds.
        self.next_id = *next_id;
        self.next_texture_id = *next_texture_id;
        self.texture_ids_synced = *next_texture_id;
        self.next_material_id = *next_material_id;
        self.next_lod = *next_lod;
        self.next_lamp = *next_lamp;
        self.next_land = *next_land;
        self.next_still_water = *next_still_water;
        self.next_rain_breach = *next_rain_breach;
        self.next_space_id = *next_space_id;
        self.next_drift = *next_drift;
        self.next_portal_id = *next_portal_id;
        self.render_epoch = *render_epoch + 1;
        self.resource_epoch = *resource_epoch + 1;
        self.instance_epoch = *instance_epoch + 1;
        self.scene_epoch = *scene_epoch + 1;
        self.eye_adaptation_epoch = *eye_adaptation_epoch + 1;
        self.land_top_epoch = *land_top_epoch + 1;
        self.shadow_contact_epoch = *shadow_contact_epoch + 1;
        self.sky_moons_rev = *sky_moons_rev + 1;
        self.sky_atmo_rev = *sky_atmo_rev + 1;
        self.reupload = (reupload.0 + 1, reupload.1 + 1);
        self.gpu_check = *gpu_check;
        self.renderer_rebuild = *renderer_rebuild;
        self.generation = *generation + 1;
        // Particles live on the GPU and go by command: clear them in place
        // (their handles stay stale), then keep the cleared set.
        particles.clear();
        std::mem::swap(&mut self.particles, particles);

        // The old scene (meshes, terrain, physics, threads of the stream)
        // is freed off the main thread.
        let freed = crate::parallel::spawn_background("engine world reset", move || drop(old));
        if let Err(e) = freed {
            eprintln!("[engine] world reset frees the old scene here: no thread ({e})");
        }
    }

    /// How many times the world was [`reset`](Self::reset) (0 at start).
    pub fn generation(&self) -> u64 {
        self.generation
    }
}
