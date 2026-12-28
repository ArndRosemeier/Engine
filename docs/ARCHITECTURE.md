# Engine architecture

## Canonical Spine

| Task | Use | Guard |
| --- | --- | --- |
| Prepare collision under a walker | `Physics::update_ground` → `GroundAhead::resolve` on `Volume::collision_region` | `prepared_ground_rejects_changed_neighbours`, `prepared_ground_is_reused_and_an_edit_wins`, `collision_overlap_samples_each_missing_corner_once` |
| Register a shader program | World::add_material | Exact source, valid code and finite values |
| Animate a material | World::set_material_param | Independent revisions |
| Time a breaking crest, its foam and spray | `size` and its shader twin `surf_size` give each wave a place in its set. `surf_wave` supplies `Wave.impact` to the lip, toe and spray at launch. `surf_gather` carries the mesh and `surf_drift` the wake. | `a_tall_breakers_wake_survives_the_handover`, `a_breaker_spills_in_sections_and_changes_rows_continuously`, `white_water_tumbles_without_flicker` |
| Assign a surface | World::set_entity_material via World::set_custom_material | Reject unknown IDs |
| Turn a four-legged herd animal | `Herds::add_rigged_animal` with the prepared `LifeRig` → `Turning` for the heading and `LifeState` for the stance. Keep the simulation independent of the camera. | `a_turn_keeps_a_diagonal_down_and_a_glance_needs_no_step` |
| Simplify a prop or a crowd model for distance | `mesh::lod_indices` before sharing maps or packing vertices. Keep UV seams wherever a map uses them. | `far_props_and_skins_keep_separate_tiles_of_a_texture` |
| Prepare GPU bindings | render::custom::Materials::sync | Four variants per source and separate bindings |
| Check readiness | World::material_ready | Per-ID readiness after worker completion |
| Stream rock above ground | `WorldGenerator::density` plus `solid_above` → `build_block` and `build_far` | `distant_arch_preserves_the_window_across_tile_levels` |
| Find floors and ceilings in generated land | `WorldGenerator::height_with` and `TerrainColumn::surfaces` | `old_generators_and_callers_keep_their_height`, `bridge_floor_and_roof_share_one_column_with_water` |
| Share a model's lists between its copies (points, key times) | `shared::Shared`: clone it, writing copies it first | `copies_share_until_one_is_written` |
| Keep a map's texels small in RAM | `MapBytes::pack` when the map is finished, `MapBytes::texels` to read it without unpacking it for good | `packed_maps_read_the_same_take_less_and_are_shared_by_content` |
| Put a mesh's surfaces on the card | `PackedMesh::new` → `surface_rows::lease`; the vertex names its row, the lease keeps it | `rows_are_shared_counted_and_reused_and_the_card_gets_what_changed`, `packed_vertices_keep_what_the_shaders_read` |
| Keep what a close LOD level needs to come back to the card | `LevelCopies` (`world_level_copies.rs`), compressed by `StoredMesh` | `released_meshes_spare_the_levels_that_come_back`, `a_stored_mesh_comes_back_bit_for_bit_and_takes_less` |
| Keep something that is seldom read out of RAM | `Shared::put_away` and `Shared::read` for a list, `Spilled::keep` (`spill.rs`) inside the engine | `a_list_put_away_reads_the_same_and_comes_back_to_stay`, `spilled_bytes_come_back_and_take_no_memory` |
| Take what nothing draws off the card | `World::let_lod_leave` and `World::set_lod_detail_unload` → the residency pass (`world_lod_residency.rs`) | `a_world_that_releases_meshes_lets_every_big_far_set_leave` |
| Build stone rooms and stairs | Architecture constructors | arch_sight_and_motion_share_the_cut and private solids doctest |

## Terrain columns

One generator owns the base height and the density of rock. Old generators
supply only `height(x, z)`. The default density is the base minus y. An
overhang or cave composes a new density with that value. Keep the base
independent of the volume so a query never calls itself. The default
`HeightQuery::Base` delegates to this existing input. A finite base can
lie inside solid rock or above an opening.

| Need | Use |
| --- | --- |
| Uncut ground for old callers and distant tiles | `height(x, z)` |
| Highest upward crossing of solid into air between two elevations | `height_with(x, z, Topmost { min, max })` |
| Floor or ceiling on one side of an elevation | `FloorBelow { y, reach }` or `CeilingAbove { y, reach }` |
| Nearest upward-facing boundary for placement | `ClosestFloor { y, reach }` |
| All boundaries bottom to top | `TerrainColumn::new(gen, x, z).surfaces(min, max, step)` |
| Support on the live scene including placed meshes and voxel edits | `World::ground_below` |

Queries describe the generated field before cliff displacement and edits.
A floor query searches for a boundary. Check the starting density if
the search must begin in air, then check slope and clearance separately.
Water and surface queries share the sign change and linear interpolation
in `stream::column`. Only water closes an open span at its simulation
bottom. Exact endpoints count. Default spacing is half a metre. Features
narrower than a step may disappear between samples. A column caches the
base once. Use a short reach for individual probes and run surveys on workers.

`carved_below` and `solid_above` give conservative absolute elevations
over each requested rectangle. They expand near voxel generation up to
2 km either side of the base. Returning None keeps the ordinary margin.
A formation needs a bound even if its highest point stands between base
height samples.

### Sparse rock on far tiles

`build_far` keeps the height grid and its water. Where `solid_above`
reports rock, `far_rock::append` splits just the occupied part of the tile
into 16 by 16 cell patches. One extra sample on every side supplies
gradients. Four rolling horizontal slices feed the Engine marching cubes
routine. Near GPU surface nets stop up to one cell short of the edge.
Two extra cells continue the rock into the adjacent block, tapering
inwards to avoid coplanar faces. Pier bases extend into the lowered far ground. The
worker appends the triangles to that tile with the same vertex encoding,
culling bounds, upload, visibility and retirement as its ground.

Give tight rectangular bounds, including any overhanging edges. Sparse
formations share a world lattice at the outer voxel spacing (4 m with
default settings), even when adjacent tiles use different height grids.
Leave several cells of clearance for an opening. Very broad or complex
additions can change detail at a tile edge. Over 64 patches, 640 vertical
cells per patch or 96,000 added vertices, the worker retries the tile
at half resolution. If even one coarse patch exceeds the limits it keeps
only the base. Underground cuts and player edits stay local to near voxels.

The two meshes share the exposed material. `fill_with_ground` marks
added rock above the base and `far_rock` tags its vertices directly.
The shader leaves base paint off these surfaces. Set
`GroundLayers::with_exposed_rock` to texture them and other exposed
surfaces such as fresh edits. The optional underground layers still
take precedence inside caves. The palette index is checked by
`exposed_rock_uses_a_checked_layer_and_keeps_cave_layers`.
`GroundLayers::with_exposed_rock_within` names another layer for the
exposed surfaces inside a rectangle of the world (up to eight; the first
that holds a point wins, the world's layer takes the rest). The shader
picks it per pixel (`gp_exposed_layer`); the rectangles are checked by
`a_part_of_the_world_takes_an_exposed_rock_of_its_own`.
`GroundLayers::with_rock_cap(rock, cap)` draws exposed rock of one layer
in another where it faces up (the weight the grass uses), so the top of
a tunnel's roof or a ledge grows turf. The cap is paint only (no blades
stand on rock over the land) and is not rock of the land, so under the
land it gives way to the cave layers. Checked by
`exposed_rock_takes_a_cap_of_another_layer`.

## Structural masonry

Build the rendered piece, colliders and opening together with Architecture.
The private builder cuts the same profile for the ring, vault and blockers.
Solids are read-only and the optional culling quad encloses the arch.

## Custom materials

The world assigns sequential IDs to at most 512 materials with at most 64
different sources. Registration resolves the first successful identical source once. The renderer owns the
device, layouts, HDR format and pipeline states. One world token scopes its
pending jobs and finished bindings. A new world invalidates both, even if it
reuses IDs. Each material has its own uniform buffer and bind group.

If a future setting changes pipeline state or layouts per material, include
it in program identity before sharing. If IDs become removable, replace the
append-only owner rule and the count check together.
