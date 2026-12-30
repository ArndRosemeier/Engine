# Patched dependencies

## wgpu-25.0.2

wgpu 25.0.2 from crates.io with one fix: `RenderBundle` now releases its
bundle when dropped (`src/backend/wgpu_core.rs`, look for "Engine patch").
Unpatched, every render bundle the engine records stays in memory for the
life of the device, so scenes that re-record bundles slow down and grow by
hundreds of megabytes a minute. Newer wgpu versions hold bundles by `Arc`
and do not need this. Remove the `[patch.crates-io]` entry in the root
`Cargo.toml` and this folder when the engine moves to such a version.

Four more, for a web page only (`src/backend/webgpu.rs`, "Engine patch"):
every shader is given `diagnostic(off, derivative_uniformity)`, since a
browser refuses texture samples in branches that native drivers take;
`on_submitted_work_done` is implemented; the callback for a lost device
lives until it is called; and pipelines created inside
`Device::pipelines_beside` are compiled beside the page, their `is_made` says
when they may be used (`src/backend/webgpu/made_beside.rs`). In a page with threads each browser object is held
with the thread that made it (`src/backend/webgpu/held.rs`), so the engine's
threads may read what holds a buffer, a use of the object itself on another
thread stops with a message, and one dropped there is freed on its own; for
the same reason `WindowHandle` always asks for `Send` and `Sync`
(`src/api/surface.rs`). A native build does not compile that file.

## wgpu-core-25.0.2

wgpu-core 25.0.2 from crates.io with three changes. The first: binding a bind group (or
executing a render bundle) no longer walks every texture it holds to check
that each is initialized, once all of them were found initialized and no
sampled or storage texture was discarded since. Unpatched, each bind of the
material table checks thousands of textures and their init-state locks, about
1.4 ms a frame of the main thread in HeroWorld's city on an RTX 5070. Look
for "Engine patch" in `src/command/memory_init.rs` (the cache and the discard
epoch), `src/command/render.rs`, `src/command/compute.rs`,
`src/command/bundle.rs`, `src/binding_model.rs` and `src/device/resource.rs`.
Games that patch wgpu to Engine's copy must patch `wgpu-core` the same way.

A second change: `live_report::live_resources()` lists every live buffer and
texture by label with its size (`src/live_report.rs`; registered where
`device/resource.rs` creates them, removed in their `Drop` in
`src/resource.rs`). Engine's `gpu memory` log line prints the largest groups,
so a game can see what holds its video memory.

A third: the pool of command encoders lets go of those it has not needed for
a while (`src/command/allocator.rs`). Unpatched, it keeps the most that ever
waited for the card at once, for the life of the device, and the driver keeps
RAM for each: a loading screen's thousands of uploads held gigabytes.
`live_report::command_encoders()` says how many live now and the most that did.

A fourth: a lost device no longer destroys its buffers and textures at once
(`Device::lose` in `src/device/resource.rs`). That takes the snatch lock for
writing, `Queue::submit` holds it for reading when a driver reset shows there,
and the thread waited for itself for ever: the game stood still, with no crash
report. In wgpu itself (`src/backend/wgpu_core.rs`) `poll`, `present`
and finishing a render bundle on a lost device return instead of panicking; the engine's callback says the loss.

## wgpu-hal-25.0.2

wgpu-hal 25.0.2 from crates.io, Vulkan only (`src/vulkan`, "Engine patch"):

- What a driver refuses is said with its Vulkan name and the place in the code
  (`[engine] graphics driver: ERROR_UNKNOWN at ...`), and kept in
  `vulkan::refusals()` for the crash report. wgpu makes one "unexpected error"
  of all of them.
- A pipeline the driver refuses is tried again without the pipeline cache and
  then without the driver's optimizer, each said in the same way.
- Acquiring a window image whose fence does not come in time says so instead
  of using a semaphore the card still holds.
- `src/vulkan/steps.rs`: where the driver has `VK_AMD_buffer_marker`, the card
  notes each pass and each part of the scene as it begins and as it is done, so
  a hang can be named to the step (`gpu_checkpoints.rs` reads it).
- Shaders are written without wgpu's 64-bit counter in every loop
  (`force_loop_bounding` in `src/vulkan/adapter.rs`): it is there for pages that
  nobody trusts, and with it a driver cannot unroll a loop of nine steps.

Games that patch wgpu to Engine's copy must patch `wgpu-hal` the same way.

## gpu-alloc-0.6.2

The memory allocator under wgpu-hal's Vulkan backend, 0.6.2 from crates.io
with these changes (look for "Engine patch" in `src/allocator.rs`,
`src/freelist.rs`, `src/block.rs` and `src/heap.rs`):

- A lasting buffer or texture of 256 KiB or more is cut at its own size from
  a free list when rounding it up to a power of two (what the buddy
  allocator does) would cost more than a sixteenth. A texture with its mip
  levels is 4/3 of a power of two, so it took half as much again; in
  Solvane's Valenport the rounding cost 1.2 of 5.0 GB of graphics memory,
  and Windows counts that memory against the program's RAM too.
- A lasting buffer or texture of 4 MiB or more gets memory of its own, freed
  with it. Cut from a chunk, it kept the whole chunk alive and left a gap
  when it went that only smaller blocks could use; mesh pages grow by
  doubling, so in Engine's village chunks held 872 MiB for 528 MiB of
  blocks.
- Short-lived blocks (wgpu's staging buffers for uploads) have free lists of
  their own, apart from lasting blocks, and stretch chunks no larger than the
  game's hint (wgpu let them grow to 128 MiB). A block takes the smallest gap
  that fits it rather than the newest.
- `device_memory_held()` says how much device memory all allocators hold;
  less the buffers and textures, it is the room lost in chunks (Engine's
  `gpu memory` line prints it).

Together, in the size-3 village: 1067 MiB held for 715 MiB of buffers and
textures before, 772 MiB for 710 after. Games that patch wgpu to Engine's
copy should patch `gpu-alloc` the same way; without it they only use more
memory.

## meshopt-web

meshopt 0.7.0 from crates.io (MIT or Apache-2.0) cut down to what the engine
calls, for web builds only (`tools/web.py`); native builds use the published
crate. The published one does not build for `wasm32-unknown-unknown`: its
other parts want a C++ library. `src/cpp_new.rs` gives the rest `new` and
`delete`. Take a newer meshopt here when the engine takes one.
