# Jungle plants

What `jungle_plant_model` (`engine/src/vegetation/plants.rs`) grows: eight plants, three variants of each,
three levels of detail.

They come from [TreeGen Studio](https://github.com/SamG-Coder/ProcThreeTree) (ProcThreeTree) 2.30.2, used under
the MIT licence in `LICENSE-ProcThreeTree`. The levels of detail, sway, shade and light are Engine's own.

- `jungle.bin`: the meshes, written by `node tools/plants/grow.mjs <ProcThreeTree folder> <out>`.
- `skins.webp`, `skins_relief.webp`: what they wear, a row of the vegetation atlas, packed by
  `python tools/plants/skins.py <out>`. Pale, for each plant brings its own colours. Two cells are free.

To add a plant, name its species in `PLANTS` of `grow.mjs` and in `JunglePlant`, in the same place. Only the
generator's `nature` plants are made of the grids this needs (it says so when one is not).
