# Wild plants

What `wild_plant_model` (`engine/src/vegetation/plants.rs`) grows: 51 plants of `WildPlant` (jungle, fen, deep
wood, warm coast, crags and steppe, heights), two or three variants of each, three levels of detail.

They come from [TreeGen Studio](https://github.com/SamG-Coder/ProcThreeTree) (ProcThreeTree) 2.30.2, used under
the MIT licence in `LICENSE-ProcThreeTree`. The levels of detail, sway, shade, light, barks and twigs are Engine's own.

- `wild.bin`: the meshes, written by `node tools/plants/grow.mjs <ProcThreeTree folder> <out>` (half a minute).
  With names of plants behind the folders it grows only those and tells what they cost.
- `skins.webp`, `skins_relief.webp`: what they wear, three rows of the vegetation atlas, packed by
  `python tools/plants/skins.py <out> <folder of sprigs>`. The skins (streaked, veined, pear, barrel, log) are pale,
  for each plant brings its own colours. The sprigs (gorse, broom, heather, bilberry, sagebrush, rockrose,
  juniper) are pictures made for this project with Meta Muse, their relief read by fal.ai Patina: `made.json`
  has the prompts.

To add a plant, name its species in `PLANTS` of `grow.mjs` and in `WildPlant`, in the same place. The tool takes
all three kinds the generator makes:

- **Grown of grids** (its `nature` plants: big leaves, cacti, fungi): give its `cell`.
- **Loose strips** (flowers and grasses, `close: true`): simplified, then thinned; those that stay get wider.
- **Shrubs and trees** (`bark` and `leaves`): the wood wears one of our barks, the leaves become pictured twigs.

Small ones stand in a `patch` of several, for one alone is not worth a draw. Look at them near, in the middle and
far with `ENGINE_VEG_STAND=Wild:Gorse,Heather` in `examples/vegetation`; `Jungle` shows the first eight.
