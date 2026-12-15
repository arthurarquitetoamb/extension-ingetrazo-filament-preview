# Filament Preview for IngeTrazo

Real-time PBR preview of the IngeTrazo model with
[Filament](https://github.com/google/filament), the
physically based rendering engine created by Google.
All credit for the renderer goes to the Filament team;
this plugin only bridges IngeTrazo scene data into it.

Tested with IngeTrazo 0.6.5.1.

<img width="897" height="684" alt="filament" src="https://github.com/user-attachments/assets/a6c4e275-920c-4e5f-96f7-5d40a0666571" />


## Integration with the IngeTrazo render

The preview assimilates what the native IngeTrazo
render already knows:

- **Lights**: the sun follows the viewport sun
  direction, and the Render Studio lights placed in
  the scene (area and spot, with position, direction,
  power and colour) are carried into the preview.
- **Materials**: colours, textures, transparency and
  reflective finishes (glossy, metal, glass, mirror)
  become PBR materials; transparent image pixels are
  empty, including for shadows.
- **Sections**: an active section plane or section
  box clips the preview geometry exactly, so the cut
  model is what you see.

## Fast visualization

Open preview exports the scene and launches the
Filament viewer in seconds, for presentation while
modelling: orbit, zoom and pan with presentation
lighting, without a full render setup. The
**Install Filament** button downloads the official
Filament release for your system into a per-user
folder, with no administrator rights and no manual
configuration.

## GLB export

**Export GLB** writes a binary glTF file carrying the
same characteristics: **section cuts**, Render Studio
lights as standard `KHR_lights_punctual` lights,
PBR materials with textures and reflective finishes,
and the IngeTrazo camera. The file opens in Blender
and other glTF viewers with lights and materials
intact.

## Install

Copy `filament_preview.py` into the IngeTrazo plugins
folder and restart IngeTrazo. The panel is pinned in
the plugins window. Use **Install Filament** once,
then **Open preview**.

## License

GPL-3.0-or-later. Filament itself is Apache-2.0,
copyright Google.

