# RoboCare hospital assets (Blender -> Unreal)

Generated headlessly by `blender/build_assets.py` (Blender 5.2.3, procedural bmesh, no downloaded or third-party assets, so no external licences).
Re-run: `PYTHONPATH=. .venv/bin/python blender/dump_layout.py && /Applications/Blender.app/Contents/MacOS/Blender -b --python blender/build_assets.py`.

## Contents
- `props/SM_*.fbx|glb` - 15 static meshes: bed, bedside table, patient chair, waiting chair, handover table, supply shelf, storage cabinet, reception desk, medical trolley, wheelchair, elevator car, 4 supply packages.
- `shell/hospital_shell.fbx|glb` - walls (with door openings), slabs, ceilings, room-coloured floor tiles (3 meshes, 12 material slots).
- `instances_ue.json` - 91 placements in Unreal units (cm, left-handed, yaw degrees) taken from the *simulation* geometry, so the Unreal scene matches the MuJoCo collision scene.
- `asset_report.json` - measured bounding boxes, triangle counts, materials, UV presence. `hospital.blend` - editable source.

## Checks done (measured, `asset_report.json`)
Origins sit on the floor (z-min 0 for every prop except the elevator car, whose floor plate is 10 cm below 0 on purpose); footprints match the simulation boxes
(bed 2.06 x 0.93 m, shelf 1.4 x 0.6 x 1.0 m, package 24 x 16 x 14 cm); 24 to 628 triangles per prop; every mesh has UVs (box projection) and named PBR materials
(flat colours, no textures). Renders in `results/blender_*.png` (Eevee preview, not final quality).

## Limits - read before using
- **Not imported into Unreal yet.** FBX/glTF export succeeded; the Unreal import, material setup, Lumen lighting and level assembly are not done or verified.
- Low-poly, flat-colour props; no textures/normal maps, no LODs, no collision proxies exported (MuJoCo holds the collision scene), no doors, no ceiling lights.
- Wheelchairs (3) are visual-only: they exist in Blender/Unreal but not in the MuJoCo scene.
- The robot mesh is not part of this set (the G1 comes from MuJoCo Menagerie; its Unreal import is a separate step).
- Trolley wheels are modelled but not separate/rotating in the export.
