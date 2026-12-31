import bpy
import json
import os
from mathutils import Vector

bpy.ops.wm.open_mainfile(filepath="Venom_Rig.blend")

objs = []
for o in bpy.data.objects:
    bbox = [list(o.matrix_world @ Vector(c)) for c in o.bound_box] if o.type == 'MESH' else []
    objs.append({
        "name": o.name,
        "type": o.type,
        "parent": o.parent.name if o.parent else None,
        "location": list(o.location),
        "dimensions": list(o.dimensions),
        "materials": [m.name if m else None for m in o.data.materials] if hasattr(o.data, "materials") else [],
        "bbox_min": [min(p[i] for p in bbox) for i in range(3)] if bbox else None,
        "bbox_max": [max(p[i] for p in bbox) for i in range(3)] if bbox else None,
    })

os.makedirs("out", exist_ok=True)
with open("out/inspect.json", "w") as f:
    json.dump(objs, f, indent=2)

# Make sure all mesh objects are visible & evaluated for glTF export
bpy.ops.object.select_all(action='DESELECT')
for o in bpy.data.objects:
    o.hide_set(False)
    o.hide_viewport = False
    if o.type == 'MESH':
        o.select_set(True)

bpy.ops.export_scene.gltf(
    filepath="out/venom_raw.glb",
    export_format='GLB',
    export_apply=True,
    export_materials='EXPORT',
    use_visible=True,
)
print("Exported out/venom_raw.glb and out/inspect.json")
