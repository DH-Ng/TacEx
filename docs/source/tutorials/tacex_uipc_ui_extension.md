# Omniverse Extension - tacex_uipc

The `tacex_uipc` package also comes with a UI extension which is defined in `source/tacex_uipc/tacex_uipc/ui_extension.py`.

You can us it inside the "normal" ( = not standalone) Isaac Sim GUI.
It enables you to

- precompute a Tetrahedra mesh for a selected prim (via [wildmeshing](https://github.com/wildmeshing/wildmeshing-python) or Voxel based method)
- update the surface mesh based on the tetrahedra mesh
- create precomputed data for the `UIPC x Isaac` Attachments
- inspect the quality of a tet mesh (surface deviation, volume, number of tets, ...)

# Typical Workflow

A typical workflow is

- generate (precompute) the mesh
- check the max deviation
- look at the preview where it seems wrong
- adjust the settings
- repeat till you are happy
- save usd file with precomputed data

Here are some use cases:

| Use Case                                                                                                                            | How                                                          |
| ----------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| **Check shape accuracy**: <br />rounded edges, lost dots or lines, parts sticking out                                         | wireframe with `hide USD mesh` off, over the original      |
| **Check contact surface**: <br />the shape that will touch the gelpad, such as facets or voxel steps                         | solid preview with `edges on solid`                        |
| **Tune settings**: <br />compare epsilon_r and edge_length_r, or fTetWild against voxel                                       | change settings, generate again, compare preview and metrics |
| **Check resolution**: <br />fine enough where contact happens, not wasted on flat areas                                       | solid or wireframe surface view                              |
| **Look inside:** <br />whether the body is filled, or has unwanted cavities like the old hollow bases                         | `cut`, optionally with `interior edges`                  |
| **Check inner elements:** <br />before using a mesh as a deformable (e.g. a gelpad), such as how many tets span its thickness | `cut` along the thickness axis                             |
| **Inspect stored data** in a USD file before running a script that uses it                                                    | `Show Preview`                                             |

# Setup the Extension

To enable the extension, follow these steps:

1. **Add the search path of the repository** to the extension manager:

   - Navigate to the extension manager using `Window` -> `Extensions`.
   - Click on the **Hamburger Icon** (☰), then go to `Settings`.
   - If not already present, in the `Extension Search Paths`, press the plus symbol and enter the path that leads to Isaac Lab's extension directory (`IsaacLab/source`)
   - In the `Extension Search Paths`, press the plus symbol and enter the absolute path to the`source` directory (e.g. `/home/user/Projects/TacEx/source`)
   - Click on the **Hamburger Icon** (☰) again and click `Refresh`.
2. **Search and enable your extension**:

   - Find the `tacex_uipc` extension under the `Third Party/User` category.
   - Toggle it to enable your extension.
   - Now you should see the `tacex_uipc` UI

> If you cannot activate the tacex_uipc extension, restart Isaac Sim and try it again.

![alt text](../_static/tutorials/tacex_uipc_extension/tacex_uipc_ui_extension.png)

# Precompute Tet Mesh

- Open the scene with the prim
- Select the mesh of the prim (or its parent Xform, then the first mesh below it is used)
- Choose the `mesher` and adjust its parameters
- press `Generate Tet Mesh`

The data is stored on the mesh prim and the metrics window opens. Save the USD file to use the precomputed tet data
for standalone simulations (uipc objects with `mesh_cfg=None`).

The parameters correspond to the config classes, and their defaults are the ones of these classes:

- `fTetWild`: [`TetMeshCfg`](../../../source/tacex_uipc/tacex_uipc/utils/mesh_gen.py)
- `Voxel`: `VoxelTetMeshCfg` (`voxel_size` 0 means that `resolution` is used)
- `Input mesh cleanup`: `TriMeshCleanupCfg`, applied to the triangle mesh before tetrahedralization

`Remove Tet Mesh Data` deletes the stored data again. Data coming from a referenced file has to be removed in that file.

# Preview

`Generate Tet Mesh` shows a preview of the tet mesh, `Show Preview` does the same for already stored data.

You can use it to check a tet mesh before you use it in a simulation. The preview shows where the problems are.

- `mode` `wireframe`: surface edges are green, with `interior edges` the inner ones are drawn in orange
- `mode` `solid`: shaded surface of the tet mesh, with triangle edges if `edges on solid` is checked
- `color` `quality`: color by the tet quality (mean ratio, 1 = regular): red (0) over yellow (0.4) to green (0.8 and
  above), magenta for inverted tets. An edge gets the color of its worst tet.
  - `color` `displacement`, `energy` or `force` (during a test simulation): colors with a color bar. They are shown as
  vertex colors; `unlit material` uses the deformation vis material instead (exact colors, but its first use compiles a
  shader, which blocks the UI for about 30 s).
  Choose the `colormap`; `color_max` sets its end (larger values are magenta), 0 uses the largest value so far.
  `energy per tet` shows one value per tet. For `drop`, the displacement excludes the rigid motion.
- lower `max_quality` to only show bad tets (also includes those inside the mesh)
  - finding bad elements: Set `color` to `quality`, then lower `max_quality` (e.g., try 0.4) until only the worst tets remain.
  - **Note**: color thresholds are a visual guide, not a tested limit for simulation stability.
- drag `cut` (along `cut_axis`) to look inside of the tet mesh
  - **Note**: its not a true corss-section: cuts keep or drop whole tets, so the cut face looks jagged
- the USD mesh is hidden meanwhile (`hide USD mesh`), `Hide Preview` restores it

The preview lives in the session layer of the stage, i.e. it is not saved into the USD file.

# Test Simulation
Runs a small [libuipc](https://github.com/spiriMirror/libuipc) simulation of the tet mesh stored on the selected mesh
and shows it in the preview, i.e. `mode`, `color`, `max_quality` and `cut` apply to the deforming mesh. It is
independent of the Isaac Sim timeline and does not change the USD file. It needs a CUDA GPU.

| `scenario` | Setup |
| --- | --- |
| `drop` | The mesh is deformable and falls onto a ground plane (at z = 0). |
| `indenter` | The mesh is deformable and fixed at its bottom, a rigid sphere or plate presses onto it. |
| `gelpad` | A deformable GelSight Mini gelpad (fixed at its back) lies on the ground plane (z = 0) at the x/y position of the object. The object is moved above it and pressed onto it as rigid body. `flip object` turns it upside down. |

Other gelpads: `gelpad` takes a USD file or a mesh prim of the stage (`Use selected prim`, then select the object),
with a precomputed tet mesh of at most 100k tets. Its back face has to be flat and point down; use the
`gelpad rotation` fields otherwise. The object is centered over the gelpad and moved down until it touches it, `depth`
is measured from there.

- `Start` (re-)starts with the current settings, `Pause / Resume` and `Step` control it, `Stop` shows the rest shape.
- One time step is simulated per UI frame, it pauses at `max_frames`.
- The status line shows the time, min. tet quality, inverted tets, max. displacement of the deformable body and the
  duration of the last step.

# Metrics

While the preview shows you where the problems are, the metrics tell you "how large they are".

`Generate Tet Mesh` and `Show Metrics` (for already stored data) open the window `TacEx Tet Mesh Metrics`. All values
are in mm (world scale of the mesh).

| Metric            | Meaning                                                                                                                                                                                              |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Surface deviation | Sampled distance between the USD mesh and the surface of the tet mesh, in both directions. `input -> tet mesh` is large if features are missing, `tet mesh -> input` if the tet mesh sticks out. |
| Volume            | Volume of the tets and of the USD mesh (only if it is closed).                                                                                                                                       |
| Counts            | Number of tetrahedra, points and triangles.                                                                                                                                                          |
| Tet quality       | Tet volumes, mean ratio quality (1 = regular tet), inverted tets, and whether the surfaces are closed.                                                                                               |

## Update Surface Mesh

The tet mesh data is saved separatly from the surface mesh.
If you want the surface mesh to be the same as the tet mesh, then press the `Update Surface Mesh` button.

This overrides the original tri-mesh surface with the surface from the tet mesh.
**Saving the USD file makes this change permanent.**

# Create Attachment

- select the rigid body (here you can select the xForm)
- press `shift` and select the tet mesh next (the selection order is important here!)
- then press the `Create Attachment` Button

Now you should see the attachment points, the rigid body center and the connection lines.
Example:
![alt text](../_static/tutorials/tacex_uipc_extension/compute_attachment.png)

![alt text](![alt text](../_static/tutorials/tacex_uipc_extension/compute_attachment_wireframe.png)

Save the updated USD file to keep the data.

# Tips

- If you changed the extension code, turn the extension off and on to update the extension code.
