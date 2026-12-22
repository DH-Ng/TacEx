Assets are from https://danfergo.github.io/gelsight-simulation/

@article{9369877,
    title={Generation of GelSight Tactile Images for Sim2Real Learning},
    author={Daniel Fernandes Gomes and Paolo Paoletti and Shan Luo},
    journal={IEEE Robotics and Automation Letters},
    year={2021},
    volume={6},
    number={2},
    pages={4177-4184},
    doi={10.1109/LRA.2021.3063925},
}


-> STL files were imported into Isaac and turned into USD files.

-> The meshes were afterwards welded (STL files are unwelded triangle soups) and made solid: the base plates were thin
shells which are open from below, which is problematic for tet mesh computation. The outer surface is unchanged. See
`scripts/tools/assets/make_tactile_test_shapes_solid.py`. Note that the solid shapes have a larger volume, i.e. a larger mass
if it is computed from a density.

-> Every USD stores a precomputed tet mesh (`tet_points`, `tet_indices`, `tet_surf_points`, `tet_surf_indices` on the
mesh prim), computed with `TetMeshCfg(epsilon_r=0.002, edge_length_r=0.2)`. UIPC objects use it if `mesh_cfg=None`
(default). Recompute it with `scripts/tools/assets/precompute_tactile_test_shapes_tet.py` after changing a mesh, e.g. after
running `make_tactile_test_shapes_solid.py`, which removes the stored data.


The object base plates have a width and length of 16mm. The maximum height is 20mm.
We want to end up at the top of the shape, when we move to the object position.
This is why we set the xForm to be at the top.

Here is the cone asset as an example:
![cone_example_img](<Screenshot from 2025-07-25 12-10-33.png>)

Every asset is a rigid body with an SDF mesh.
