This tutorial showcases how you can create an USD asset with GelSight Sensors.


# Set up the USD asset
First, open the Isaac GUI.

- create new file in `source/tacex_assets/Robots/your_dir`
- import your robot asset
- set it as default prim
- import the GelSight Mini case into the scene (drag and drop the file `source/tacex_assets/tacex_assets/data/Sensors/GelSight_Mini/Case.usd` into the scene)
-> Asset Path should be relative (is done automatically by Isaac), so that it works across different systems.
![alt text](../_static/tutorials/creating_robot_asset_with_sensors/rel_asset_path.png)

- move sensor case to desired position and attach with fixed joint to the articulation
- import gelpad asset `source/tacex_assets/tacex_assets/data/Sensors/GelSight_Mini/Gelpad.usd`
- move gelpad asset into desired position
- on the gelpad, plate and case meshes, enable `Invisible To Secondary Rays` (`primvars:invisibleToSecondaryRays`) and disable shadow casting (`primvars:doNotCastShadows`). This keeps them out of the depth image of the sensor camera, which sits behind them (`GelSight_Mini.usd` has this already).
- Isaac Lab 3.0: its renderer (Fabric Scene Delegate) ignores these two settings for the gelpad. Give the gelpad mesh a cutout material as well (OmniPBR with `Enable Opacity`, `Opacity Amount` 0 and `Opacity Threshold` 0.5), otherwise the sensor reads a full indentation (`GelSight_Mini.usd` has this already). The gelpad is then invisible in all cameras and the viewport; disable `Enable Opacity` to see it. Transparent materials do not work, they still show up in the depth image.

>[!NOTE]
> The sensor is defined once, in `Sensors/GelSight_Mini/GelSight_Mini.usd` (case, colliders and gelpad).
> `Case.usd` and `Gelpad.usd` only reference its two parts, so changes belong into `GelSight_Mini.usd`.

>[!NOTE]
> For another sensor geometry, `scripts/tools/assets/create_gelsight_sensor.py` creates such an asset and its sensor config
> from STL meshes of the case and gelpad, the camera pose and the maximum indentation depth (see `--help`).

>[!NOTE]
> We use different bodies for gelpad and sensor case to set different physics properties.

>[!IMPORTANT]
> Every joint needs the parent body (closer to the robot base) as `physics:body0` and the child as `physics:body1`:
> case -> body0 = robot link, body1 = case; gelpad -> body0 = case, body1 = gelpad. The same holds for extra frames
> such as a `TCP`. In the GUI, select the parent first and then the child when creating the joint.
> PhysX also accepts reversed joints, but Newton (e.g. `--vis newton`) fails with
> `ValueError: Reversed joints are not supported`.
> To fix an existing joint, swap `Body 0` and `Body 1` and also swap `localPos0`/`localRot0` with
> `localPos1`/`localRot1`.

## Create Robot with PhysX rigid body gelpad
- select the gelpad XForm and set its variant `physics` to `physx_rigid`. This adds the rigid body, the collider and the
  compliant contact material.
- attach gelpad to sensor case via fixed joint (select Xform of gelsight_mini_case_left and then of gelpad_left -> right click -> Create -> Physics -> Joint -> Fixed Joint )
- rename the joint to something like `FixedJointCaseLeft` to make it unique

Press play to check that it works as intended, i.e. Robot moves a little bit and the gelpads move accordingly.

## Create robot with UIPC gelpads
Instead of applying the rigid body api, we dont apply any Isaac Simulation property.
Instead we create tet mesh data and let UIPC simulate it.

Press play to check that it works as intended, i.e. Robot moves a little bit while the gelpads stay in place.


### Create precomputed data for uipc sim
You don't need to precompute data. In the standalone scripts you can decide if you compute the tet data (and attachment data) or use the precomputed ones to save some time.

To do this, first enable tacex_uipc ui extension (see [Guide](tacex_uipc_ui_extension.md)).
Then
- select gelpad mesh
- press the `Generate Tet Mesh` button
- select the sensor case first and then the gelpad mesh (order is important)
  - then press `Create Attachment`
- save the updated usd file

![alt text](../_static/tutorials/creating_robot_asset_with_sensors/uipc_gelpad.png)

# Create Config File
- go to `source/tacex_assets/tacex_assets/robots/franka` and create a new python file
- you can copy-paste the contents of another config file
- just adjust the `usd_path`in the spawn config, e.g.
`usd_path=f"{TACEX_ASSETS_DATA_DIR}/Robots/Franka/GelSight_Mini/Single_Adapter/physx_rigid_gelpad.usd"`
