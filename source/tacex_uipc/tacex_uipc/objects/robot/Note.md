Use Isaac × UIPC when

- You need realistic robot control: torque or impedance control, gains, force limits, actuator models. UipcRobot has only stiff position drives with a speed limit.
- Most of the scene is rigid: the robot, tables and clutter run fast in PhysX, and only gelpads and the touched objects go into UIPC.
- You rely on Isaac Lab: existing articulation assets, controllers, managers, randomization and RL tasks.
- Contact barely affects the robot: light touching or tactile data collection along a set trajectory, where one-way coupling is enough.
- Speed per step matters: in one run so far it was faster (84 vs 108 ms), though UIPC still took 82 of the 84 ms (needs more testing, especially in multi env setting).

Use pure UIPC when

- Two-way contact matters: grasping, insertion, squeezing. The solver couples everything, so there's no lag, matching dt or force feedback to tune. In the hybrid, objects can be crushed without coupling, and coupling showed impact spikes.
- The whole robot touches deformables: possible in principle, but UipcRobot currently disables link contact.
- Reproducing commanded motion precisely matters: it tracked better in some test runs, with the caveat about different drive stiffness.
- You want one physics engine to validate against.

What neither solves yet

- Parallel RL: UIPC objects in TacEx are single-environment, so you don't get PhysX's thousands of parallel envs in either setup. This is the biggest limit on the hybrid's main selling point.
- Free PhysX objects don't collide with UIPC objects, so anything the gel touches must be in UIPC.

Recommendation

- Use Isaac × UIPC as the default for robot learning and control work. 
- Use pure UIPC for contact-rich evaluation and as a reference to check the hybrid's coupling against.
