# Pole Balancing
**Task**: The robot should balance a pole on its end-effector while moving the end-effector to a goal position.

As a robot we use a Franka panda arm with the Single Adapter and a GelSight Mini as endeffector.

## base_env
`TacEx-Pole-Balancing-Base-v0`

- Actions (=6): Task space with relative IK Controller (dx, dy, dz, droll, dpitch, dyaw)
- Observations contain vision and proprioception data:
    - proprioception (=14): ee pos (=3), ee orientation (=3 -> roll, pitch, yaw), goal pos (=2 -> x,y), as well as the actions (=6)
    - vision (=24x32x1): depth map of the camera inside the GelSight Mini (no optical or marker simulation)

- Reward:
    - bonus rew, when ee is close enough to the pole
    - height part (keeps ee at the target height of 50 cm, with a penalty if ee is too close to the ground)
    - bonus rew, when the pole is upright (roll or pitch below 22.5 deg)
    - target tracking part (distance ee and goal)
    - staying alive reward
    - termination penalty
    - action_rate and joint_vel penalties

- Termination:
    - pole is out of bounds (x, y), more than 1 m away from the goal (x, y) or more than 5 cm away from the ee
    - roll or pitch of the pole is above 45 deg
    - ee or pole is below the minimum height of 30 cm
    - time out

At every reset, the robot and the pole are set to their default states. The x,y goal position is sampled within 5 cm (per axis) of the
initial pole position, the goal height is fixed to 50 cm.
