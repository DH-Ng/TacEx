"""Run this inside the Isaac UI script editor to get the current camera pose.

Useful when you’ve manually positioned the camera in the scene and want to reuse that pose in a later simulation.
"""

import omni.kit.viewport.utility as viewport_utils
from pxr import Gf

# Get the active viewport window
viewport_window = viewport_utils.get_active_viewport_window()
# Get the current camera pose (World Transform Matrix)
camera_transform = viewport_window.camera.get_world_transform()

# Extract Position
position = camera_transform.ExtractTranslation()
# Extract Rotation as a Quaternion (Real, I, J, K)
rotation = camera_transform.ExtractRotation().GetQuaternion()

print(f"Position: {position}")
print(f"Rotation (WXYZ): {rotation}")
