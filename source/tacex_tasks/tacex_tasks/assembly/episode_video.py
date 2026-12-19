# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Video recording that captures whole episodes."""

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.utils.video_recorder import VideoRecorder


class EpisodeVideoRecorder(VideoRecorder):
    """Records exactly one episode of the viewed environment per clip.

    ``video_interval`` sets when a clip is requested. Recording then starts with the next episode of the
    environment ``viewer.env_index`` and ends when that episode ends, so ``video_length`` is ignored.
    A clip which is still running when the env is closed is written incomplete.
    """

    _armed = False

    def step(self) -> None:
        self._step_count += 1
        effective_step = self._step_count - self.cfg.step_offset
        if effective_step <= 0:
            return
        self._armed |= self._check_trigger(effective_step)

        env_id = self._env.cfg.viewer.env_index
        # first step of an episode: drop what an env.reset() may have interrupted
        if self._env.episode_length_buf[env_id] == 1 and (self._armed or self._recording):
            self._armed = False
            self._recording = True
            self._frames = []
            self._frames_step_count = 0
        if not self._recording:
            return

        self._frames_step_count += 1
        done = bool(self._env.reset_buf[env_id])
        if done or self._frames_step_count % self.cfg.frame_stride == 0:
            frame = self._get_frame()
            if frame is not None:
                self._frames.append(frame)
        if done:
            self._close_clip()


class EpisodeVideoEnv(ManagerBasedRLEnv):
    """:class:`ManagerBasedRLEnv` whose videos each contain one whole episode."""

    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        self.video_recorders = [EpisodeVideoRecorder(recorder_cfg, self) for recorder_cfg in self.cfg.video_recorders]
