"""Delays sensor outputs by a random number of frames per env."""

from __future__ import annotations

import torch
from collections.abc import Sequence


class FrameDelayBuffer:
    """Per-env ring buffers which publish the frame captured ``lags[env]`` frames ago.

    A frame is counted per env and only when it is passed to :meth:`apply`, so envs can be updated at different times.
    The first frame after a reset fills the whole history, i.e. nothing from before the reset is published.

    Difference to :class:`isaaclab.utils.buffers.DelayBuffer`, which also has per-env lags and resets and fills the
    history with the first frame:

    - ``DelayBuffer`` has one write position for all envs: every ``compute`` appends a frame for each of them. Sensors
      only update the envs which are due, e.g. with ``update_period > 0`` after envs were reset at different times.
      The other envs would count frames they never captured, i.e. their lag would be too short. Here only the envs
      passed to :meth:`apply` advance. If all envs are always updated together, ``DelayBuffer`` is sufficient.
    - :meth:`apply` delays several outputs with the same lags and writes the result into the given buffers, while
      ``DelayBuffer`` delays one tensor and returns a copy.
    - New lags are drawn from ``lag_range`` on :meth:`reset`, while ``DelayBuffer`` takes them from ``set_time_lag``.
    """

    def __init__(self, num_envs: int, lag_range: tuple[int, int], device: str):
        low, high = lag_range
        if not (isinstance(low, int) and isinstance(high, int) and 0 <= low <= high):
            raise ValueError(f"lag_range must be integers with 0 <= low <= high, got {lag_range}.")
        self.lag_range = (low, high)
        self.lags = torch.zeros(num_envs, dtype=torch.long, device=device)
        """Lag of each env in frames. Drawn anew on reset; can be overwritten in place with values up to the upper
        limit of ``lag_range``."""
        self._num_frames = torch.zeros(num_envs, dtype=torch.long, device=device)
        self._history: dict[str, torch.Tensor] = {}
        self.reset()

    def reset(self, env_ids: Sequence[int] | None = None):
        """Draws new lags and clears the history of the given envs (all if None)."""
        index = slice(None) if env_ids is None else torch.as_tensor(env_ids, device=self.lags.device)
        low, high = self.lag_range
        self.lags[index] = torch.randint(low, high + 1, self.lags[index].shape, device=self.lags.device)
        self._num_frames[index] = 0

    def apply(self, buffers: dict[str, torch.Tensor], env_ids: torch.Tensor):
        """Stores the rows ``env_ids`` as their newest frame and overwrites them with the delayed frame.

        Args:
            buffers: Output tensors by name, first dimension = num_envs. Modified in place. Must contain the same names
                in every call.
            env_ids: Envs which captured a new frame.
        """
        size = self.lag_range[1] + 1
        env_ids = env_ids.to(self.lags.device)
        count = self._num_frames[env_ids]
        lags = self.lags[env_ids].clamp(0, size - 1)
        write = count % size
        read = (count - torch.minimum(lags, count)) % size
        for name, buffer in buffers.items():
            history = self._history.get(name)
            if history is None:
                history = self._history[name] = buffer.new_zeros((size, *buffer.shape))
            ids, w, r, first = (t.to(buffer.device) for t in (env_ids, write, read, count == 0))
            frame = buffer[ids]
            history[:, ids[first]] = frame[first].unsqueeze(0)
            history[w, ids] = frame
            buffer[ids] = history[r, ids]
        self._num_frames[env_ids] += 1
