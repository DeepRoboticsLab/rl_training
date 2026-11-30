# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from collections.abc import Sequence

import torch
from isaaclab.utils.buffers import CircularBuffer


class AsyncCircularBuffer(CircularBuffer):
    """Circular buffer with independent append/reset state for every environment."""

    def __init__(self, max_len: int, batch_size: int, device: str):
        super().__init__(max_len, batch_size, device)

    @property
    def buffer(self) -> torch.Tensor:
        if torch.any(self._num_pushes == 0):
            raise RuntimeError("Attempting to access an uninitialized buffer.")
        return self.get_by_batch_ids()

    def get_by_batch_ids(self, batch_ids: Sequence[int] | torch.Tensor | None = None) -> torch.Tensor:
        if self._buffer is None:
            raise RuntimeError("Attempting to access an empty buffer.")
        all_indices = batch_ids is None
        ids = self._ALL_INDICES if all_indices else torch.as_tensor(batch_ids, device=self._device)
        shifts = self.max_length - self._pointer - 1
        selected_shifts = shifts if all_indices else shifts[ids]
        selected = self._buffer.clone() if all_indices else self._buffer[:, ids].clone()
        batch_size = self._batch_size if all_indices else ids.numel()
        steps = torch.arange(self.max_length, device=self._device)
        index = (steps[:, None] - selected_shifts[None, :]) % self.max_length
        extra_shape = selected.shape[2:]
        index = index.long().view(self.max_length, batch_size, *([1] * len(extra_shape)))
        index = index.expand(self.max_length, batch_size, *extra_shape)
        return torch.gather(selected, 0, index).transpose(0, 1)

    def append(self, data: torch.Tensor, batch_ids: Sequence[int] | torch.Tensor | None = None):
        if batch_ids is None:
            return super().append(data)
        ids = torch.as_tensor(batch_ids, dtype=torch.long, device=self._device)
        if data.shape[0] != ids.numel():
            raise ValueError(f"Data batch {data.shape[0]} does not match {ids.numel()} environment IDs.")
        data = data.to(self._device)
        if self._buffer is None:
            self._pointer = -torch.ones(self._batch_size, dtype=torch.int, device=self._device)
            self._buffer = torch.empty(
                (self.max_length, self._batch_size, *data.shape[1:]), device=self._device, dtype=data.dtype
            )
        self._pointer[ids] = (self._pointer[ids] + 1) % self.max_length
        self._buffer[self._pointer[ids], ids] = data
        first = self._num_pushes[ids] == 0
        if torch.any(first):
            self._buffer[:, ids[first]] = data[first]
        self._num_pushes[ids] += 1

    def __getitem__(self, key=None, batch_ids=None) -> torch.Tensor:
        if batch_ids is None:
            return super().__getitem__(key)
        ids = torch.as_tensor(batch_ids, dtype=torch.long, device=self._device)
        if key is None:
            return self.get_by_batch_ids(ids)
        if ids.numel() != key.shape[0]:
            raise ValueError("Batch IDs and keys must have the same length.")
        if self._buffer is None or torch.any(self._num_pushes[ids] == 0):
            raise RuntimeError("Attempting to retrieve data from an empty buffer.")
        valid = torch.minimum(key, self._num_pushes[ids] - 1)
        return self._buffer[(self._pointer[ids] - valid) % self.max_length, ids]
