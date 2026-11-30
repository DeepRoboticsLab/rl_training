# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass


@configclass
class MultiRewardCfg:
    """Marker base class for grouped reward configurations."""


@configclass
class DummyRewardCfg:
    """Empty reward configuration used while base managers are constructed."""
