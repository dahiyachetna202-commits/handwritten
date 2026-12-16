"""Two runs with the same SeedSchedule produce identical predictions."""
import numpy as np
import torch

from hwssdcl.utils.seeding import SeedSchedule, apply


def _one_shot(schedule):
    apply(schedule)
    a = np.random.random(5)
    b = torch.randn(5).numpy()
    return a, b


def test_same_schedule_same_sequence():
    s = SeedSchedule(repeat=3, outer_fold=1, config=7)
    a1, b1 = _one_shot(s)
    a2, b2 = _one_shot(s)
    assert np.allclose(a1, a2)
    assert np.allclose(b1, b2)


def test_different_schedule_different_sequence():
    a1, _ = _one_shot(SeedSchedule(repeat=0, outer_fold=0, config=0))
    a2, _ = _one_shot(SeedSchedule(repeat=1, outer_fold=0, config=0))
    assert not np.allclose(a1, a2)
