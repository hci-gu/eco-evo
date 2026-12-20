"""climate_reward.py with the policies blind to the shift: the water and every
Q10 rate are shifted as usual, the temperature INPUT shows today's sea.
Same arguments as climate_reward.py. At no shift it is the plain run."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import climate_reward as CR  # noqa: E402

name = "observations"
plain = getattr(CR.TensorEcosystem, name)


def blind(self, *args, climate_shift=None, **kw):
    blind.calls += 1
    return plain(self, *args, climate_shift=None, **kw)


blind.calls = 0
setattr(CR.TensorEcosystem, name, blind)
if __name__ == "__main__":
    CR.main()
    assert blind.calls, "the observation method was never called through the wrapper"
