"""inference.py with the temperature OBSERVATION held at OBS_SHIFT (env var),
whatever --temperature-shift does to the physics. Scratch tool."""
import os, sys, runpy
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
sys.path.insert(0, REPO)
from lib.environments.ecosystem_env import interactions as I
OBS = float(os.environ["OBS_SHIFT"])
_orig = I._build_temperature_observation
def _patched(env):
    had = hasattr(env, "temperature_shift"); old = getattr(env, "temperature_shift", None)
    env.temperature_shift = OBS
    try:
        _orig(env)
    finally:
        if had: env.temperature_shift = old
        else: del env.temperature_shift
I._build_temperature_observation = _patched
sys.argv = ["inference.py"] + sys.argv[1:]
runpy.run_path(os.path.join(REPO, "inference.py"), run_name="__main__")
