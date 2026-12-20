"""inference.py (headless gpu) recording placement, actions and diets.
OBS_SHIFT (optional) holds the temperature observation at that shift.
PLACE_OUT = output npz. Scratch tool."""
import os, sys, runpy
import numpy as np, torch
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
sys.path.insert(0, REPO)
from lib.environments.ecosystem_env import interactions as I
import lib.gpu.inference as GI
if "OBS_SHIFT" in os.environ:
    OBS = float(os.environ["OBS_SHIFT"])
    GROUPS = [g for g in os.environ.get("OBS_GROUPS", "").split(",") if g]
    _orig = I._build_temperature_observation
    def _build_at(env, shift):
        had = hasattr(env, "temperature_shift"); old = getattr(env, "temperature_shift", None)
        env.temperature_shift = shift
        try: _orig(env)
        finally:
            if had: env.temperature_shift = old
            else: del env.temperature_shift
        return env.temperature_obs_table
    def _patched(env):
        true = float(getattr(env, "temperature_shift", 0.0) or 0.0)
        a = _build_at(env, OBS)
        if not GROUPS or a is None:
            return
        a = a.copy(); b = _build_at(env, true).copy()
        for g in GROUPS:
            i = list(env.dm_ids).index(g); b[:, i] = a[:, i]
        env.temperature_obs_table = b
    I._build_temperature_observation = _patched
OUT = os.environ["PLACE_OUT"]
CHUNK = 10
def run_place(env, policies, obs_mean, obs_var, n_ticks, verbose=True, progress_ticks=(), device="auto", execution=None):
    model, runner = GI.build_runner(env, policies, obs_mean, obs_var, n_ticks, device=device,
                                    execution=execution, diagnostics=True)
    ids = list(model.ids); dms = list(model.dm_ids)
    # cell-order check against the CPU env
    b0 = runner.biomass[0].cpu().numpy()
    for fid in dms:
        a = np.asarray(env.fgs[fid].biomass, dtype=np.float64).reshape(-1)
        assert np.allclose(b0[ids.index(fid)].reshape(-1), a, rtol=1e-3, atol=1e-3), fid
    maps, acts, diets, ticks = [], [], [], []
    done = 0
    while done < n_ticks:
        k = min(CHUNK, n_ticks - done)
        runner.run(k); done += k
        maps.append(runner.biomass[0].float().cpu().numpy().reshape(len(ids), -1).astype(np.float32))
        acts.append(runner.action_sum[0].double().cpu().numpy().copy())
        diets.append(runner.diet_book[0].double().cpu().numpy().copy())
        ticks.append(done)
    act_ticks = runner.active_ticks[0].cpu().numpy()
    np.savez_compressed(OUT, maps=np.stack(maps), acts=np.stack(acts), diets=np.stack(diets),
                        ticks=np.array(ticks), ids=np.array(ids), dm_ids=np.array(dms),
                        dm_ids_env=np.array(list(env.dm_ids)), active=act_ticks)
    totals = runner.biomass_history[:done, 0].cpu().numpy()
    col = {fid: ids.index(fid) for fid in env.fgs}
    runner.close()
    return {fid: [float(v) for v in totals[:, col[fid]]] for fid in env.fgs}
GI.run_gpu_inference = run_place
sys.argv = ["inference.py"] + sys.argv[1:]
runpy.run_path(os.path.join(REPO, "inference.py"), run_name="__main__")
