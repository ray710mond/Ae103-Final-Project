"""Run the upstream simulation with MATLAB supplying the body torque."""

import importlib.util
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

PROJECT = Path(__file__).resolve().parent
BASELINE = PROJECT.parent / "simulation" / "attitude_control_reaction_wheels"
ENABLE_DESATURATION = True


def main():
    if not (BASELINE / "main.py").is_file():
        raise SystemExit("Initialize the simulation with git submodule update --init.")
    try:
        import matlab
        import matlab.engine
        import matplotlib
    except ImportError as exc:
        raise SystemExit("Install MATLAB Engine and the plotting dependencies. See README.md.") from exc

    sys.path.insert(0, str(BASELINE))
    if importlib.util.find_spec("tkinter") is None:
        # The original script requests TkAgg. The local Python has Qt instead.
        select_backend = matplotlib.use
        with patch.object(matplotlib, "use", lambda name: select_backend(
                "QtAgg" if name == "TkAgg" else name)):
            import main as simulation
    else:
        import main as simulation

    wheel_speeds = np.zeros(4)
    step = 0
    q = q_desired = None
    magnetic_torque = np.zeros(3)
    original_quat_mult = simulation.quat_mult
    original_wheel_update = simulation.update_reaction_wheels
    original_rk4 = simulation.rk4

    def integrate_with_magnetorquer(state, wheel_torque, *args):
        return original_rk4(state, wheel_torque + magnetic_torque, *args)

    def capture_attitudes(desired_conjugate, attitude):
        nonlocal q, q_desired
        q = attitude
        q_desired = simulation.quat_conj(desired_conjugate)
        return original_quat_mult(desired_conjugate, attitude)

    def capture_wheel_update(*args, **kwargs):
        nonlocal wheel_speeds
        wheel_speeds, wheel_torque = original_wheel_update(*args, **kwargs)
        return wheel_speeds, wheel_torque

    engine = matlab.engine.start_matlab()
    try:
        engine.addpath(str(PROJECT), "-begin", nargout=0)

        def matlab_controller(_error, omega, inertia, **_settings):
            nonlocal step, magnetic_torque
            dt = simulation.DT
            t = step * dt
            failure = simulation.T_FAILURE <= t <= simulation.T_FAILURE + simulation.FAILURE_DURATION
            inputs = (
                float(t),
                matlab.double(np.r_[q, omega].reshape(7, 1).tolist()),
                matlab.double(q_desired.reshape(4, 1).tolist()),
                matlab.double(wheel_speeds.reshape(4, 1).tolist()),
                matlab.logical([[bool(failure)], [False], [False], [False]]),
                matlab.double(inertia.tolist()),
                float(dt),
            )
            if ENABLE_DESATURATION:
                pointing_torque, _, _, applied_torque = engine.controller(
                    *inputs, matlab.double(magnetic_torque.reshape(3, 1).tolist()),
                    nargout=4,
                )
                magnetic_torque = np.asarray(applied_torque).reshape(3)
                torque = np.asarray(pointing_torque).reshape(3) - magnetic_torque
            else:
                torque = np.asarray(engine.controller(*inputs, nargout=1))
            if (torque.shape not in ((3,), (3, 1)) or not np.isrealobj(torque)
                    or not np.isfinite(torque).all()):
                raise ValueError(f"Expected three finite real body-torque values at t={t:.3f} s.")
            step += 1
            # The original plot also takes a rate reference. The maneuver
            # targets a fixed attitude, so its desired steady-state rate is zero.
            return torque.reshape(3), np.zeros(3)

        with patch.multiple(
            simulation,
            quat_mult=capture_attitudes,
            update_reaction_wheels=capture_wheel_update,
            rk4=integrate_with_magnetorquer,
            cascaded_attitude_controller=matlab_controller,
        ):
            simulation.main()
    finally:
        engine.quit()


if __name__ == "__main__":
    main()
