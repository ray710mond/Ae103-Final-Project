"""Compare the baseline and LQG on the same headless spacecraft plant."""

import sys

import matlab
import matlab.engine
import numpy as np

if __package__:
    from .run_sim import BASELINE, PROJECT
else:
    from run_sim import BASELINE, PROJECT

sys.path.insert(0, str(BASELINE))
import config as cfg
from controller import cascaded_attitude_controller
from dynamics import rk4
from math_functions import euler_to_quat, quat_conj, quat_mult, quat_norm
from reaction_wheels import addAlignmentErrors, update_reaction_wheels

FIGURE_DIRECTORY = PROJECT.parent.parent / "Report" / "figures"


def column(values):
    return matlab.double(np.asarray(values).reshape(-1, 1).tolist())


def pointing_error(q, reference):
    error = quat_mult(quat_conj(reference), q)
    return np.rad2deg(2 * np.arctan2(np.linalg.norm(error[1:]), abs(error[0])))


def simulate(engine, plant_axes, failure_enabled, use_cascade=False, *,
             desaturation=False, momentum_test=False, history=None, diagnostics=False):
    axes = cfg.RW_AXES.T
    allocator = np.linalg.pinv(axes)
    identity = np.array([1., 0., 0., 0.])
    target = euler_to_quat(cfg.ROLL_DESIRED, cfg.PITCH_DESIRED, cfg.YAW_DESIRED)
    state = np.r_[identity, np.zeros(3)]
    wheels = np.zeros(4)
    duration, command_time = cfg.T_TOTAL, cfg.T_COMMAND
    if momentum_test:
        wheels = allocator @ np.array([0., 30., 0.])
        target = identity
        duration, command_time = 120.0, 0.0
    initial_momentum = cfg.J_RW * np.linalg.norm(axes @ wheels)
    magnetic_torque = np.zeros(3)
    errors, estimation_errors, times = [], [], []
    momentum = [initial_momentum]
    response, sensor_errors = [], []
    for step in range(int(duration / cfg.DT)):
        t = step * cfg.DT
        desired = target if t >= command_time else identity
        failed = failure_enabled and cfg.T_FAILURE <= t <= cfg.T_FAILURE + cfg.FAILURE_DURATION
        feedback = state
        if engine is not None:
            inputs = (
                float(t), column(state), column(desired), column(wheels),
                matlab.logical([[bool(failed)], [False], [False], [False]]),
                matlab.double(cfg.I.tolist()), float(cfg.DT),
            )
            if diagnostics:
                torque, design, estimate, _, trace = engine.controller(*inputs, nargout=5)
                trace = np.asarray(trace)
                sensor_errors.append(trace[:, 1:] - trace[:, :1])
                if step == 0:
                    history["design"] = design
            elif desaturation:
                torque, _, estimate, magnetic = engine.controller(
                    *inputs, column(magnetic_torque), nargout=4
                )
                magnetic_torque = np.asarray(magnetic).ravel()
            else:
                torque, _, estimate = engine.controller(*inputs, nargout=3)
            feedback = np.asarray(estimate).ravel()
            estimation_errors.append(pointing_error(feedback[:4], state[:4]))
        if engine is None or use_cascade:
            error = quat_mult(quat_conj(desired), feedback[:4])
            if error[0] < 0:
                error = -error
            torque, _ = cascaded_attitude_controller(
                error[1:], feedback[4:], cfg.I, Ts=cfg.T_SETTLE, zeta=cfg.ZETA, omega_max=2.0
            )
        wheel_request = np.asarray(torque).ravel() - magnetic_torque
        wheel_command = np.clip(allocator @ wheel_request, -cfg.TAU_MAX, cfg.TAU_MAX)
        wheels, actual = update_reaction_wheels(
            wheels, wheel_command, cfg.J_RW, cfg.W_RW_MAX, cfg.DT, failed
        )
        state = rk4(state, plant_axes @ actual + magnetic_torque, cfg.DT, cfg.I_INV, cfg.I)
        state[:4] = quat_norm(state[:4])
        if history is not None and momentum_test:
            momentum.append(cfg.J_RW * np.linalg.norm(axes @ wheels))
        if t >= command_time:
            errors.append(pointing_error(state[:4], target))
            times.append(t + cfg.DT - command_time)
            if history is not None and not momentum_test:
                response.append(np.rad2deg(np.linalg.norm(state[4:])))

    if history is not None:
        history.update(time=np.asarray(times), pointing=np.asarray(errors),
                       momentum=np.asarray(momentum))
        if response:
            history["body_rate"] = np.asarray(response)
        if sensor_errors:
            history["sensor_errors"] = np.asarray(sensor_errors)
    if momentum_test:
        final_momentum = cfg.J_RW * np.linalg.norm(axes @ wheels)
        return initial_momentum, final_momentum, np.sqrt(np.mean(np.square(errors)))

    outside = np.flatnonzero(np.asarray(errors) > 2.0)
    first_settled = outside[-1] + 1 if outside.size else 0
    settling = times[first_settled] if first_settled < len(times) else np.inf
    estimator_rms = np.sqrt(np.mean(np.square(estimation_errors))) if estimation_errors else None
    return np.sqrt(np.mean(np.square(errors))), errors[-1], settling, estimator_rms


def print_result(label, results):
    rms, final, settling, estimate = results
    settled = f"{settling:.2f} s" if np.isfinite(settling) else "not reached"
    estimation = f", estimate RMS {estimate:.2f} deg" if estimate is not None else ""
    print(f"{label}: pointing RMS {rms:.2f} deg, final {final:.2f} deg, "
          f"2-deg settling {settled}{estimation}")


def plot_results(destination, slew_histories, hold_histories):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination.mkdir(parents=True, exist_ok=True)
    colors = {"Cascade": "#9a431e", "LQR": "#176a87",
              "Disabled": "#9a431e", "Enabled": "#176a87"}
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8), sharey=True, layout="constrained")
    for ax, failed in zip(axes, (False, True)):
        if failed:
            ax.axvspan(cfg.T_FAILURE - cfg.T_COMMAND,
                       cfg.T_FAILURE + cfg.FAILURE_DURATION - cfg.T_COMMAND,
                       color="0.92", label="Wheel 1 outage")
        for name in ("Cascade", "LQR"):
            runs = slew_histories[failed, name]
            errors = np.maximum(np.asarray([run["pointing"] for run in runs]), 1e-3)
            t = runs[0]["time"]
            ax.plot(t, np.median(errors, axis=0), color=colors[name], label=name)
            ax.fill_between(t, errors.min(axis=0), errors.max(axis=0),
                            color=colors[name], alpha=0.18, linewidth=0)
        ax.axhline(2, color="0.4", linestyle="--", linewidth=0.8, label="2° band")
        ax.set(yscale="log", ylim=(0.025, 120), xlabel="Time after command (s)",
               title="Wheel 1 outage" if failed else "All wheels available")
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Principal pointing error (deg)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(destination / "slew_comparison.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 2.4), layout="constrained")
    for name, history in hold_histories.items():
        t = np.r_[0, history["time"]]
        ax.plot(t, 1e3 * history["momentum"], label=name, color=colors[name])
    ax.set(xlabel="Time (s)", ylabel="Wheel momentum (mN m s)", ylim=(0, 0.9))
    ax.grid(alpha=0.25)
    ax.legend(title="Unloading", frameon=False)
    fig.savefig(destination / "momentum_unloading.png", dpi=300)
    plt.close(fig)

    plot_time_response(plt, destination, slew_histories)
    reference_run = slew_histories[True, "LQR"][0]
    plot_poles(plt, destination, reference_run["design"])
    plot_sensor_noise(plt, destination, reference_run["sensor_errors"])


def plot_time_response(plt, destination, histories):
    fig, axes = plt.subplots(2, 2, figsize=(8, 4.5), sharex=True, sharey="row",
                             layout="constrained")
    for col, failed in enumerate((False, True)):
        axes[0, col].set_title("Wheel 1 outage" if failed else "All wheels available")
        for row, channel in enumerate(("pointing", "body_rate")):
            ax = axes[row, col]
            if failed:
                ax.axvspan(cfg.T_FAILURE - cfg.T_COMMAND,
                           cfg.T_FAILURE + cfg.FAILURE_DURATION + cfg.DT - cfg.T_COMMAND,
                           color="0.92")
            for name, label, color in (
                ("Original", "Original cascade (true state)", "#9a431e"),
                ("LQR", "LQG (seed 1)", "#176a87"),
            ):
                run = histories[failed, name][0]
                ax.plot(run["time"], run[channel], label=label, color=color)
            ax.grid(alpha=0.25)
        axes[1, col].set_xlabel("Time after command (s)")
    axes[0, 0].set_ylabel("Pointing error (deg)")
    axes[1, 0].set_ylabel("Body rate norm (deg/s)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.savefig(destination / "time_response.png", dpi=300)
    plt.close(fig)


def plot_poles(plt, destination, design):
    open_poles = np.asarray(design["openLoopPoles"]).ravel()
    closed_poles = np.asarray(design["closedLoopPoles"]).ravel()
    omega_n = 4 / (cfg.ZETA * cfg.T_SETTLE)
    cascade_gain = 5 * omega_n * np.hstack((omega_n * cfg.I, cfg.I))
    cascade_poles = np.linalg.eigvals(
        np.asarray(design["A"]) - np.asarray(design["B"]) @ cascade_gain
    )
    print(f"Nominal cascade poles: {np.unique(np.round(cascade_poles, 5))}")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), layout="constrained")
    angle = np.linspace(0, 2 * np.pi, 500)
    for ax in axes:
        ax.plot(np.cos(angle), np.sin(angle), "--", color="0.5", label="Unit circle")
        ax.scatter(open_poles.real, open_poles.imag, marker="x", s=55,
                   color="#9a431e", label="Open loop")
        ax.scatter(cascade_poles.real, cascade_poles.imag, marker="+", s=65,
                   color="#557341", label="Cascade closed loop")
        ax.scatter(closed_poles.real, closed_poles.imag, facecolors="none", s=65,
                   edgecolors="#176a87", label="LQR closed loop")
        ax.set(xlabel="Real part", ylabel="Imaginary part", aspect="equal")
        ax.grid(alpha=0.25)
    axes[0].set(xlim=(-1.12, 1.12), ylim=(-1.12, 1.12), title="Discrete z-plane")
    axes[0].legend(loc="lower left", frameon=False, fontsize=8)
    axes[1].set(xlim=(0.55, 1.05), ylim=(-0.25, 0.25), title="Pole multiplicity (zoom)")
    axes[1].annotate("×6", (open_poles[0].real, 0), xytext=(-23, 10),
                     textcoords="offset points")
    for pole in np.unique(np.round(closed_poles, 5)):
        axes[1].annotate("×3", (pole.real, pole.imag), xytext=(-25, 6),
                         textcoords="offset points")
    for pole in np.unique(np.round(cascade_poles, 5)):
        axes[1].annotate("×3", (pole.real, pole.imag), xytext=(-11, -17),
                         textcoords="offset points")
    fig.savefig(destination / "lqr_poles.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 3.4), layout="constrained")
    ax.axvspan(-5.4, 0, color="#edf4ee", label="Stable half-plane")
    ax.axvline(0, color="0.45", linestyle="--", linewidth=1)
    for poles, label, marker, color in (
        (open_poles, "Open loop", "x", "#9a431e"),
        (cascade_poles, "Cascade closed loop", "+", "#557341"),
        (closed_poles, "LQR closed loop", "o", "#176a87"),
    ):
        equivalent = np.log(poles.astype(complex)) / cfg.DT
        locations, counts = np.unique(np.round(equivalent, 5), return_counts=True)
        ax.scatter(locations.real, locations.imag, marker=marker, color=color,
                   s=60, label=label)
        for pole, count in zip(locations, counts):
            offset = (-21, 9) if label == "Open loop" else (6, 6)
            ax.annotate(f"×{count}", (pole.real, pole.imag),
                        xytext=offset, textcoords="offset points")
    ax.set(xlim=(-5.4, 0.6), ylim=(-2.25, 2.25), aspect="equal",
           xlabel="Real part (1/s)", ylabel="Imaginary part (rad/s)",
           title="Equivalent continuous-time poles")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.savefig(destination / "lqr_poles_continuous.png", dpi=300)
    plt.close(fig)


def plot_sensor_noise(plt, destination, errors):
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 5.2), sharex=True, layout="constrained")
    t = np.arange(len(errors)) * cfg.DT
    for ax, start, scale, name, unit in zip(
        axes, (0, 3, 6), (1000, 1000, 180 / np.pi),
        ("Sun sensor", "Magnetometer", "Rate gyro"), ("1e-3", "1e-3", "deg/s"),
    ):
        channel = scale * errors[:, start:start + 3, :]
        rms = np.sqrt(np.mean(channel**2, axis=(0, 1)))
        print(f"{name} per-axis error RMS ({unit}): raw {rms[0]:.3f}, KF {rms[1]:.3f}")
        for index, label, color in (
            (0, "Raw − truth", "#9a431e"), (1, "KF − truth", "#176a87"),
        ):
            ax.plot(t, np.linalg.norm(channel[:, :, index], axis=1),
                    label=label, color=color, linewidth=1)
        ax.set(title=name, ylabel=f"Error norm ({unit})")
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    axes[-1].set_xlabel("Simulation time (s)")
    fig.savefig(destination / "kalman_sensor_noise.png", dpi=300)
    plt.close(fig)


def main():
    plant_axes = addAlignmentErrors(cfg.RW_AXES).T
    engine = matlab.engine.start_matlab()
    try:
        engine.addpath(str(PROJECT), "-begin", nargout=0)
        hold_histories, slew_histories = {}, {}
        for enabled in (False, True):
            engine.rng(1.0, "twister", nargout=0)
            history = {}
            initial, final, rms = simulate(
                engine, plant_axes, False, desaturation=enabled, momentum_test=True,
                history=history,
            )
            label = "Enabled" if enabled else "Disabled"
            hold_histories[label] = history
            print(f"{label}: wheel momentum {initial:.3e} -> {final:.3e} N*m*s, "
                  f"pointing RMS {rms:.3f} deg")
        for failed in (False, True):
            print("\nWheel 1 outage" if failed else "\nAll wheels available")
            original = {}
            print_result("Cascade (true state)", simulate(None, plant_axes, failed,
                                                        history=original))
            slew_histories[failed, "Original"] = [original]
            for name in ("Cascade", "LQR"):
                slew_histories[failed, name] = []
            for seed in (1, 2, 3):
                for name in ("LQR", "Cascade"):
                    engine.rng(float(seed), "twister", nargout=0)
                    history = {}
                    results = simulate(engine, plant_axes, failed,
                                       use_cascade=name == "Cascade", history=history,
                                       diagnostics=failed and name == "LQR" and seed == 1)
                    print_result(f"{name}/KF (seed {seed})", results)
                    slew_histories[failed, name].append(history)
        plot_results(FIGURE_DIRECTORY, slew_histories, hold_histories)
    finally:
        engine.quit()


if __name__ == "__main__":
    main()
