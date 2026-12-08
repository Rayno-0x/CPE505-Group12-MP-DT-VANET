"""
MATLAB-Style Analytical Plot for MP-DT-VANET (Equation 4)
Generates a 300-DPI figure comparing Residual Link Lifetime (T_ij) vs.
Relative Velocity (|dv|) for separating vs. approaching vehicle pairs.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

# Configure clean MATLAB-like academic styling
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.linewidth": 1.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
})


def residual_link_lifetime(x_sep: np.ndarray, dv: np.ndarray, R: float = 300.0, T_h: float = 30.0) -> np.ndarray:
    """
    Equation (4): T_ij = min(T_h, (R * |dv| - x * dv) / (dv^2))
    x_sep: signed separation (x_j - x_i) in meters
    dv   : signed relative velocity (v_j - v_i) in m/s
    """
    dv_safe = np.where(np.abs(dv) < 1e-6, 1e-6, dv)
    t_ij = (R * np.abs(dv_safe) - x_sep * dv_safe) / (dv_safe ** 2)
    return np.clip(t_ij, 0.0, T_h)


def main():
    R = 300.0       # Communication range (m)
    T_h = 30.0      # Prediction horizon cap (s)
    x_fixed = 100.0 # Fixed separation from Section 8.5 worked example (m)

    dv_mag = np.linspace(2.0, 60.0, 400)  # |dv| from 2 m/s to 60 m/s (~216 km/h)

    # Separating pair: x > 0 and dv > 0
    t_separating = residual_link_lifetime(x_fixed, +dv_mag, R=R, T_h=T_h)
    # Approaching pair: x > 0 and dv < 0
    t_approaching = residual_link_lifetime(x_fixed, -dv_mag, R=R, T_h=T_h)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=300)

    # --- Panel (a): T_ij vs Relative Speed |dv| at x = 100 m ---
    ax1.plot(dv_mag, t_approaching, color="#00529B", linewidth=2.2, linestyle="-",
             label="Approaching Pair ($x = +100\\,\\mathrm{m},\\ \\Delta v < 0$)")
    ax1.plot(dv_mag, t_separating, color="#D95319", linewidth=2.2, linestyle="--",
             label="Separating Pair ($x = +100\\,\\mathrm{m},\\ \\Delta v > 0$)")

    # Highlight Section 8.5 Worked Example points (|dv| = 20 m/s -> 20 s vs 10 s)
    ax1.scatter([20.0, 20.0], [20.0, 10.0], color="#111111", zorder=5, s=45)
    ax1.annotate("$(20\\,\\mathrm{m/s},\\ 20.0\\,\\mathrm{s})$", xy=(20.0, 20.0),
                 xytext=(24.5, 22.0), fontsize=9.5,
                 arrowprops=dict(arrowstyle="->", color="#333333", lw=0.9))
    ax1.annotate("$(20\\,\\mathrm{m/s},\\ 10.0\\,\\mathrm{s})$", xy=(20.0, 10.0),
                 xytext=(26.0, 9.5), fontsize=9.5,
                 arrowprops=dict(arrowstyle="->", color="#333333", lw=0.9))

    ax1.set_title("(a) Residual Link Lifetime vs. Relative Speed", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xlabel("Relative Speed $|\\Delta v|$ (m/s)", fontsize=10.5)
    ax1.set_ylabel("Residual Link Lifetime $T_{ij}$ (s)", fontsize=10.5)
    ax1.set_xlim(0, 60)
    ax1.set_ylim(0, 32)
    ax1.grid(True, linestyle=":", alpha=0.6, color="#888888")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=9)

    # --- Panel (b): Effect of Initial Separation x on T_ij (Separating Traffic) ---
    for x_val, col, ls in [(50.0, "#2E7D32", "-"), (150.0, "#1565C0", "--"), (250.0, "#C62828", "-.")]:
        t_curve = residual_link_lifetime(x_val, +dv_mag, R=R, T_h=T_h)
        ax2.plot(dv_mag, t_curve, color=col, linewidth=2.0, linestyle=ls,
                 label=f"Separation $x = {int(x_val)}\\,\\mathrm{{m}}$ (Remaining: ${int(R - x_val)}\\,\\mathrm{{m}}$)")

    ax2.set_title("(b) Edge-of-Range Penalty for Separating Relays", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_xlabel("Separating Relative Speed $\\Delta v$ (m/s)", fontsize=10.5)
    ax2.set_ylabel("Residual Link Lifetime $T_{ij}$ (s)", fontsize=10.5)
    ax2.set_xlim(0, 60)
    ax2.set_ylim(0, 32)
    ax2.grid(True, linestyle=":", alpha=0.6, color="#888888")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=9)

    plt.tight_layout(pad=1.8)

    os.makedirs("diagrams", exist_ok=True)
    out_path = os.path.join("diagrams", "fig_link_lifetime_analysis.png")
    plt.savefig(out_path, dpi=300)
    print(f"Saved MATLAB-style analytical plot to: {out_path}")


if __name__ == "__main__":
    main()