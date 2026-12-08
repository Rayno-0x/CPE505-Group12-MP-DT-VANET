"""
MP-DT-VANET Mathematical Prototype & Relay Selection Simulator
Course: CPE 505 – Data Communication and Networks (Group 12)
Implements Equations (3) and (4) from Section 8.5 of the Group 12 Research Paper.
"""

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class VehicleNode:
    node_id: str
    position_x: float       # Longitudinal position along road (meters)
    velocity_v: float       # Velocity along road axis (m/s)
    dist_to_dest: float     # Remaining distance to destination (meters)
    link_quality_q: float   # Packet reception probability q_ij in [0, 1]
    channel_busy_c: float   # Channel Busy Ratio C_j in [0, 1]
    buffer_occ_b: float     # Buffer occupancy B_j in [0, 1]
    expected_delay: float   # Estimated forwarding delay (ms)
    authenticated: bool = True


def residual_link_lifetime(sender: VehicleNode, candidate: VehicleNode, comm_range: float = 300.0, horizon: float = 30.0) -> float:
    """
    Equation (4): Signed 1D residual link lifetime T_ij.
    x = x_j - x_i (signed separation), dv = v_j - v_i (signed relative velocity).
    """
    x = candidate.position_x - sender.position_x
    dv = candidate.velocity_v - sender.velocity_v

    if abs(x) > comm_range:
        return 0.0
    if abs(dv) < 1e-6:
        return horizon

    t_ij = (comm_range * abs(dv) - x * dv) / (dv ** 2)
    return max(0.0, min(t_ij, horizon))


def compute_forwarding_cost(
    sender: VehicleNode,
    candidate: VehicleNode,
    remaining_ttl_ms: float,
    weights=(0.20, 0.35, 0.15, 0.20, 0.10),
    comm_range: float = 300.0,
    horizon: float = 30.0,
) -> Optional[dict]:
    """
    Equation (3): J_ij = alpha*D_ij + beta*(1 - L_ij) + gamma*C_j + delta*G_ij + epsilon*B_j
    Returns None if candidate fails feasibility constraints (progress, deadline, auth, or link life).
    """
    alpha, beta, gamma, delta, epsilon = weights

    # Feasibility checks (Section 8.5)
    if not candidate.authenticated:
        return None
    if candidate.dist_to_dest >= sender.dist_to_dest:  # Must make geographic progress (G_ij < 1)
        return None
    if candidate.expected_delay > remaining_ttl_ms:     # Must deliver within remaining lifetime tau
        return None

    t_ij = residual_link_lifetime(sender, candidate, comm_range, horizon)
    if t_ij * 1000.0 <= candidate.expected_delay:        # Link must outlast transmission time
        return None

    # Normalized terms in [0, 1]
    d_ij = min(1.0, candidate.expected_delay / remaining_ttl_ms)
    l_ij = candidate.link_quality_q * (min(t_ij, horizon) / horizon)
    g_ij = candidate.dist_to_dest / sender.dist_to_dest

    cost = (
        alpha * d_ij
        + beta * (1.0 - l_ij)
        + gamma * candidate.channel_busy_c
        + delta * g_ij
        + epsilon * candidate.buffer_occ_b
    )

    return {
        "relay": candidate.node_id,
        "J_ij": round(cost, 4),
        "T_ij_sec": round(t_ij, 2),
        "L_ij": round(l_ij, 3),
        "G_ij": round(g_ij, 3),
    }


def select_best_relay(sender: VehicleNode, neighbors: List[VehicleNode], msg_class: str, remaining_ttl_ms: float):
    """
    Implements MP-DT-VANET Stage 4-6 routing logic across Classes S, M, and N.
    """
    if msg_class == "S":
        return {"mode": "5A: Direct PC5 / 802.11p Broadcast (Slotted-Persistence Suppression)", "selected": "ALL_NEIGHBORS"}

    evaluated = []
    for nbr in neighbors:
        res = compute_forwarding_cost(sender, nbr, remaining_ttl_ms)
        if res is not None:
            evaluated.append(res)

    if not evaluated:
        return {
            "mode": "5B: Disconnected Mode (Store-Carry-Forward until contact or TTL expiry)",
            "selected": None,
            "candidates": [],
        }

    evaluated.sort(key=lambda item: item["J_ij"])
    return {
        "mode": "5A: Connected-Path Minimum-Cost Relay",
        "selected": evaluated[0]["relay"],
        "candidates": evaluated,
    }


if __name__ == "__main__":
    # Reproduce Worked Numerical Example from Section 8.5 + Highway Scenario
    ego = VehicleNode("Ego_Vehicle_i", position_x=0.0, velocity_v=25.0, dist_to_dest=1000.0,
                      link_quality_q=1.0, channel_busy_c=0.3, buffer_occ_b=0.1, expected_delay=0.0)

    # Candidate A: Moderate progress (600m left), high stability (moving same direction, high q_ij)
    cand_a = VehicleNode("Candidate_A", position_x=100.0, velocity_v=25.0, dist_to_dest=600.0,
                         link_quality_q=0.80, channel_busy_c=0.40, buffer_occ_b=0.20, expected_delay=30.0)

    # Candidate B: Closer to destination (400m left), but fast-separating / unstable link
    cand_b = VehicleNode("Candidate_B", position_x=220.0, velocity_v=35.0, dist_to_dest=400.0,
                         link_quality_q=0.75, channel_busy_c=0.40, buffer_occ_b=0.20, expected_delay=20.0)

    result = select_best_relay(ego, [cand_a, cand_b], msg_class="M", remaining_ttl_ms=100.0)
    print("=== MP-DT-VANET Class M Relay Selection Output ===")
    print(f"Operating Mode : {result['mode']}")
    print(f"Selected Relay : {result['selected']}")
    for row in result["candidates"]:
        print("  ->", row)