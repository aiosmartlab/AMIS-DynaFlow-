import numpy as np

from amis_dynaflow.utils import config


def compute_extrinsic_reward(
    waiting_times: np.ndarray,
    throughput_times: np.ndarray,
    wait_weight: float = None,
    throughput_weight: float = None,
) -> float:
    """Compute extrinsic reward penalizing operational inefficiency.

    Args:
        waiting_times: Array of patient waiting times at current step.
        throughput_times: Array of total time-in-system values.
        wait_weight: Weight for waiting time penalty.
        throughput_weight: Weight for throughput penalty.

    Returns:
        Scalar extrinsic reward (negative = worse).
    """
    w1 = wait_weight if wait_weight is not None else config.REWARD_WAIT_WEIGHT
    w2 = throughput_weight if throughput_weight is not None else config.REWARD_THROUGHPUT_WEIGHT

    mean_wait = np.mean(waiting_times) if len(waiting_times) > 0 else 0.0
    mean_throughput = np.mean(throughput_times) if len(throughput_times) > 0 else 0.0

    return -(w1 * mean_wait + w2 * mean_throughput)


def compute_intrinsic_reward(
    workloads: np.ndarray,
) -> float:
    """Compute intrinsic reward promoting workload equity.

    Penalizes variance of workload distribution across agents/resources.

    Args:
        workloads: Array of shape (num_agents,) with current workload levels.

    Returns:
        Scalar intrinsic reward (negative variance).
    """
    if len(workloads) < 2:
        return 0.0
    return -float(np.var(workloads))


def compute_reward(
    waiting_times: np.ndarray,
    throughput_times: np.ndarray,
    workloads: np.ndarray,
    beta: float = None,
    wait_weight: float = None,
    throughput_weight: float = None,
) -> dict:
    """Compute combined reward: r = r_extrinsic + β * r_intrinsic.

    Args:
        waiting_times: Patient waiting times at current step.
        throughput_times: Total time-in-system values.
        workloads: Workload levels per agent/resource.
        beta: Intrinsic reward weight (default: 0.3).
        wait_weight: Extrinsic wait penalty weight.
        throughput_weight: Extrinsic throughput penalty weight.

    Returns:
        Dict with keys: total, extrinsic, intrinsic, beta.
    """
    beta = beta if beta is not None else config.REWARD_BETA

    r_ext = compute_extrinsic_reward(
        waiting_times, throughput_times, wait_weight, throughput_weight
    )
    r_int = compute_intrinsic_reward(workloads)
    r_total = r_ext + beta * r_int

    return {
        "total": float(r_total),
        "extrinsic": float(r_ext),
        "intrinsic": float(r_int),
        "beta": float(beta),
    }


def compute_gini_coefficient(workloads: np.ndarray) -> float:
    """Compute Gini coefficient of workload distribution.

    Used for evaluation (Table 9: Staff Gini metric).

    Args:
        workloads: Array of workload values per agent.

    Returns:
        Gini coefficient in [0, 1]. 0 = perfect equality.
    """
    if len(workloads) < 2:
        return 0.0
    sorted_w = np.sort(workloads)
    n = len(sorted_w)
    cumulative = np.cumsum(sorted_w)
    gini = (2.0 * np.sum((np.arange(1, n + 1) * sorted_w))) / (n * np.sum(sorted_w)) - (n + 1) / n
    return float(max(0.0, gini))
