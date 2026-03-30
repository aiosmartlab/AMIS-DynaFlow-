import numpy as np
from typing import List, Tuple


class NSGA2Selection:
    """NSGA-II non-dominated sorting and crowding distance selection."""

    @staticmethod
    def dominates(obj_a: np.ndarray, obj_b: np.ndarray) -> bool:
        """Check if solution a dominates solution b (all objectives minimized).

        a dominates b iff a_i <= b_i for all i AND a_j < b_j for at least one j.
        """
        return bool(
            np.all(obj_a <= obj_b) and np.any(obj_a < obj_b)
        )

    @staticmethod
    def fast_non_dominated_sort(
        objectives: np.ndarray,
    ) -> List[List[int]]:
        """NSGA-II fast non-dominated sorting.

        Args:
            objectives: Array of shape (N, M) where N is population size
                        and M is number of objectives. All minimized.

        Returns:
            List of fronts, where each front is a list of solution indices.
            fronts[0] is the Pareto-optimal front.
        """
        n = objectives.shape[0]
        domination_count = np.zeros(n, dtype=int)
        dominated_set = [[] for _ in range(n)]
        ranks = np.full(n, -1, dtype=int)
        fronts = []

        # Compute domination relationships
        for p in range(n):
            for q in range(p + 1, n):
                if NSGA2Selection.dominates(objectives[p], objectives[q]):
                    dominated_set[p].append(q)
                    domination_count[q] += 1
                elif NSGA2Selection.dominates(objectives[q], objectives[p]):
                    dominated_set[q].append(p)
                    domination_count[p] += 1

        # First front: solutions with domination count == 0
        first_front = [i for i in range(n) if domination_count[i] == 0]
        for i in first_front:
            ranks[i] = 0
        fronts.append(first_front)

        # Build subsequent fronts
        k = 0
        while fronts[k]:
            next_front = []
            for p in fronts[k]:
                for q in dominated_set[p]:
                    domination_count[q] -= 1
                    if domination_count[q] == 0:
                        ranks[q] = k + 1
                        next_front.append(q)
            k += 1
            if not next_front:
                break
            fronts.append(next_front)

        return fronts

    @staticmethod
    def crowding_distance(
        objectives: np.ndarray,
        front: List[int],
    ) -> np.ndarray:
        """Compute crowding distance for solutions in a front.

        Args:
            objectives: Array of shape (N, M).
            front: List of indices belonging to the same Pareto front.

        Returns:
            Array of crowding distances for each solution in the front.
        """
        n_front = len(front)
        if n_front <= 2:
            return np.full(n_front, np.inf)

        distances = np.zeros(n_front)
        num_obj = objectives.shape[1]

        for m in range(num_obj):
            obj_vals = objectives[front, m]
            sorted_indices = np.argsort(obj_vals)

            # Boundary solutions get infinite distance
            distances[sorted_indices[0]] = np.inf
            distances[sorted_indices[-1]] = np.inf

            obj_range = obj_vals[sorted_indices[-1]] - obj_vals[sorted_indices[0]]
            if obj_range < 1e-10:
                continue

            for i in range(1, n_front - 1):
                distances[sorted_indices[i]] += (
                    obj_vals[sorted_indices[i + 1]] - obj_vals[sorted_indices[i - 1]]
                ) / obj_range

        return distances

    @staticmethod
    def select(
        objectives: np.ndarray,
        n_select: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """NSGA-II selection: rank by fronts, then by crowding distance.

        Args:
            objectives: Array of shape (N, M).
            n_select: Number of solutions to select.

        Returns:
            Tuple of (selected_indices, ranks, crowding_distances)
            where selected_indices has shape (n_select,).
        """
        n = objectives.shape[0]
        n_select = min(n_select, n)

        fronts = NSGA2Selection.fast_non_dominated_sort(objectives)

        # Assign ranks
        ranks = np.full(n, n, dtype=int)
        for rank, front in enumerate(fronts):
            for idx in front:
                ranks[idx] = rank

        # Compute crowding distances
        all_distances = np.zeros(n)
        for front in fronts:
            if len(front) > 0:
                cd = NSGA2Selection.crowding_distance(objectives, front)
                for i, idx in enumerate(front):
                    all_distances[idx] = cd[i]

        # Select: fill from front 0, then front 1, etc.
        selected = []
        for front in fronts:
            if len(selected) + len(front) <= n_select:
                selected.extend(front)
            else:
                # Need partial front — sort by crowding distance descending
                remaining = n_select - len(selected)
                cd = NSGA2Selection.crowding_distance(objectives, front)
                sorted_by_cd = np.argsort(-cd)
                for i in range(remaining):
                    selected.append(front[sorted_by_cd[i]])
                break

        selected_arr = np.array(selected, dtype=int)
        return selected_arr, ranks[selected_arr], all_distances[selected_arr]

    @staticmethod
    def hypervolume_indicator(
        objectives: np.ndarray,
        reference_point: np.ndarray,
    ) -> float:
        """Compute approximate hypervolume indicator for 2D case.

        For >2 objectives, uses a Monte Carlo approximation.

        Args:
            objectives: Pareto front solutions, shape (N, M). All minimized.
            reference_point: Upper bound reference point, shape (M,).

        Returns:
            Hypervolume value.
        """
        num_obj = objectives.shape[1]

        # Filter points that are dominated by the reference point
        valid = np.all(objectives < reference_point, axis=1)
        obj = objectives[valid]
        if len(obj) == 0:
            return 0.0

        if num_obj == 2:
            return NSGA2Selection._hv_2d(obj, reference_point)
        else:
            return NSGA2Selection._hv_mc(obj, reference_point, n_samples=100000)

    @staticmethod
    def _hv_2d(objectives: np.ndarray, ref: np.ndarray) -> float:
        """Exact 2D hypervolume via sweep line."""
        sorted_idx = np.argsort(objectives[:, 0])
        obj = objectives[sorted_idx]
        hv = 0.0
        prev_y = ref[1]
        for i in range(len(obj)):
            x_width = (obj[i + 1, 0] if i + 1 < len(obj) else ref[0]) - obj[i, 0]
            y_height = prev_y - obj[i, 1]
            if x_width > 0 and y_height > 0:
                hv += x_width * y_height
            prev_y = min(prev_y, obj[i, 1])
        return hv

    @staticmethod
    def _hv_mc(
        objectives: np.ndarray,
        ref: np.ndarray,
        n_samples: int = 100000,
    ) -> float:
        """Monte Carlo hypervolume approximation for M > 2 objectives."""
        num_obj = objectives.shape[1]
        # Compute bounding box
        lower = np.min(objectives, axis=0)
        upper = ref.copy()
        box_vol = np.prod(upper - lower)
        if box_vol <= 0:
            return 0.0

        # Sample random points in the bounding box
        samples = np.random.uniform(lower, upper, size=(n_samples, num_obj))

        # Count points dominated by at least one Pareto solution
        dominated_count = 0
        for s in range(n_samples):
            for p in range(len(objectives)):
                if np.all(objectives[p] <= samples[s]):
                    dominated_count += 1
                    break

        return box_vol * dominated_count / n_samples
