import numpy as np

from amis_dynaflow.utils import config
from amis_dynaflow.qi_moga.quantum_chromosome import QuantumChromosome


class QIOperators:
    """Intelligence Box operators for QI-MOGA with adaptive selection.

    Follows the same tracking-statistics pattern as dentral PopAMIS._select_ib()
    but all operators work on amplitude vectors instead of raw solution vectors.
    """

    IB_LABELS = [
        "IB-1 (QRotation)",
        "IB-2 (AmpCrossover)",
        "IB-3 (QMutation)",
        "IB-4 (DE-Amp)",
        "IB-5 (PSO-Amp)",
        "IB-6 (WOA-Amp)",
        "IB-7 (ABC-Amp)",
        "IB-8 (Random)",
    ]
    NUM_IB = config.QIMOGA_NUM_IB

    def __init__(self):
        # Operator hyperparameters
        self.theta_min = config.QIMOGA_ROTATION_ANGLE_MIN
        self.theta_max = config.QIMOGA_ROTATION_ANGLE_MAX
        self.crossover_rate = config.QIMOGA_CROSSOVER_RATE
        self.mutation_rate = config.QIMOGA_MUTATION_RATE
        self.mutation_std = config.QIMOGA_MUTATION_ANGLE_STD
        self.F1 = config.QIMOGA_IB_F1
        self.alpha = config.QIMOGA_IB_ALPHA
        self.G1 = config.QIMOGA_IB_G1
        self.G2 = config.QIMOGA_IB_G2
        self.omega = config.QIMOGA_IB_OMEGA
        self.b = config.QIMOGA_IB_B

        # IB selection scaling factors (Eq 11 / Eq 22 pattern)
        self.F2 = config.QIMOGA_IB_F2
        self.F3 = config.QIMOGA_IB_F3
        self.F4 = config.QIMOGA_IB_F4

        # IB tracking statistics
        self.N_e = np.ones(self.NUM_IB)       # Selection count (init 1 to avoid div-by-zero)
        self.A_e = np.zeros(self.NUM_IB)       # Mean fitness per IB
        self.I_e = np.zeros(self.NUM_IB)       # Improvement count per IB
        self._acc_sum = np.zeros(self.NUM_IB)  # Running fitness sum

    def select_ib(self) -> int:
        """Probabilistic IB selection via roulette wheel.

        p_e = (F2^N_e * F3^A_e * F4^I_e) / Σ(F2^N_g * F3^A_g * F4^I_g)

        Same pattern as dentral/amis/np_amis.py _select_ib().
        """
        scores = np.zeros(self.NUM_IB)
        for e in range(self.NUM_IB):
            scores[e] = (
                (self.F2 ** self.N_e[e])
                * (self.F3 ** self.A_e[e])
                * (self.F4 ** self.I_e[e])
            )

        scores = np.clip(scores, 1e-30, 1e30)
        total = scores.sum()
        if total == 0 or np.isnan(total) or np.isinf(total):
            return np.random.randint(0, self.NUM_IB)

        probs = scores / total
        probs = np.clip(probs, 0, 1)
        probs = probs / probs.sum()

        return int(np.random.choice(self.NUM_IB, p=probs))

    def update_stats(self, ib_idx: int, fitness: float, is_new_best: bool):
        """Update IB tracking statistics after applying an operator.

        Args:
            ib_idx: Index of the IB that was applied.
            fitness: Fitness (or dominance-based score) of the resulting solution.
            is_new_best: Whether this application found a new Pareto-improving solution.
        """
        self.N_e[ib_idx] += 1
        self._acc_sum[ib_idx] += fitness
        self.A_e[ib_idx] = self._acc_sum[ib_idx] / self.N_e[ib_idx]
        if is_new_best:
            self.I_e[ib_idx] += 1

    def apply(
        self,
        ib_idx: int,
        target: QuantumChromosome,
        best: QuantumChromosome,
        other: QuantumChromosome = None,
        target_solution: np.ndarray = None,
        best_solution: np.ndarray = None,
    ) -> QuantumChromosome:
        """Apply the selected Intelligence Box operator.

        Args:
            ib_idx: IB index (0-7).
            target: Current chromosome to update.
            best: Best-so-far chromosome (global or Pareto elite).
            other: Another chromosome from population (for crossover/DE).
            target_solution: Sampled solution from target (for rotation direction).
            best_solution: Sampled solution from best (for rotation direction).

        Returns:
            New QuantumChromosome after operator application.
        """
        if ib_idx == 0:
            return self._ib_quantum_rotation(target, best, target_solution, best_solution)
        elif ib_idx == 1:
            return self._ib_amplitude_crossover(target, other or best)
        elif ib_idx == 2:
            return self._ib_quantum_mutation(target)
        elif ib_idx == 3:
            return self._ib_de_amplitude(target, best, other)
        elif ib_idx == 4:
            return self._ib_pso_amplitude(target, best)
        elif ib_idx == 5:
            return self._ib_woa_amplitude(target, best)
        elif ib_idx == 6:
            return self._ib_abc_amplitude(target, other or best)
        elif ib_idx == 7:
            return self._ib_random_restart(target)
        else:
            return self._ib_random_restart(target)

    # ------------------------------------------------------------------
    # IB-1: Quantum Rotation Gate (§4.1.2 core operator)
    # ------------------------------------------------------------------
    def _ib_quantum_rotation(
        self,
        target: QuantumChromosome,
        best: QuantumChromosome,
        target_sol: np.ndarray = None,
        best_sol: np.ndarray = None,
    ) -> QuantumChromosome:
        """Apply rotation gate to amplitude vectors.

        Δθ is adaptively determined by comparing current gene value
        with best-so-far value; sign determines rotation direction.
        """
        new_amp = target.amplitudes.copy()
        num_genes = target.num_genes
        num_states = target.num_states

        for g in range(num_genes):
            # Determine rotation magnitude
            delta_theta = np.random.uniform(self.theta_min, self.theta_max)

            # Determine rotation direction from solution comparison
            if target_sol is not None and best_sol is not None:
                direction = 1.0 if best_sol[g] != target_sol[g] else -1.0
            else:
                direction = np.random.choice([-1.0, 1.0])

            theta = direction * delta_theta

            # Apply 2D rotation to each pair of amplitude components
            # For multi-state, rotate each amplitude toward the best's distribution
            best_probs = best.get_probabilities()[g]
            for k in range(num_states):
                cos_t = np.cos(theta)
                sin_t = np.sin(theta)
                # Rotate amplitude toward best probability direction
                target_amp = new_amp[g, k]
                best_amp = best.amplitudes[g, k]
                new_amp[g, k] = cos_t * target_amp + sin_t * best_amp

        child = target.copy()
        child.amplitudes = np.abs(new_amp)
        child._normalize()
        return child

    # ------------------------------------------------------------------
    # IB-2: Amplitude Crossover (§4.1.2)
    # ------------------------------------------------------------------
    def _ib_amplitude_crossover(
        self,
        parent1: QuantumChromosome,
        parent2: QuantumChromosome,
    ) -> QuantumChromosome:
        """Amplitude-level crossover between two parent chromosomes.

        For each gene, blend amplitudes: child = w*parent1 + (1-w)*parent2
        where w is drawn per gene.
        """
        new_amp = parent1.amplitudes.copy()
        for g in range(parent1.num_genes):
            if np.random.random() < self.crossover_rate:
                w = np.random.uniform(0.3, 0.7)
                new_amp[g] = w * parent1.amplitudes[g] + (1 - w) * parent2.amplitudes[g]

        child = parent1.copy()
        child.amplitudes = np.abs(new_amp)
        child._normalize()
        return child

    # ------------------------------------------------------------------
    # IB-3: Quantum Mutation (§4.1.2 stochastic rotation)
    # ------------------------------------------------------------------
    def _ib_quantum_mutation(
        self, target: QuantumChromosome
    ) -> QuantumChromosome:
        """Stochastic rotation mutation to preserve diversity."""
        new_amp = target.amplitudes.copy()
        for g in range(target.num_genes):
            if np.random.random() < self.mutation_rate:
                noise = np.random.normal(0, self.mutation_std, size=target.num_states)
                theta = noise
                cos_t = np.cos(theta)
                sin_t = np.sin(theta)
                # Apply element-wise rotation
                shifted = np.roll(new_amp[g], 1)
                new_amp[g] = cos_t * new_amp[g] + sin_t * shifted

        child = target.copy()
        child.amplitudes = np.abs(new_amp)
        child._normalize()
        return child

    # ------------------------------------------------------------------
    # IB-4: DE-style amplitude perturbation (adapted from pop-AMIS IB-2)
    # ------------------------------------------------------------------
    def _ib_de_amplitude(
        self,
        target: QuantumChromosome,
        best: QuantumChromosome,
        other: QuantumChromosome = None,
    ) -> QuantumChromosome:
        """DE-style: child = best_amp + F1 * (other_amp - target_amp)."""
        if other is None:
            other = target
        new_amp = (
            best.amplitudes
            + self.F1 * (other.amplitudes - target.amplitudes)
        )
        child = target.copy()
        child.amplitudes = np.abs(new_amp) + 1e-10
        child._normalize()
        return child

    # ------------------------------------------------------------------
    # IB-5: PSO-style amplitude update (adapted from pop-AMIS IB-3)
    # ------------------------------------------------------------------
    def _ib_pso_amplitude(
        self,
        target: QuantumChromosome,
        best: QuantumChromosome,
    ) -> QuantumChromosome:
        """PSO-style: move amplitudes toward global best."""
        r1 = np.random.uniform(0, 1)
        r2 = np.random.uniform(0, 1)
        new_amp = (
            target.amplitudes
            + self.G1 * r1 * (best.amplitudes - target.amplitudes)
            + self.G2 * r2 * (best.amplitudes - target.amplitudes)
        )
        child = target.copy()
        child.amplitudes = np.abs(new_amp) + 1e-10
        child._normalize()
        return child

    # ------------------------------------------------------------------
    # IB-6: WOA spiral search (adapted from pop-AMIS IB-6)
    # ------------------------------------------------------------------
    def _ib_woa_amplitude(
        self,
        target: QuantumChromosome,
        best: QuantumChromosome,
    ) -> QuantumChromosome:
        """WOA-style: spiral update around best amplitudes."""
        l = np.random.uniform(-1.0, 1.0, size=target.amplitudes.shape)
        new_amp = (
            np.abs(best.amplitudes - target.amplitudes)
            * np.exp(self.b * l)
            * np.cos(2 * np.pi * l)
            + best.amplitudes
        )
        child = target.copy()
        child.amplitudes = np.abs(new_amp) + 1e-10
        child._normalize()
        return child

    # ------------------------------------------------------------------
    # IB-7: ABC-style neighborhood search (adapted from pop-AMIS IB-7)
    # ------------------------------------------------------------------
    def _ib_abc_amplitude(
        self,
        target: QuantumChromosome,
        other: QuantumChromosome,
    ) -> QuantumChromosome:
        """ABC-style: perturb toward a random neighbor."""
        theta = np.random.uniform(-1.0, 1.0, size=target.amplitudes.shape)
        new_amp = target.amplitudes + theta * (other.amplitudes - target.amplitudes)
        child = target.copy()
        child.amplitudes = np.abs(new_amp) + 1e-10
        child._normalize()
        return child

    # ------------------------------------------------------------------
    # IB-8: Random restart
    # ------------------------------------------------------------------
    def _ib_random_restart(
        self, target: QuantumChromosome
    ) -> QuantumChromosome:
        """Reset to uniform superposition (exploration restart)."""
        return QuantumChromosome(
            num_genes=target.num_genes,
            num_states=target.num_states,
        )

    def get_stats_summary(self) -> dict:
        """Return current IB tracking statistics."""
        return {
            label: {
                "selections": int(self.N_e[i]),
                "mean_fitness": float(self.A_e[i]),
                "improvements": int(self.I_e[i]),
            }
            for i, label in enumerate(self.IB_LABELS)
        }
