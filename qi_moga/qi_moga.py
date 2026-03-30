import numpy as np
from typing import Callable, Dict, List, Optional

from amis_dynaflow.utils import config
from amis_dynaflow.qi_moga.quantum_chromosome import QuantumChromosome
from amis_dynaflow.qi_moga.qi_operators import QIOperators
from amis_dynaflow.qi_moga.nsga2_selection import NSGA2Selection


class QIMOGA:
    """Quantum-Inspired Multi-Objective Genetic Algorithm.

    Adapts the population-based AMIS IB pattern from dentral/amis/pop_amis.py
    to quantum amplitude-based chromosomes with NSGA-II multi-objective selection.

    Args:
        objective_fn: Callable that takes a solution array of shape (num_genes,)
                      and returns an array of shape (num_objectives,) with
                      objective values (all to be minimized).
        num_genes: Number of genes per chromosome (default: NUM_STATIONS=24).
        num_states: Number of candidate states per gene.
        pop_size: Population size N.
        generations: Number of generations G.
        num_objectives: Number of objectives M (default: 4).
        reference_point: Reference point for hypervolume computation.
    """

    def __init__(
        self,
        objective_fn: Callable[[np.ndarray], np.ndarray],
        num_genes: int = None,
        num_states: int = None,
        pop_size: int = None,
        generations: int = None,
        num_objectives: int = None,
        reference_point: np.ndarray = None,
    ):
        self.objective_fn = objective_fn
        self.num_genes = num_genes or config.QIMOGA_NUM_GENES
        self.num_states = num_states or config.QIMOGA_NUM_STATES
        self.pop_size = pop_size or config.QIMOGA_POP_SIZE
        self.generations = generations or config.QIMOGA_GENERATIONS
        self.num_objectives = num_objectives or config.NUM_OBJECTIVES
        self.reference_point = (
            np.array(reference_point)
            if reference_point is not None
            else np.array(config.HV_REFERENCE_POINT)
        )

        # QI operator suite with IB selection
        self.operators = QIOperators()

        # Population of quantum chromosomes
        self.population: List[QuantumChromosome] = []
        # Sampled deterministic solutions
        self.solutions: Optional[np.ndarray] = None
        # Objective values for each solution
        self.objectives: Optional[np.ndarray] = None

        # Pareto archive (non-dominated solutions found across all generations)
        self.pareto_archive_solutions: List[np.ndarray] = []
        self.pareto_archive_objectives: List[np.ndarray] = []

        # History for analysis
        self.history: List[dict] = []

    def _init_population(self):
        """Initialize population with uniform superposition chromosomes."""
        self.population = [
            QuantumChromosome(
                num_genes=self.num_genes,
                num_states=self.num_states,
            )
            for _ in range(self.pop_size)
        ]

    def _sample_and_evaluate(self):
        """Sample deterministic solutions and evaluate objectives."""
        self.solutions = np.zeros((self.pop_size, self.num_genes), dtype=int)
        self.objectives = np.zeros((self.pop_size, self.num_objectives))

        for i in range(self.pop_size):
            self.solutions[i] = self.population[i].sample()
            self.objectives[i] = self.objective_fn(self.solutions[i])

    def _get_pareto_elite(self) -> QuantumChromosome:
        """Return the chromosome corresponding to the best Pareto-front solution
        (first front, highest crowding distance)."""
        fronts = NSGA2Selection.fast_non_dominated_sort(self.objectives)
        if len(fronts[0]) == 0:
            return self.population[0]

        front_0 = fronts[0]
        cd = NSGA2Selection.crowding_distance(self.objectives, front_0)
        best_in_front = front_0[np.argmax(cd)]
        return self.population[best_in_front]

    def _update_pareto_archive(self):
        """Add current Pareto-front solutions to the archive and prune dominated."""
        fronts = NSGA2Selection.fast_non_dominated_sort(self.objectives)
        for idx in fronts[0]:
            self.pareto_archive_solutions.append(self.solutions[idx].copy())
            self.pareto_archive_objectives.append(self.objectives[idx].copy())

        # Prune archive: remove dominated solutions
        if len(self.pareto_archive_objectives) > 1:
            archive_obj = np.array(self.pareto_archive_objectives)
            archive_fronts = NSGA2Selection.fast_non_dominated_sort(archive_obj)
            keep = set(archive_fronts[0])
            self.pareto_archive_solutions = [
                self.pareto_archive_solutions[i]
                for i in range(len(self.pareto_archive_solutions))
                if i in keep
            ]
            self.pareto_archive_objectives = [
                self.pareto_archive_objectives[i]
                for i in range(len(self.pareto_archive_objectives))
                if i in keep
            ]

        # Cap archive size to 2 * pop_size
        max_archive = 2 * self.pop_size
        if len(self.pareto_archive_solutions) > max_archive:
            archive_obj = np.array(self.pareto_archive_objectives)
            idx_list = list(range(len(archive_obj)))
            cd = NSGA2Selection.crowding_distance(archive_obj, idx_list)
            keep_idx = np.argsort(-cd)[:max_archive]
            self.pareto_archive_solutions = [
                self.pareto_archive_solutions[i] for i in keep_idx
            ]
            self.pareto_archive_objectives = [
                self.pareto_archive_objectives[i] for i in keep_idx
            ]

    def _compute_scalar_fitness(self, objectives: np.ndarray) -> np.ndarray:
        """Compute a scalar fitness from multi-objective values for IB tracking.

        Uses normalized inverse sum (higher = better, for IB statistics).
        """
        # Normalize each objective to [0, 1] range
        obj_min = objectives.min(axis=0)
        obj_max = objectives.max(axis=0)
        obj_range = obj_max - obj_min
        obj_range[obj_range < 1e-10] = 1.0
        normalized = (objectives - obj_min) / obj_range

        # Scalar fitness: 1 - mean(normalized objectives)
        return 1.0 - np.mean(normalized, axis=1)

    def optimize(self) -> Dict:
        """Run the QI-MOGA optimization loop.

        Returns:
            dict with keys:
                pareto_solutions: List of Pareto-optimal solution arrays
                pareto_objectives: List of corresponding objective arrays
                history: Per-generation tracking data
                ib_stats: Final IB operator statistics
        """
        print("=" * 60)
        print("QI-MOGA Optimization Start")
        print(f"  Pop={self.pop_size}, Gen={self.generations}, "
              f"Genes={self.num_genes}, States={self.num_states}")
        print("=" * 60)

        # Initialize population
        self._init_population()
        self._sample_and_evaluate()
        self._update_pareto_archive()

        best_hv = 0.0
        prev_best_fitness = -np.inf

        self.history.append({
            "generation": 0,
            "pareto_size": len(self.pareto_archive_solutions),
            "mean_entropy": float(np.mean([c.entropy() for c in self.population])),
            "hypervolume": 0.0,
        })

        for gen in range(1, self.generations + 1):
            # Get current Pareto elite for IB operators
            elite = self._get_pareto_elite()

            # Apply IB operators to generate offspring chromosomes
            offspring_chromosomes = []
            offspring_solutions = []
            offspring_objectives = []

            scalar_fitness = self._compute_scalar_fitness(self.objectives)

            for i in range(self.pop_size):
                # Select IB using adaptive probability (dentral AMIS pattern)
                ib_idx = self.operators.select_ib()

                # Pick a random other chromosome for crossover/DE operators
                other_idx = np.random.randint(0, self.pop_size)
                while other_idx == i:
                    other_idx = np.random.randint(0, self.pop_size)

                # Apply the selected IB operator on amplitudes
                child_chrom = self.operators.apply(
                    ib_idx=ib_idx,
                    target=self.population[i],
                    best=elite,
                    other=self.population[other_idx],
                    target_solution=self.solutions[i],
                    best_solution=self.solutions[
                        np.argmax(scalar_fitness)
                    ],
                )

                # Sample and evaluate the offspring
                child_sol = child_chrom.sample()
                child_obj = self.objective_fn(child_sol)

                offspring_chromosomes.append(child_chrom)
                offspring_solutions.append(child_sol)
                offspring_objectives.append(child_obj)

                # Update IB statistics
                child_fitness = 1.0 - np.mean(
                    child_obj / (self.reference_point + 1e-10)
                )
                is_new_best = child_fitness > prev_best_fitness
                if is_new_best:
                    prev_best_fitness = child_fitness
                self.operators.update_stats(ib_idx, child_fitness, is_new_best)

            # Combine parent + offspring for NSGA-II selection
            combined_chromosomes = self.population + offspring_chromosomes
            combined_solutions = np.vstack([
                self.solutions,
                np.array(offspring_solutions),
            ])
            combined_objectives = np.vstack([
                self.objectives,
                np.array(offspring_objectives),
            ])

            # NSGA-II selection: keep top pop_size
            selected_idx, _, _ = NSGA2Selection.select(
                combined_objectives, self.pop_size
            )

            # Update population
            self.population = [combined_chromosomes[i] for i in selected_idx]
            self.solutions = combined_solutions[selected_idx]
            self.objectives = combined_objectives[selected_idx]

            # Update Pareto archive
            self._update_pareto_archive()

            # Compute hypervolume
            if len(self.pareto_archive_objectives) > 0:
                archive_obj = np.array(self.pareto_archive_objectives)
                hv = NSGA2Selection.hypervolume_indicator(
                    archive_obj, self.reference_point
                )
            else:
                hv = 0.0

            if hv > best_hv:
                best_hv = hv

            mean_entropy = float(np.mean([c.entropy() for c in self.population]))
            self.history.append({
                "generation": gen,
                "pareto_size": len(self.pareto_archive_solutions),
                "mean_entropy": mean_entropy,
                "hypervolume": hv,
            })

            if gen % 50 == 0 or gen == 1:
                print(
                    f"  Gen {gen:4d}/{self.generations} | "
                    f"Pareto={len(self.pareto_archive_solutions):3d} | "
                    f"HV={hv:.4f} | Entropy={mean_entropy:.3f}"
                )

        # Final summary
        print("=" * 60)
        print(f"QI-MOGA Complete")
        print(f"  Pareto archive size: {len(self.pareto_archive_solutions)}")
        print(f"  Best hypervolume: {best_hv:.4f}")
        print(f"  IB stats: {self.operators.get_stats_summary()}")
        print("=" * 60)

        return {
            "pareto_solutions": self.pareto_archive_solutions,
            "pareto_objectives": self.pareto_archive_objectives,
            "history": self.history,
            "ib_stats": self.operators.get_stats_summary(),
        }
