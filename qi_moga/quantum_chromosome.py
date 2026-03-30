import numpy as np

from amis_dynaflow.utils import config


class QuantumChromosome:
    """Amplitude-based quantum-inspired chromosome for scheduling.

    Each chromosome has `num_genes` genes (one per station), and each gene
    maintains a probability distribution over `num_states` candidate
    assignment states via amplitude vectors.

    Attributes:
        num_genes: Number of genes (service stations).
        num_states: Number of candidate states per gene.
        amplitudes: Array of shape (num_genes, num_states) storing |α_k|
                    values. Squared amplitudes give sampling probabilities.
    """

    def __init__(
        self,
        num_genes: int = None,
        num_states: int = None,
        amplitudes: np.ndarray = None,
    ):
        self.num_genes = num_genes or config.QIMOGA_NUM_GENES
        self.num_states = num_states or config.QIMOGA_NUM_STATES

        if amplitudes is not None:
            self.amplitudes = amplitudes.copy()
            self._normalize()
        else:
            self._init_uniform()

    def _init_uniform(self):
        """Initialize amplitudes to uniform superposition.

        Each gene starts with equal probability across all states:
        α_k = 1/√S for all k, so |α_k|² = 1/S.
        """
        uniform_val = 1.0 / np.sqrt(self.num_states)
        self.amplitudes = np.full(
            (self.num_genes, self.num_states), uniform_val
        )

    def _normalize(self):
        """Ensure |α|² sums to 1 for each gene (row)."""
        sq = self.amplitudes ** 2
        row_sums = sq.sum(axis=1, keepdims=True)
        row_sums = np.clip(row_sums, 1e-10, None)
        self.amplitudes = np.abs(self.amplitudes) / np.sqrt(row_sums)

    def get_probabilities(self) -> np.ndarray:
        """Return sampling probabilities |α_k|² for each gene.

        Returns:
            Array of shape (num_genes, num_states).
        """
        probs = self.amplitudes ** 2
        row_sums = probs.sum(axis=1, keepdims=True)
        row_sums = np.clip(row_sums, 1e-10, None)
        return probs / row_sums

    def sample(self) -> np.ndarray:
        """Sample a deterministic solution from the probability distribution.

        For each gene, sample one state according to |α_k|².

        Returns:
            Array of shape (num_genes,) with integer state indices.
        """
        probs = self.get_probabilities()
        solution = np.zeros(self.num_genes, dtype=int)
        for g in range(self.num_genes):
            solution[g] = np.random.choice(self.num_states, p=probs[g])
        return solution

    def entropy(self) -> float:
        """Compute mean Shannon entropy across genes.

        Higher entropy indicates more exploratory (diverse) distribution.
        """
        probs = self.get_probabilities()
        probs_clipped = np.clip(probs, 1e-10, 1.0)
        gene_entropy = -np.sum(probs * np.log2(probs_clipped), axis=1)
        return float(np.mean(gene_entropy))

    def copy(self) -> "QuantumChromosome":
        """Create a deep copy of this chromosome."""
        return QuantumChromosome(
            num_genes=self.num_genes,
            num_states=self.num_states,
            amplitudes=self.amplitudes.copy(),
        )

    def __repr__(self) -> str:
        ent = self.entropy()
        return (
            f"QuantumChromosome(genes={self.num_genes}, "
            f"states={self.num_states}, entropy={ent:.3f})"
        )
