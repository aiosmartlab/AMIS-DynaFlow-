import tensorflow as tf
from tensorflow.keras import layers

from amis_dynaflow.utils import config
from amis_dynaflow.tft.grn import GatedResidualNetwork


class VariableSelectionNetwork(layers.Layer):
    """Variable Selection Network using GRNs.

    Computes softmax importance weights over input variables and
    produces a weighted aggregation.

    Args:
        num_vars: Number of input variables.
        hidden_size: Hidden dimension for GRNs.
        dropout_rate: Dropout rate for GRNs.
        use_context: Whether to use a context vector for variable selection.
    """

    def __init__(
        self,
        num_vars: int,
        hidden_size: int = None,
        dropout_rate: float = None,
        use_context: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_vars = num_vars
        self.hidden_size = hidden_size or config.TFT_HIDDEN_SIZE
        self.dropout_rate = dropout_rate if dropout_rate is not None else config.TFT_DROPOUT_RATE
        self.use_context = use_context

        # Per-variable GRNs: transform each variable independently
        self.var_grns = [
            GatedResidualNetwork(
                hidden_size=self.hidden_size,
                output_size=self.hidden_size,
                dropout_rate=self.dropout_rate,
                name=f"var_grn_{i}",
            )
            for i in range(self.num_vars)
        ]

        # Variable selection GRN: produces softmax weights
        self.selection_grn = GatedResidualNetwork(
            hidden_size=self.hidden_size,
            output_size=self.num_vars,
            dropout_rate=self.dropout_rate,
            use_context=self.use_context,
            name="selection_grn",
        )

        self.softmax = layers.Softmax(axis=-1)

    def call(self, inputs, context=None, training=None):
        """Forward pass.

        Args:
            inputs: List of num_vars tensors, each of shape (..., var_dim)
                    OR a single tensor of shape (..., num_vars, var_dim)
            context: Optional context tensor for the selection GRN.

        Returns:
            aggregated: (..., hidden_size) — weighted sum of variable embeddings.
            weights: (..., num_vars) — importance weights per variable.
        """
        # Handle input formats
        if isinstance(inputs, (list, tuple)):
            var_inputs = inputs
        else:
            # Split along variable dimension
            var_inputs = tf.unstack(inputs, axis=-2)

        # Apply per-variable GRNs
        var_embeddings = []
        for i, var_input in enumerate(var_inputs):
            emb = self.var_grns[i](var_input, training=training)
            var_embeddings.append(emb)

        # Stack for flattening: (..., num_vars, hidden_size)
        stacked = tf.stack(var_embeddings, axis=-2)

        # Flatten for selection GRN
        shape = tf.shape(stacked)
        flat = tf.reshape(stacked, [*stacked.shape[:-2], -1])

        # Compute importance weights
        if self.use_context and context is not None:
            weights = self.selection_grn([flat, context], training=training)
        else:
            weights = self.selection_grn(flat, training=training)
        weights = self.softmax(weights)  # (..., num_vars)

        # Weighted aggregation: ξ = Σ v_i * emb_i
        weights_expanded = tf.expand_dims(weights, axis=-1)  # (..., num_vars, 1)
        aggregated = tf.reduce_sum(stacked * weights_expanded, axis=-2)

        return aggregated, weights

    def get_config(self):
        base = super().get_config()
        base.update({
            "num_vars": self.num_vars,
            "hidden_size": self.hidden_size,
            "dropout_rate": self.dropout_rate,
            "use_context": self.use_context,
        })
        return base
