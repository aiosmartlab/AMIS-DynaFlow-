import tensorflow as tf
from tensorflow.keras import layers

from amis_dynaflow.utils import config


class GatedLinearUnit(layers.Layer):
    """Gated Linear Unit: GLU(x) = σ(W₁x + b₁) ⊙ (W₂x + b₂)"""

    def __init__(self, units: int, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.dense_gate = layers.Dense(units, activation="sigmoid", name="gate")
        self.dense_linear = layers.Dense(units, name="linear")

    def call(self, x, training=None):
        return self.dense_gate(x) * self.dense_linear(x)

    def get_config(self):
        base = super().get_config()
        base["units"] = self.units
        return base


class GatedResidualNetwork(layers.Layer):
    """Gated Residual Network (GRN).

    Args:
        hidden_size: Internal hidden dimension.
        output_size: Output dimension. If None, matches input dimension.
        dropout_rate: Dropout rate applied before gating.
        use_context: Whether to accept an additional context vector.
    """

    def __init__(
        self,
        hidden_size: int = None,
        output_size: int = None,
        dropout_rate: float = None,
        use_context: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size or config.TFT_HIDDEN_SIZE
        self.output_size = output_size or self.hidden_size
        self.dropout_rate = dropout_rate if dropout_rate is not None else config.TFT_DROPOUT_RATE
        self.use_context = use_context

        # Primary layers
        self.dense1 = layers.Dense(self.hidden_size, activation=None, name="fc1")
        self.dense2 = layers.Dense(self.hidden_size, name="fc2")
        self.elu = layers.Activation("elu")
        self.dropout = layers.Dropout(self.dropout_rate)

        # Gated Linear Unit
        self.glu = GatedLinearUnit(self.output_size, name="glu")

        # Skip connection projection (if input dim != output dim)
        self.skip_projection = None  # built lazily

        # Layer normalization
        self.layer_norm = layers.LayerNormalization(name="ln")

        # Context projection (optional)
        if self.use_context:
            self.context_dense = layers.Dense(
                self.hidden_size, use_bias=False, name="context_proj"
            )

    def build(self, input_shape):
        if isinstance(input_shape, list):
            primary_shape = input_shape[0]
        else:
            primary_shape = input_shape

        input_dim = int(primary_shape[-1])
        if input_dim != self.output_size:
            self.skip_projection = layers.Dense(
                self.output_size, use_bias=False, name="skip_proj"
            )
        super().build(input_shape)

    def call(self, inputs, training=None):
        """Forward pass.

        Args:
            inputs: If use_context=False: tensor of shape (..., input_dim)
                    If use_context=True: list [primary_input, context]

        Returns:
            Output tensor of shape (..., output_size)
        """
        if self.use_context and isinstance(inputs, (list, tuple)):
            x, context = inputs
        else:
            x = inputs
            context = None

        # Skip connection input
        skip = x
        if self.skip_projection is not None:
            skip = self.skip_projection(skip)

        # η₁ = ELU(W₁ x + W_c c + b₁)
        eta1 = self.dense1(x)
        if context is not None:
            eta1 = eta1 + self.context_dense(context)
        eta1 = self.elu(eta1)

        # η₂ = W₂ η₁ + b₂
        eta2 = self.dense2(eta1)
        eta2 = self.dropout(eta2, training=training)

        # GLU gating
        gated = self.glu(eta2)

        # Residual + LayerNorm
        return self.layer_norm(skip + gated)

    def get_config(self):
        base = super().get_config()
        base.update({
            "hidden_size": self.hidden_size,
            "output_size": self.output_size,
            "dropout_rate": self.dropout_rate,
            "use_context": self.use_context,
        })
        return base
