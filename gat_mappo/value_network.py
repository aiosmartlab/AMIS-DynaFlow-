import tensorflow as tf
from tensorflow.keras import layers, Model

from amis_dynaflow.utils import config


class ValueNetwork(Model):
    """Centralized critic for MAPPO.

    Takes the global state (concatenation of all agents' observations +
    system-wide features) and outputs a scalar value estimate.

    Args:
        state_dim: Dimension of the global state input.
        hidden_dim: MLP hidden layer dimension.
    """

    def __init__(
        self,
        state_dim: int = None,
        hidden_dim: int = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.state_dim = state_dim or config.VALUE_STATE_DIM
        self.hidden_dim = hidden_dim or config.VALUE_HIDDEN_DIM

        self.network = tf.keras.Sequential([
            layers.Dense(self.hidden_dim, activation="relu", name="value_fc1"),
            layers.Dense(self.hidden_dim, activation="relu", name="value_fc2"),
            layers.Dense(self.hidden_dim // 2, activation="relu", name="value_fc3"),
            layers.Dense(1, name="value_out"),
        ], name="value_network")

    def call(self, global_state, training=None):
        """Forward pass.

        Args:
            global_state: (batch, state_dim) — full system state.

        Returns:
            value: (batch, 1) — scalar value estimate.
        """
        return self.network(global_state, training=training)

    def get_value(self, global_state, training=None):
        """Convenience method returning squeezed scalar.

        Returns:
            value: (batch,)
        """
        return tf.squeeze(self.call(global_state, training=training), axis=-1)
