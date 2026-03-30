import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from amis_dynaflow.utils import config


class GraphAttentionLayer(layers.Layer):
    """Single-head graph attention layer.

    Args:
        output_dim: Output feature dimension per head.
        dropout_rate: Dropout rate applied to attention coefficients.
        alpha: Negative slope for LeakyReLU.
        concat: If True, concatenate output (used in intermediate layers).
                If False, average output (used in final layer).
    """

    def __init__(
        self,
        output_dim: int = None,
        dropout_rate: float = None,
        alpha: float = None,
        concat: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.output_dim = output_dim or config.GAT_HIDDEN_DIM
        self.dropout_rate = dropout_rate if dropout_rate is not None else config.GAT_DROPOUT_RATE
        self.alpha = alpha if alpha is not None else config.GAT_LEAKY_RELU_ALPHA
        self.concat = concat

    def build(self, input_shape):
        input_dim = int(input_shape[0][-1])

        # Learnable transformation W: (input_dim, output_dim)
        self.W = self.add_weight(
            name="W",
            shape=(input_dim, self.output_dim),
            initializer="glorot_uniform",
            trainable=True,
        )
        # Attention vector a: (2 * output_dim, 1)
        self.a = self.add_weight(
            name="a",
            shape=(2 * self.output_dim, 1),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.bias = self.add_weight(
            name="bias",
            shape=(self.output_dim,),
            initializer="zeros",
            trainable=True,
        )
        self.leaky_relu = layers.LeakyReLU(negative_slope=self.alpha)
        self.dropout = layers.Dropout(self.dropout_rate)
        super().build(input_shape)

    def call(self, inputs, training=None):
        """Forward pass.

        Args:
            inputs: Tuple of (node_features, adjacency_matrix)
                - node_features: (batch, N, F_in) — node feature matrix
                - adjacency_matrix: (batch, N, N) — binary adjacency (1=edge)

        Returns:
            Updated node features: (batch, N, output_dim)
        """
        h, adj = inputs
        # h: (batch, N, F_in)
        # adj: (batch, N, N)

        # Linear transformation: Wh
        Wh = tf.matmul(h, self.W)  # (batch, N, output_dim)
        N = tf.shape(Wh)[1]

        # Compute attention coefficients
        # For each pair (i, j): concat [Wh_i || Wh_j] then apply a
        Wh_i = tf.repeat(Wh, repeats=N, axis=1)  # (batch, N*N, output_dim)
        Wh_i = tf.reshape(Wh_i, (-1, N, N, self.output_dim))

        Wh_j = tf.tile(Wh, [1, N, 1])  # (batch, N*N, output_dim)
        Wh_j = tf.reshape(Wh_j, (-1, N, N, self.output_dim))

        # Concatenate: [Wh_i || Wh_j] → (batch, N, N, 2*output_dim)
        concat_features = tf.concat([Wh_i, Wh_j], axis=-1)

        # Attention scores: a^T [Wh_i || Wh_j] → (batch, N, N, 1) → (batch, N, N)
        e = tf.matmul(concat_features, self.a)  # (batch, N, N, 1)
        e = tf.squeeze(e, axis=-1)  # (batch, N, N)
        e = self.leaky_relu(e)

        # Mask: only compute attention for existing edges
        # Set non-edges to large negative value before softmax
        mask = -1e9 * (1.0 - adj)
        e = e + mask

        # Softmax over neighbors
        alpha = tf.nn.softmax(e, axis=-1)  # (batch, N, N)
        alpha = self.dropout(alpha, training=training)

        # Aggregate: h_i' = σ(Σ_j α_ij * Wh_j)
        h_prime = tf.matmul(alpha, Wh)  # (batch, N, output_dim)
        h_prime = h_prime + self.bias

        if self.concat:
            return tf.nn.elu(h_prime)
        else:
            return h_prime

    def get_config(self):
        base_config = super().get_config()
        base_config.update({
            "output_dim": self.output_dim,
            "dropout_rate": self.dropout_rate,
            "alpha": self.alpha,
            "concat": self.concat,
        })
        return base_config


class MultiHeadGAT(layers.Layer):
    """Multi-head Graph Attention Network (Section 4.2.2).

    h_i' = ||_{k=1}^{K} σ(Σ_j α_ij^k W^k h_j)

    Args:
        num_heads: Number of attention heads K.
        head_dim: Output dimension per head.
        dropout_rate: Dropout rate for attention.
        concat_heads: If True, concatenate heads (intermediate).
                      If False, average heads (final layer).
    """

    def __init__(
        self,
        num_heads: int = None,
        head_dim: int = None,
        dropout_rate: float = None,
        concat_heads: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_heads = num_heads or config.GAT_NUM_HEADS
        self.head_dim = head_dim or config.GAT_HIDDEN_DIM
        self.dropout_rate = dropout_rate if dropout_rate is not None else config.GAT_DROPOUT_RATE
        self.concat_heads = concat_heads

        self.attention_heads = [
            GraphAttentionLayer(
                output_dim=self.head_dim,
                dropout_rate=self.dropout_rate,
                concat=concat_heads,
                name=f"gat_head_{k}",
            )
            for k in range(self.num_heads)
        ]

    def call(self, inputs, training=None):
        """Forward pass.

        Args:
            inputs: Tuple of (node_features, adjacency_matrix)

        Returns:
            Updated node features:
                If concat_heads: (batch, N, num_heads * head_dim)
                If not: (batch, N, head_dim)
        """
        head_outputs = [
            head(inputs, training=training)
            for head in self.attention_heads
        ]

        if self.concat_heads:
            return tf.concat(head_outputs, axis=-1)
        else:
            stacked = tf.stack(head_outputs, axis=0)
            return tf.reduce_mean(stacked, axis=0)

    @property
    def output_dim(self):
        if self.concat_heads:
            return self.num_heads * self.head_dim
        return self.head_dim

    def get_config(self):
        base_config = super().get_config()
        base_config.update({
            "num_heads": self.num_heads,
            "head_dim": self.head_dim,
            "dropout_rate": self.dropout_rate,
            "concat_heads": self.concat_heads,
        })
        return base_config
