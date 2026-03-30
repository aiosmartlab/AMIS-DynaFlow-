import tensorflow as tf
from tensorflow.keras import layers, Model

from amis_dynaflow.utils import config
from amis_dynaflow.gat_mappo.gat_layer import MultiHeadGAT


class PolicyNetwork(Model):
    """Graph-enhanced actor network for a single agent.

    Architecture:
        1. MLP encoder: local observation → obs_embedding
        2. GAT module: node features + adjacency → relational embedding
        3. Fusion MLP: [obs_embedding || gat_embedding] → action logits

    Args:
        obs_dim: Dimension of local observation vector.
        action_dim: Number of discrete actions.
        hidden_dim: MLP hidden dimension.
        gat_num_heads: Number of GAT attention heads.
        gat_head_dim: GAT output dimension per head.
        num_agents: Number of agents (nodes in graph).
    """

    def __init__(
        self,
        obs_dim: int = None,
        action_dim: int = None,
        hidden_dim: int = None,
        gat_num_heads: int = None,
        gat_head_dim: int = None,
        num_agents: int = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.obs_dim = obs_dim or config.POLICY_OBS_DIM
        self.action_dim = action_dim or config.POLICY_ACTION_DIM
        self.hidden_dim = hidden_dim or config.POLICY_HIDDEN_DIM
        self.gat_num_heads = gat_num_heads or config.GAT_NUM_HEADS
        self.gat_head_dim = gat_head_dim or config.GAT_HIDDEN_DIM
        self.num_agents = num_agents or config.NUM_STATIONS

        # Observation encoder MLP
        self.obs_encoder = tf.keras.Sequential([
            layers.Dense(self.hidden_dim, activation="relu", name="obs_fc1"),
            layers.Dense(self.hidden_dim, activation="relu", name="obs_fc2"),
        ], name="obs_encoder")

        # GAT for relational context
        self.gat = MultiHeadGAT(
            num_heads=self.gat_num_heads,
            head_dim=self.gat_head_dim,
            concat_heads=True,
            name="policy_gat",
        )
        self.gat_output_dim = self.gat_num_heads * self.gat_head_dim

        # Fusion MLP: [obs_embedding || gat_embedding] → action logits
        fusion_input_dim = self.hidden_dim + self.gat_output_dim
        self.fusion_mlp = tf.keras.Sequential([
            layers.Dense(self.hidden_dim, activation="relu", name="fusion_fc1"),
            layers.Dense(self.hidden_dim // 2, activation="relu", name="fusion_fc2"),
            layers.Dense(self.action_dim, name="action_logits"),
        ], name="fusion_mlp")

    def call(self, inputs, training=None):
        """Forward pass.

        Args:
            inputs: Dict with keys:
                - "obs": (batch, obs_dim) — local observation for this agent
                - "node_features": (batch, N, F) — all node features
                - "adj": (batch, N, N) — adjacency matrix
                - "agent_id": int — index of this agent in the graph

        Returns:
            action_logits: (batch, action_dim) — unnormalized log-probabilities
        """
        obs = inputs["obs"]                    # (batch, obs_dim)
        node_features = inputs["node_features"]  # (batch, N, F)
        adj = inputs["adj"]                    # (batch, N, N)
        agent_id = inputs["agent_id"]          # int

        # 1. Encode local observation
        obs_emb = self.obs_encoder(obs, training=training)  # (batch, hidden_dim)

        # 2. GAT relational context
        gat_out = self.gat((node_features, adj), training=training)  # (batch, N, gat_output_dim)
        agent_gat_emb = gat_out[:, agent_id, :]  # (batch, gat_output_dim)

        # 3. Fuse and produce action logits
        fused = tf.concat([obs_emb, agent_gat_emb], axis=-1)
        action_logits = self.fusion_mlp(fused, training=training)

        return action_logits

    def get_action_distribution(self, inputs, training=None):
        """Get action probability distribution.

        Returns:
            tf.distributions.Categorical over actions.
        """
        logits = self.call(inputs, training=training)
        return tf.nn.softmax(logits, axis=-1)

    def sample_action(self, inputs, training=None):
        """Sample an action and return (action, log_prob).

        Returns:
            action: (batch,) — sampled action indices
            log_prob: (batch,) — log probability of sampled actions
        """
        logits = self.call(inputs, training=training)
        dist = tf.random.categorical(logits, num_samples=1)  # (batch, 1)
        action = tf.squeeze(dist, axis=-1)  # (batch,)

        log_probs = tf.nn.log_softmax(logits, axis=-1)
        action_log_prob = tf.gather(log_probs, action, batch_dims=1)  # (batch,)

        return action, action_log_prob

    def log_prob(self, inputs, actions, training=None):
        """Compute log probability of given actions.

        Args:
            inputs: Same as call().
            actions: (batch,) — action indices.

        Returns:
            log_prob: (batch,)
        """
        logits = self.call(inputs, training=training)
        log_probs = tf.nn.log_softmax(logits, axis=-1)
        return tf.gather(log_probs, actions, batch_dims=1)

    def entropy(self, inputs, training=None):
        """Compute action distribution entropy.

        Returns:
            entropy: (batch,)
        """
        logits = self.call(inputs, training=training)
        probs = tf.nn.softmax(logits, axis=-1)
        log_probs = tf.nn.log_softmax(logits, axis=-1)
        return -tf.reduce_sum(probs * log_probs, axis=-1)
