import tensorflow as tf
from typing import Dict, List, Optional

from amis_dynaflow.utils import config
from amis_dynaflow.gat_mappo.policy_network import PolicyNetwork
from amis_dynaflow.gat_mappo.value_network import ValueNetwork


class RolloutBuffer:
    """Storage for trajectory data collected during rollouts.

    Stores per-agent observations, actions, rewards, values, log probs,
    and global states for PPO training.
    """

    def __init__(self):
        self.observations = []      # Per-agent local obs
        self.node_features = []     # Graph node features
        self.adjacencies = []       # Adjacency matrices
        self.actions = []           # Actions taken
        self.log_probs = []         # Log probs under old policy
        self.rewards = []           # Shared rewards
        self.values = []            # Value estimates
        self.global_states = []     # Global state for critic
        self.dones = []             # Episode done flags
        self.agent_ids = []         # Agent indices

    def add(
        self,
        obs: np.ndarray,
        node_features: np.ndarray,
        adj: np.ndarray,
        action: int,
        log_prob: float,
        reward: float,
        value: float,
        global_state: np.ndarray,
        done: bool,
        agent_id: int,
    ):
        self.observations.append(obs)
        self.node_features.append(node_features)
        self.adjacencies.append(adj)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.global_states.append(global_state)
        self.dones.append(done)
        self.agent_ids.append(agent_id)

    def compute_gae(
        self,
        last_value: float,
        gamma: float = None,
        lam: float = None,
    ):
        """Compute Generalized Advantage Estimation (GAE).

        A_t = Σ_{l=0}^{T-t} (γλ)^l δ_{t+l}
        where δ_t = r_t + γ V(s_{t+1}) - V(s_t)

        Also computes returns: R_t = A_t + V(s_t)
        """
        gamma = gamma or config.PPO_GAMMA
        lam = lam or config.PPO_LAMBDA_GAE

        T = len(self.rewards)
        self.advantages = np.zeros(T, dtype=np.float32)
        self.returns = np.zeros(T, dtype=np.float32)

        gae = 0.0
        next_value = last_value

        for t in reversed(range(T)):
            mask = 1.0 - float(self.dones[t])
            delta = (
                self.rewards[t]
                + gamma * next_value * mask
                - self.values[t]
            )
            gae = delta + gamma * lam * mask * gae
            self.advantages[t] = gae
            self.returns[t] = gae + self.values[t]
            next_value = self.values[t]

    def get_batches(self, minibatch_size: int = None):
        """Generate shuffled minibatches for PPO updates.

        Yields dicts of tensors for each minibatch.
        """
        minibatch_size = minibatch_size or config.PPO_MINIBATCH_SIZE
        T = len(self.rewards)
        indices = np.arange(T)
        np.random.shuffle(indices)

        for start in range(0, T, minibatch_size):
            end = min(start + minibatch_size, T)
            batch_idx = indices[start:end]

            yield {
                "obs": tf.constant(
                    np.array([self.observations[i] for i in batch_idx]),
                    dtype=tf.float32,
                ),
                "node_features": tf.constant(
                    np.array([self.node_features[i] for i in batch_idx]),
                    dtype=tf.float32,
                ),
                "adj": tf.constant(
                    np.array([self.adjacencies[i] for i in batch_idx]),
                    dtype=tf.float32,
                ),
                "actions": tf.constant(
                    np.array([self.actions[i] for i in batch_idx]),
                    dtype=tf.int32,
                ),
                "old_log_probs": tf.constant(
                    np.array([self.log_probs[i] for i in batch_idx]),
                    dtype=tf.float32,
                ),
                "advantages": tf.constant(
                    self.advantages[batch_idx], dtype=tf.float32,
                ),
                "returns": tf.constant(
                    self.returns[batch_idx], dtype=tf.float32,
                ),
                "global_states": tf.constant(
                    np.array([self.global_states[i] for i in batch_idx]),
                    dtype=tf.float32,
                ),
                "agent_ids": [self.agent_ids[i] for i in batch_idx],
            }

    def clear(self):
        self.__init__()


class GATMAPPOAgent:
    """GAT-MAPPO agent implementing CTDE multi-agent PPO.

    Manages shared policy and value networks for all agents. Each agent
    uses the same policy network (parameter sharing) but receives different
    local observations and GAT embeddings based on its position in the graph.

    Args:
        num_agents: Number of agents (service stations).
        obs_dim: Local observation dimension per agent.
        action_dim: Number of discrete actions per agent.
        state_dim: Global state dimension for centralized critic.
        lr_actor: Actor learning rate.
        lr_critic: Critic learning rate.
        clip_epsilon: PPO clipping parameter ε.
        entropy_coeff: Entropy bonus coefficient.
        value_coeff: Value loss coefficient.
        max_grad_norm: Gradient clipping norm.
        ppo_epochs: Number of PPO update epochs per batch.
    """

    def __init__(
        self,
        num_agents: int = None,
        obs_dim: int = None,
        action_dim: int = None,
        state_dim: int = None,
        lr_actor: float = None,
        lr_critic: float = None,
        clip_epsilon: float = None,
        entropy_coeff: float = None,
        value_coeff: float = None,
        max_grad_norm: float = None,
        ppo_epochs: int = None,
    ):
        self.num_agents = num_agents or config.NUM_STATIONS
        self.obs_dim = obs_dim or config.POLICY_OBS_DIM
        self.action_dim = action_dim or config.POLICY_ACTION_DIM
        self.state_dim = state_dim or config.VALUE_STATE_DIM
        self.clip_epsilon = clip_epsilon or config.PPO_CLIP_EPSILON
        self.entropy_coeff = entropy_coeff or config.PPO_ENTROPY_COEFF
        self.value_coeff = value_coeff or config.PPO_VALUE_COEFF
        self.max_grad_norm = max_grad_norm or config.PPO_MAX_GRAD_NORM
        self.ppo_epochs = ppo_epochs or config.PPO_EPOCHS

        # Shared policy network (all agents share parameters)
        self.policy = PolicyNetwork(
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            num_agents=self.num_agents,
        )
        # Centralized value network
        self.critic = ValueNetwork(state_dim=self.state_dim)

        # Optimizers
        self.actor_optimizer = tf.keras.optimizers.Adam(
            learning_rate=lr_actor or config.PPO_LR_ACTOR,
        )
        self.critic_optimizer = tf.keras.optimizers.Adam(
            learning_rate=lr_critic or config.PPO_LR_CRITIC,
        )

        # Per-agent rollout buffers
        self.buffers = [RolloutBuffer() for _ in range(self.num_agents)]

        # Training metrics
        self.train_info = {}

    def select_actions(
        self,
        observations: np.ndarray,
        node_features: np.ndarray,
        adj: np.ndarray,
        global_state: np.ndarray,
    ) -> Dict:
        """Select actions for all agents given current state.

        Args:
            observations: (num_agents, obs_dim)
            node_features: (num_agents, feature_dim)
            adj: (num_agents, num_agents)
            global_state: (state_dim,)

        Returns:
            Dict with: actions, log_probs, values (arrays of shape (num_agents,))
        """
        actions = np.zeros(self.num_agents, dtype=int)
        log_probs = np.zeros(self.num_agents)

        # Add batch dimension
        nf_batch = np.expand_dims(node_features, axis=0)  # (1, N, F)
        adj_batch = np.expand_dims(adj, axis=0)            # (1, N, N)
        gs_batch = np.expand_dims(global_state, axis=0)    # (1, state_dim)

        # Centralized value estimate
        value = self.critic.get_value(
            tf.constant(gs_batch, dtype=tf.float32)
        ).numpy()[0]

        for i in range(self.num_agents):
            obs_batch = np.expand_dims(observations[i], axis=0)  # (1, obs_dim)
            inputs = {
                "obs": tf.constant(obs_batch, dtype=tf.float32),
                "node_features": tf.constant(nf_batch, dtype=tf.float32),
                "adj": tf.constant(adj_batch, dtype=tf.float32),
                "agent_id": i,
            }
            action, log_prob = self.policy.sample_action(inputs)
            actions[i] = action.numpy()[0]
            log_probs[i] = log_prob.numpy()[0]

        return {
            "actions": actions,
            "log_probs": log_probs,
            "value": value,
        }

    def store_transition(
        self,
        agent_id: int,
        obs: np.ndarray,
        node_features: np.ndarray,
        adj: np.ndarray,
        action: int,
        log_prob: float,
        reward: float,
        value: float,
        global_state: np.ndarray,
        done: bool,
    ):
        """Store a single transition for one agent."""
        self.buffers[agent_id].add(
            obs=obs,
            node_features=node_features,
            adj=adj,
            action=action,
            log_prob=log_prob,
            reward=reward,
            value=value,
            global_state=global_state,
            done=done,
            agent_id=agent_id,
        )

    def update(self, last_values: Optional[np.ndarray] = None) -> Dict:
        """Run PPO update using collected trajectories from all agents.

        Args:
            last_values: (num_agents,) — bootstrap values for GAE.
                         Defaults to zeros if episodes ended.

        Returns:
            Dict of training metrics.
        """
        if last_values is None:
            last_values = np.zeros(self.num_agents)

        # Compute GAE for each agent's buffer
        for i in range(self.num_agents):
            if len(self.buffers[i].rewards) > 0:
                self.buffers[i].compute_gae(last_values[i])

        # Merge all agent buffers into one combined buffer
        combined = RolloutBuffer()
        for i in range(self.num_agents):
            buf = self.buffers[i]
            if len(buf.rewards) == 0:
                continue
            combined.observations.extend(buf.observations)
            combined.node_features.extend(buf.node_features)
            combined.adjacencies.extend(buf.adjacencies)
            combined.actions.extend(buf.actions)
            combined.log_probs.extend(buf.log_probs)
            combined.rewards.extend(buf.rewards)
            combined.values.extend(buf.values)
            combined.global_states.extend(buf.global_states)
            combined.dones.extend(buf.dones)
            combined.agent_ids.extend(buf.agent_ids)
            if hasattr(buf, "advantages"):
                if not hasattr(combined, "_adv_list"):
                    combined._adv_list = []
                    combined._ret_list = []
                combined._adv_list.extend(buf.advantages.tolist())
                combined._ret_list.extend(buf.returns.tolist())

        if len(combined.rewards) == 0:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        # Set combined advantages/returns
        combined.advantages = np.array(combined._adv_list, dtype=np.float32)
        combined.returns = np.array(combined._ret_list, dtype=np.float32)

        # Normalize advantages
        adv_mean = np.mean(combined.advantages)
        adv_std = np.std(combined.advantages) + 1e-8
        combined.advantages = (combined.advantages - adv_mean) / adv_std

        # PPO update epochs
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        num_updates = 0

        for epoch in range(self.ppo_epochs):
            for batch in combined.get_batches():
                p_loss, v_loss, ent = self._update_step(batch)
                total_policy_loss += p_loss
                total_value_loss += v_loss
                total_entropy += ent
                num_updates += 1

        # Clear buffers
        for buf in self.buffers:
            buf.clear()

        n = max(num_updates, 1)
        self.train_info = {
            "policy_loss": total_policy_loss / n,
            "value_loss": total_value_loss / n,
            "entropy": total_entropy / n,
        }
        return self.train_info

    @tf.function
    def _ppo_loss(
        self,
        obs, node_features, adj, agent_ids_tensor,
        actions, old_log_probs, advantages,
    ):
        """Compute clipped PPO policy loss and entropy."""
        batch_size = tf.shape(obs)[0]
        total_policy_loss = 0.0
        total_entropy = 0.0

        for idx in tf.range(batch_size):
            inp = {
                "obs": obs[idx:idx+1],
                "node_features": node_features[idx:idx+1],
                "adj": adj[idx:idx+1],
                "agent_id": agent_ids_tensor[idx],
            }
            logits = self.policy(inp, training=True)
            log_probs_all = tf.nn.log_softmax(logits, axis=-1)
            new_log_prob = log_probs_all[0, actions[idx]]

            ratio = tf.exp(new_log_prob - old_log_probs[idx])
            clipped_ratio = tf.clip_by_value(
                ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon
            )
            adv = advantages[idx]
            surr1 = ratio * adv
            surr2 = clipped_ratio * adv
            total_policy_loss += -tf.minimum(surr1, surr2)

            probs = tf.nn.softmax(logits, axis=-1)
            total_entropy += -tf.reduce_sum(probs * log_probs_all)

        return total_policy_loss / tf.cast(batch_size, tf.float32), \
               total_entropy / tf.cast(batch_size, tf.float32)

    def _update_step(self, batch: Dict):
        """Single PPO update step on a minibatch."""
        obs = batch["obs"]
        node_features = batch["node_features"]
        adj = batch["adj"]
        actions = batch["actions"]
        old_log_probs = batch["old_log_probs"]
        advantages = batch["advantages"]
        returns = batch["returns"]
        global_states = batch["global_states"]
        agent_ids = batch["agent_ids"]

        agent_ids_tensor = tf.constant(agent_ids, dtype=tf.int32)

        # --- Actor update ---
        with tf.GradientTape() as tape:
            batch_size = tf.shape(obs)[0]
            policy_losses = []
            entropies = []

            for idx in range(obs.shape[0]):
                inp = {
                    "obs": obs[idx:idx+1],
                    "node_features": node_features[idx:idx+1],
                    "adj": adj[idx:idx+1],
                    "agent_id": int(agent_ids[idx]),
                }
                logits = self.policy(inp, training=True)
                log_probs_all = tf.nn.log_softmax(logits, axis=-1)
                new_log_prob = log_probs_all[0, actions[idx]]

                ratio = tf.exp(new_log_prob - old_log_probs[idx])
                clipped_ratio = tf.clip_by_value(
                    ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon
                )
                adv = advantages[idx]
                surr1 = ratio * adv
                surr2 = clipped_ratio * adv
                policy_losses.append(-tf.minimum(surr1, surr2))

                probs = tf.nn.softmax(logits, axis=-1)
                entropies.append(-tf.reduce_sum(probs * log_probs_all))

            policy_loss = tf.reduce_mean(tf.stack(policy_losses))
            entropy = tf.reduce_mean(tf.stack(entropies))
            actor_loss = policy_loss - self.entropy_coeff * entropy

        actor_grads = tape.gradient(actor_loss, self.policy.trainable_variables)
        if self.max_grad_norm > 0:
            actor_grads, _ = tf.clip_by_global_norm(actor_grads, self.max_grad_norm)
        self.actor_optimizer.apply_gradients(
            zip(actor_grads, self.policy.trainable_variables)
        )

        # --- Critic update ---
        with tf.GradientTape() as tape:
            values = self.critic.get_value(global_states, training=True)
            value_loss = self.value_coeff * tf.reduce_mean(
                tf.square(values - returns)
            )

        critic_grads = tape.gradient(value_loss, self.critic.trainable_variables)
        if self.max_grad_norm > 0:
            critic_grads, _ = tf.clip_by_global_norm(critic_grads, self.max_grad_norm)
        self.critic_optimizer.apply_gradients(
            zip(critic_grads, self.critic.trainable_variables)
        )

        return (
            float(policy_loss.numpy()),
            float(value_loss.numpy()),
            float(entropy.numpy()),
        )
