import tensorflow as tf
from tensorflow.keras import layers
from typing import List

from amis_dynaflow.utils import config


class QuantileLoss(tf.keras.losses.Loss):
    """Combined pinball loss across multiple quantile levels.

    Args:
        quantiles: List of quantile levels (e.g., [0.1, 0.5, 0.9]).
    """

    def __init__(self, quantiles: List[float] = None, **kwargs):
        super().__init__(**kwargs)
        self.quantiles = quantiles or config.TFT_QUANTILES

    def call(self, y_true, y_pred):
        """Compute combined quantile loss.

        Args:
            y_true: (batch, horizon) — true values.
            y_pred: (batch, horizon, num_quantiles) — predicted quantile values.

        Returns:
            Scalar loss averaged over all quantiles, timesteps, and batch.
        """
        num_quantiles = len(self.quantiles)
        losses = []

        for i, q in enumerate(self.quantiles):
            pred_q = y_pred[..., i]  # (batch, horizon)
            error = y_true - pred_q
            loss_q = tf.maximum(q * error, (q - 1.0) * error)
            losses.append(loss_q)

        # Stack and average: (batch, horizon, num_quantiles) → scalar
        all_losses = tf.stack(losses, axis=-1)
        return tf.reduce_mean(all_losses)

    def get_config(self):
        base = super().get_config()
        base["quantiles"] = self.quantiles
        return base


def quantile_loss_fn(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    quantiles: List[float] = None,
) -> tf.Tensor:
    """Functional interface for quantile loss.

    Args:
        y_true: (batch, horizon)
        y_pred: (batch, horizon, num_quantiles)
        quantiles: List of quantile levels.

    Returns:
        Scalar loss tensor.
    """
    quantiles = quantiles or config.TFT_QUANTILES
    losses = []
    for i, q in enumerate(quantiles):
        pred_q = y_pred[..., i]
        error = y_true - pred_q
        loss_q = tf.maximum(q * error, (q - 1.0) * error)
        losses.append(loss_q)
    return tf.reduce_mean(tf.stack(losses, axis=-1))
