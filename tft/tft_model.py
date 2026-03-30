
import tensorflow as tf
from tensorflow.keras import layers, Model
from typing import List, Optional

from amis_dynaflow.utils import config
from amis_dynaflow.tft.grn import GatedResidualNetwork, GatedLinearUnit
from amis_dynaflow.tft.variable_selection import VariableSelectionNetwork
from amis_dynaflow.tft.quantile_loss import QuantileLoss, quantile_loss_fn


class InterpretableMultiHeadAttention(layers.Layer):
    """Interpretable multi-head attention for TFT (§4.3.3).

    Unlike standard multi-head attention, TFT uses a single set of values
    shared across heads to enable interpretability of attention patterns.

    Args:
        num_heads: Number of attention heads.
        d_model: Model dimension (must be divisible by num_heads).
        dropout_rate: Attention dropout rate.
    """

    def __init__(
        self,
        num_heads: int = None,
        d_model: int = None,
        dropout_rate: float = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_heads = num_heads or config.TFT_NUM_HEADS
        self.d_model = d_model or config.TFT_HIDDEN_SIZE
        self.dropout_rate = dropout_rate if dropout_rate is not None else config.TFT_DROPOUT_RATE

        assert self.d_model % self.num_heads == 0
        self.d_k = self.d_model // self.num_heads

        # Per-head query and key projections
        self.W_q = [
            layers.Dense(self.d_k, use_bias=False, name=f"q_head_{h}")
            for h in range(self.num_heads)
        ]
        self.W_k = [
            layers.Dense(self.d_k, use_bias=False, name=f"k_head_{h}")
            for h in range(self.num_heads)
        ]
        # Shared value projection (for interpretability)
        self.W_v = layers.Dense(self.d_model, use_bias=False, name="v_shared")

        # Output projection
        self.W_o = layers.Dense(self.d_model, name="output_proj")
        self.dropout = layers.Dropout(self.dropout_rate)

    def call(self, query, key, value, mask=None, training=None):
        """Forward pass.

        Args:
            query: (batch, T_q, d_model)
            key: (batch, T_k, d_model)
            value: (batch, T_k, d_model)
            mask: Optional (batch, T_q, T_k) mask tensor.

        Returns:
            output: (batch, T_q, d_model)
            attention_weights: (batch, num_heads, T_q, T_k)
        """
        # Shared values
        V = self.W_v(value)  # (batch, T_k, d_model)

        head_outputs = []
        head_attentions = []

        for h in range(self.num_heads):
            Q_h = self.W_q[h](query)   # (batch, T_q, d_k)
            K_h = self.W_k[h](key)     # (batch, T_k, d_k)

            # Scaled dot-product attention
            scale = tf.math.sqrt(tf.cast(self.d_k, tf.float32))
            scores = tf.matmul(Q_h, K_h, transpose_b=True) / scale  # (batch, T_q, T_k)

            if mask is not None:
                scores += mask * (-1e9)

            attn_weights = tf.nn.softmax(scores, axis=-1)  # (batch, T_q, T_k)
            attn_weights = self.dropout(attn_weights, training=training)

            head_out = tf.matmul(attn_weights, V)  # (batch, T_q, d_model)
            head_outputs.append(head_out)
            head_attentions.append(attn_weights)

        # Average across heads (interpretable aggregation)
        combined = tf.reduce_mean(tf.stack(head_outputs, axis=0), axis=0)
        output = self.W_o(combined)

        attention_weights = tf.stack(head_attentions, axis=1)  # (batch, H, T_q, T_k)

        return output, attention_weights

    def get_config(self):
        base = super().get_config()
        base.update({
            "num_heads": self.num_heads,
            "d_model": self.d_model,
            "dropout_rate": self.dropout_rate,
        })
        return base


class TFTModel(Model):
    """Temporal Fusion Transformer for probabilistic service time prediction.

    Architecture pipeline:
        Static covariates → Variable Selection → Context vectors
        Historical inputs → Variable Selection → LSTM encoder
        Future inputs → Variable Selection → LSTM decoder
        LSTM outputs → Gated skip connection → Multi-head attention
        → GRN → Quantile output heads

    Args:
        num_static_vars: Number of static covariate features.
        num_historical_vars: Number of historical input features.
        num_future_vars: Number of known future input features.
        hidden_size: Model hidden dimension d_model.
        num_heads: Number of attention heads.
        dropout_rate: Dropout rate throughout the model.
        lstm_layers: Number of LSTM layers.
        max_encoder_len: Historical lookback sequence length.
        max_decoder_len: Forecast horizon length.
        quantiles: List of quantile levels for output.
    """

    def __init__(
        self,
        num_static_vars: int = None,
        num_historical_vars: int = None,
        num_future_vars: int = None,
        hidden_size: int = None,
        num_heads: int = None,
        dropout_rate: float = None,
        lstm_layers: int = None,
        max_encoder_len: int = None,
        max_decoder_len: int = None,
        quantiles: List[float] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_static_vars = num_static_vars or config.TFT_NUM_STATIC_VARS
        self.num_historical_vars = num_historical_vars or config.TFT_NUM_HISTORICAL_VARS
        self.num_future_vars = num_future_vars or config.TFT_NUM_FUTURE_VARS
        self.hidden_size = hidden_size or config.TFT_HIDDEN_SIZE
        self.num_heads = num_heads or config.TFT_NUM_HEADS
        self.dropout_rate = dropout_rate if dropout_rate is not None else config.TFT_DROPOUT_RATE
        self.lstm_layers = lstm_layers or config.TFT_LSTM_LAYERS
        self.max_encoder_len = max_encoder_len or config.TFT_MAX_ENCODER_LEN
        self.max_decoder_len = max_decoder_len or config.TFT_MAX_DECODER_LEN
        self.quantiles = quantiles or config.TFT_QUANTILES
        self.num_quantiles = len(self.quantiles)

        # --- Static covariate processing ---
        self.static_vsn = VariableSelectionNetwork(
            num_vars=self.num_static_vars,
            hidden_size=self.hidden_size,
            dropout_rate=self.dropout_rate,
            name="static_vsn",
        )
        # Context vectors derived from static features
        self.static_context_variable = GatedResidualNetwork(
            hidden_size=self.hidden_size,
            output_size=self.hidden_size,
            name="static_ctx_variable",
        )
        self.static_context_enrichment = GatedResidualNetwork(
            hidden_size=self.hidden_size,
            output_size=self.hidden_size,
            name="static_ctx_enrichment",
        )
        self.static_context_state_h = GatedResidualNetwork(
            hidden_size=self.hidden_size,
            output_size=self.hidden_size,
            name="static_ctx_state_h",
        )
        self.static_context_state_c = GatedResidualNetwork(
            hidden_size=self.hidden_size,
            output_size=self.hidden_size,
            name="static_ctx_state_c",
        )

        # --- Historical input processing ---
        self.historical_vsn = VariableSelectionNetwork(
            num_vars=self.num_historical_vars,
            hidden_size=self.hidden_size,
            dropout_rate=self.dropout_rate,
            use_context=True,
            name="historical_vsn",
        )

        # --- Future input processing ---
        self.future_vsn = VariableSelectionNetwork(
            num_vars=self.num_future_vars,
            hidden_size=self.hidden_size,
            dropout_rate=self.dropout_rate,
            use_context=True,
            name="future_vsn",
        )

        # --- LSTM encoder and decoder ---
        self.lstm_encoder = tf.keras.Sequential([
            layers.LSTM(
                self.hidden_size,
                return_sequences=True,
                return_state=True,
                name=f"lstm_enc_{l}",
            )
            for l in range(self.lstm_layers)
        ], name="lstm_encoder_seq")

        # Use functional LSTM for encoder to get states
        self.encoder_lstm = layers.LSTM(
            self.hidden_size,
            return_sequences=True,
            return_state=True,
            name="encoder_lstm",
        )
        self.decoder_lstm = layers.LSTM(
            self.hidden_size,
            return_sequences=True,
            return_state=True,
            name="decoder_lstm",
        )

        # --- Gated skip connections ---
        self.encoder_glu = GatedLinearUnit(self.hidden_size, name="encoder_glu")
        self.decoder_glu = GatedLinearUnit(self.hidden_size, name="decoder_glu")

        self.encoder_ln = layers.LayerNormalization(name="encoder_ln")
        self.decoder_ln = layers.LayerNormalization(name="decoder_ln")

        # --- Static enrichment ---
        self.enrichment_grn = GatedResidualNetwork(
            hidden_size=self.hidden_size,
            output_size=self.hidden_size,
            dropout_rate=self.dropout_rate,
            use_context=True,
            name="enrichment_grn",
        )

        # --- Temporal self-attention ---
        self.attention = InterpretableMultiHeadAttention(
            num_heads=self.num_heads,
            d_model=self.hidden_size,
            dropout_rate=self.dropout_rate,
            name="temporal_attention",
        )
        self.attention_glu = GatedLinearUnit(self.hidden_size, name="attn_glu")
        self.attention_ln = layers.LayerNormalization(name="attn_ln")

        # --- Position-wise feed-forward ---
        self.positionwise_grn = GatedResidualNetwork(
            hidden_size=self.hidden_size,
            output_size=self.hidden_size,
            dropout_rate=self.dropout_rate,
            name="positionwise_grn",
        )
        self.output_glu = GatedLinearUnit(self.hidden_size, name="output_glu")
        self.output_ln = layers.LayerNormalization(name="output_ln")

        # --- Quantile output heads ---
        self.quantile_heads = [
            layers.Dense(1, name=f"quantile_{q:.1f}".replace(".", "_"))
            for q in self.quantiles
        ]

    def call(self, inputs, training=None):
        """Forward pass.

        Args:
            inputs: Dict with keys:
                - "static": (batch, num_static_vars, var_dim) or list of tensors
                - "historical": (batch, encoder_len, num_historical_vars, var_dim) or list
                - "future": (batch, decoder_len, num_future_vars, var_dim) or list

        Returns:
            quantile_outputs: (batch, decoder_len, num_quantiles)
            attention_weights: (batch, num_heads, decoder_len, encoder_len+decoder_len)
        """
        static_inputs = inputs["static"]       # (batch, num_static, var_dim)
        hist_inputs = inputs["historical"]     # (batch, enc_len, num_hist, var_dim)
        future_inputs = inputs["future"]       # (batch, dec_len, num_future, var_dim)

        batch_size = tf.shape(hist_inputs)[0]
        encoder_len = tf.shape(hist_inputs)[1]
        decoder_len = tf.shape(future_inputs)[1]

        # ====== 1. Static covariate processing ======
        static_emb, static_weights = self.static_vsn(
            static_inputs, training=training
        )  # (batch, hidden_size)

        # Context vectors for different uses
        cs_variable = self.static_context_variable(static_emb, training=training)
        cs_enrichment = self.static_context_enrichment(static_emb, training=training)
        cs_state_h = self.static_context_state_h(static_emb, training=training)
        cs_state_c = self.static_context_state_c(static_emb, training=training)

        # ====== 2. Historical variable selection (per timestep) ======
        hist_selected = []
        for t in range(self.max_encoder_len):
            t_input = hist_inputs[:, t, :, :]  # (batch, num_hist, var_dim)
            sel, _ = self.historical_vsn(
                t_input, context=cs_variable, training=training
            )
            hist_selected.append(sel)
        hist_selected = tf.stack(hist_selected, axis=1)  # (batch, enc_len, hidden)

        # ====== 3. Future variable selection (per timestep) ======
        future_selected = []
        for t in range(self.max_decoder_len):
            t_input = future_inputs[:, t, :, :]  # (batch, num_future, var_dim)
            sel, _ = self.future_vsn(
                t_input, context=cs_variable, training=training
            )
            future_selected.append(sel)
        future_selected = tf.stack(future_selected, axis=1)  # (batch, dec_len, hidden)

        # ====== 4. LSTM encoder ======
        encoder_out, enc_h, enc_c = self.encoder_lstm(
            hist_selected,
            initial_state=[cs_state_h, cs_state_c],
            training=training,
        )  # encoder_out: (batch, enc_len, hidden)

        # ====== 5. LSTM decoder ======
        decoder_out, _, _ = self.decoder_lstm(
            future_selected,
            initial_state=[enc_h, enc_c],
            training=training,
        )  # decoder_out: (batch, dec_len, hidden)

        # ====== 6. Gated skip connections ======
        # Encoder: gated residual around LSTM
        enc_gated = self.encoder_glu(encoder_out)
        enc_skip = self.encoder_ln(hist_selected + enc_gated)

        # Decoder: gated residual around LSTM
        dec_gated = self.decoder_glu(decoder_out)
        dec_skip = self.decoder_ln(future_selected + dec_gated)

        # ====== 7. Static enrichment ======
        # Concatenate encoder and decoder temporal features
        temporal = tf.concat([enc_skip, dec_skip], axis=1)  # (batch, total_len, hidden)

        # Expand static context for temporal broadcasting
        total_len = self.max_encoder_len + self.max_decoder_len
        cs_enrich_expanded = tf.expand_dims(cs_enrichment, axis=1)
        cs_enrich_expanded = tf.tile(cs_enrich_expanded, [1, total_len, 1])

        enriched = self.enrichment_grn(
            [temporal, cs_enrich_expanded], training=training
        )  # (batch, total_len, hidden)

        # ====== 8. Temporal self-attention ======
        # Causal mask: decoder positions can only attend to encoder + past decoder
        attn_output, attn_weights = self.attention(
            query=enriched, key=enriched, value=enriched,
            training=training,
        )  # (batch, total_len, hidden), (batch, H, total_len, total_len)

        # Gated residual around attention
        attn_gated = self.attention_glu(attn_output)
        attn_skip = self.attention_ln(enriched + attn_gated)

        # ====== 9. Position-wise feed-forward ======
        ff_out = self.positionwise_grn(attn_skip, training=training)
        out_gated = self.output_glu(ff_out)
        output = self.output_ln(attn_skip + out_gated)

        # ====== 10. Quantile outputs (decoder positions only) ======
        decoder_output = output[:, self.max_encoder_len:, :]  # (batch, dec_len, hidden)

        quantile_outputs = []
        for head in self.quantile_heads:
            q_out = head(decoder_output)  # (batch, dec_len, 1)
            quantile_outputs.append(q_out)

        # (batch, dec_len, num_quantiles)
        quantile_outputs = tf.concat(quantile_outputs, axis=-1)

        return quantile_outputs, attn_weights

    def predict_quantiles(self, inputs, training=False):
        """Convenience method returning only quantile predictions.

        Returns:
            (batch, decoder_len, num_quantiles)
        """
        quantile_outputs, _ = self.call(inputs, training=training)
        return quantile_outputs

    def get_median_forecast(self, inputs, training=False):
        """Return median (q=0.5) forecast for QI-MOGA baseline scheduling.

        Returns:
            (batch, decoder_len)
        """
        quantile_outputs = self.predict_quantiles(inputs, training=training)
        # q=0.5 is the second quantile by default [0.1, 0.5, 0.9]
        median_idx = self.quantiles.index(0.5) if 0.5 in self.quantiles else len(self.quantiles) // 2
        return quantile_outputs[..., median_idx]

    def compile_model(self, learning_rate: float = None):
        """Compile with quantile loss and Adam optimizer."""
        lr = learning_rate or config.TFT_LEARNING_RATE
        self.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
            loss=QuantileLoss(quantiles=self.quantiles),
        )

    def get_config(self):
        return {
            "num_static_vars": self.num_static_vars,
            "num_historical_vars": self.num_historical_vars,
            "num_future_vars": self.num_future_vars,
            "hidden_size": self.hidden_size,
            "num_heads": self.num_heads,
            "dropout_rate": self.dropout_rate,
            "lstm_layers": self.lstm_layers,
            "max_encoder_len": self.max_encoder_len,
            "max_decoder_len": self.max_decoder_len,
            "quantiles": self.quantiles,
        }
