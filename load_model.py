import os
from tensorflow.keras import layers, Model
from tensorflow.keras.layers import (
    Dense, Dropout, LayerNormalization, MultiHeadAttention, Conv1D, Add,
    Multiply, Lambda, Activation, DepthwiseConv1D, BatchNormalization,
)

from target_classes import TARGET_CLASSES

INPUT_SHAPE = (172, 128, 1)
NUM_CLASSES = len(TARGET_CLASSES)


def branchformer_block(x, head_size, num_heads, ff_dim, dropout=0.1, kernel_size=31, block_idx=0):
    prefix = f"branchformer{block_idx}"

    ff1 = Dense(ff_dim, activation='relu', name=f"{prefix}_ff1_dense1")(x)
    ff1 = Dropout(dropout, name=f"{prefix}_ff1_dropout")(ff1)
    ff1 = Dense(x.shape[-1], name=f"{prefix}_ff1_dense2")(ff1)
    x = Add(name=f"{prefix}_ff1_add")([x, Lambda(lambda z: 0.5 * z)(ff1)])

    x_ln_attn = LayerNormalization(epsilon=1e-6, name=f"{prefix}_attn_ln")(x)
    attn_out = MultiHeadAttention(
        num_heads=num_heads,
        key_dim=head_size,
        dropout=dropout,
        name=f"{prefix}_attn",
    )(x_ln_attn, x_ln_attn)
    attn_out = Dropout(dropout, name=f"{prefix}_attn_dropout")(attn_out)

    conv_input = LayerNormalization(epsilon=1e-6, name=f"{prefix}_conv_ln")(x)
    conv_pw = Conv1D(filters=2 * x.shape[-1], kernel_size=1, padding='same', name=f"{prefix}_conv_pw1")(conv_input)
    conv_u = Lambda(lambda z: z[:, :, :x.shape[-1]], name=f"{prefix}_glu_u")(conv_pw)
    conv_v = Lambda(lambda z: z[:, :, x.shape[-1]:], name=f"{prefix}_glu_v")(conv_pw)
    conv_v = Activation("sigmoid", name=f"{prefix}_glu_sigmoid")(conv_v)
    conv_glu = Multiply(name=f"{prefix}_glu_out")([conv_u, conv_v])

    conv_dw = DepthwiseConv1D(kernel_size=kernel_size, padding='same', name=f"{prefix}_depthwise")(conv_glu)
    conv_dw = BatchNormalization(name=f"{prefix}_dw_bn")(conv_dw)
    conv_dw = Activation('swish', name=f"{prefix}_swish")(conv_dw)
    conv_out = Conv1D(filters=x.shape[-1], kernel_size=1, padding='same', name=f"{prefix}_conv_pw2")(conv_dw)
    conv_out = Dropout(dropout, name=f"{prefix}_conv_dropout")(conv_out)

    merged = Add(name=f"{prefix}_merge")([attn_out, conv_out])
    x = Add(name=f"{prefix}_residual_merge")([x, merged])

    ff2 = Dense(ff_dim, activation='relu', name=f"{prefix}_ff2_dense1")(x)
    ff2 = Dropout(dropout, name=f"{prefix}_ff2_dropout")(ff2)
    ff2 = Dense(x.shape[-1], name=f"{prefix}_ff2_dense2")(ff2)
    x = Add(name=f"{prefix}_ff2_add")([x, Lambda(lambda z: 0.5 * z)(ff2)])

    x = LayerNormalization(epsilon=1e-6, name=f"{prefix}_ln_out")(x)
    return x


class PositionalEmbedding(layers.Layer):
    def __init__(self, sequence_length, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.pos_emb = self.add_weight(
            shape=(1, sequence_length, embed_dim),
            initializer="glorot_uniform",
            trainable=True,
            name="pos_embedding",
        )

    def call(self, x):
        return x + self.pos_emb


def build_branchformer_model(
    input_shape=(172, 128, 1),
    num_layers=2,
    head_size=32,
    num_heads=4,
    ff_dim=256,
    dropout_rate=0.2,
    fnn_units=(256,),
    num_classes=NUM_CLASSES,
    conv_filters=64,
):
    spec_input = layers.Input(shape=input_shape, name='spectrogram_input')
    x = layers.Normalization(name='input_norm')(spec_input)

    x = layers.Conv2D(conv_filters, (3, 3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Conv2D(conv_filters, (3, 3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Conv2D(conv_filters, (3, 3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D(pool_size=(1, 2))(x)

    new_time_dim = x.shape[1]
    x = layers.Reshape((new_time_dim, -1), name='reshape_to_sequence')(x)
    d_model = head_size * num_heads
    x = layers.Dense(d_model, name='branchformer_projection')(x)
    x = PositionalEmbedding(new_time_dim, d_model)(x)

    for i in range(num_layers):
        x = branchformer_block(
            x, head_size=head_size, num_heads=num_heads,
            ff_dim=ff_dim, dropout=dropout_rate, block_idx=i,
        )

    avg_p = layers.GlobalAveragePooling1D(name='avg_pool')(x)
    max_p = layers.GlobalMaxPooling1D(name='max_pool')(x)
    x = layers.Concatenate(name='hybrid_pooling')([avg_p, max_p])
    x = layers.Dense(fnn_units[0], activation='relu')(x)
    x = layers.Dropout(dropout_rate)(x)
    output = layers.Dense(num_classes, activation='sigmoid', name='classifier_output')(x)
    return Model(inputs=spec_input, outputs=output)


def get_model(weights_path="best_model.weights.h5"):
    """Build model and load weights. Returns the Keras Model."""
    model = build_branchformer_model(
        input_shape=INPUT_SHAPE,
        num_layers=2,
        head_size=64,
        num_heads=8,
        ff_dim=512,
        dropout_rate=0.1,
        fnn_units=[256],
        num_classes=NUM_CLASSES,
        conv_filters=64,
    )
    if os.path.exists(weights_path):
        model.load_weights(weights_path)
        print(f"Loaded weights from {weights_path}")
    else:
        raise FileNotFoundError(f"Weights not found: {weights_path}")
    return model
