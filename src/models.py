"""Model definitions. Every model takes raw pixels (float32 in [0, 255]) and outputs 2 logits (no softmax)."""
import os

import tf_keras as keras


def _fix_windows_h5_paths():
    """tf_keras (2.21) builds the paths inside .keras / .weights.h5 files with tf.io.gfile.join, which uses '\\' on
    Windows, so nested layers are not found when loading there (and would be saved under wrong names). Normalize
    the separators of the H5 weight store. No effect on Linux (Colab)."""
    if os.name != 'nt':
        return
    from tf_keras.src.saving import saving_lib
    store = saving_lib.H5IOStore
    if getattr(store, '_slash_fix', False):
        return
    for name in ('get', 'make'):
        orig = getattr(store, name)
        setattr(store, name, (lambda f: lambda self, path: f(self, path.replace('\\', '/')))(orig))
    store._slash_fix = True


_fix_windows_h5_paths()


def load_model(path):
    """keras.models.load_model that also works on Windows (see _fix_windows_h5_paths)."""
    return keras.models.load_model(path)


def build_teacher(input_size=160, alpha=1.0, dropout=0.2, weights='imagenet'):
    """MobileNetV2 (ImageNet) with a new 2-class head.

    The original ImageNet head is GlobalAveragePooling -> Dense(1000, softmax); it is replaced by
    GlobalAveragePooling -> Dropout -> Dense(2) logits. The backbone is always called with training=False, so its
    BatchNorm layers keep the ImageNet statistics also while fine-tuning.
    Returns (model, backbone).
    """
    inp = keras.Input((input_size, input_size, 3), name='image')
    x = keras.layers.Rescaling(1.0 / 127.5, offset=-1.0, name='scale_to_pm1')(inp)   # MobileNetV2 expects [-1, 1]
    backbone = keras.applications.MobileNetV2(input_shape=(input_size, input_size, 3), alpha=alpha,
                                              include_top=False, weights=weights)
    x = backbone(x, training=False)
    x = keras.layers.GlobalAveragePooling2D(name='gap')(x)
    x = keras.layers.Dropout(dropout, name='dropout')(x)
    out = keras.layers.Dense(2, dtype='float32', name='logits')(x)
    return keras.Model(inp, out, name=f'teacher_mobilenetv2_{alpha:g}_{input_size}'), backbone


EDGEDCNET9_STRIDES = (1, 2, 1, 2, 1, 2, 1, 2, 1)
EDGEDCNET9_CHANNELS = (6, 12, 12, 24, 24, 48, 48, 48, 48)


def build_edgedcnet9(input_size=96, output='sigmoid', dropout=0.1, input_scale=1.0 / 255.0, batchnorm=False,
                     head='maxpool', stem_filters=3, stem_pad=False, channels=EDGEDCNET9_CHANNELS,
                     strides=EDGEDCNET9_STRIDES, init='glorot', name=None):
    """EdgeDCNet9 exactly as in M. Grujev's repository (scripts/EdgeDCNet9.py, getEdgeDCNet9):

    Conv2D(3, 3x3, stride 2, valid, no bias) -> 9 x [ZeroPadding2D(1) -> DepthwiseConv2D 3x3 valid (stride 1,2,1,2,
    1,2,1,2,1) -> ReLU6 -> Conv2D 1x1 (6,12,12,24,24,48,48,48,48) -> ReLU6] -> MaxPool2D(3x3) -> Dropout(0.1)
    -> Flatten -> Dense(2). No BatchNorm, no biases in the convolutions, Keras default initializers.

    The original has no input preprocessing (the repo defines none); following our convention (raw pixels in
    [0, 255] enter the model) a Rescaling(1/255) layer is put in front. It has no weights.
    output: 'sigmoid' = original head (Dense(2, sigmoid), trained with binary CE on one-hot labels);
            'logits'  = Dense(2) without activation (softmax CE; needed for distillation).
    batchnorm: modification (not in the original): a BatchNormalization layer (Keras defaults) right after every
            convolution (stem, depthwise, pointwise), before the ReLU6 as in MobileNet. The convolutions keep
            use_bias=False (BN's beta is the bias). The INT8 converter folds each BN into the preceding
            convolution, so the deployed model gets one bias per conv output channel (+498 parameters) and no
            extra operations.
    head: 'maxpool' = original MaxPool2D(3x3) -> Dropout -> Flatten (at 96x96 the last map is 3x3, so this is a
            global max pool); 'gap' = modification: GlobalAveragePooling2D -> Dropout; 'gmp' = GlobalMaxPooling2D ->
            Dropout (same as 'maxpool' when the last map is 3x3, but independent of its size). No weights in any of
            them; the Dense layer has channels[-1] x 2 + 2 parameters.
    stem_filters: number of stem filters (original 3). More filters widen the stem output and the input of block 1
            (its depthwise conv and the input side of its 1x1 conv); all later layers are unchanged.
    stem_pad: modification: ZeroPadding2D(1) before the stem (valid conv), as in the blocks. 96x96 then gives a 48x48
            stem output instead of 47x47 (the valid stem never covers the last row/column); from block 2 on the
            sizes are the same (24, 12, 6, 3). No weights.
    channels: output channels of the 9 blocks' 1x1 convs (original 6,12,12,24,24,48,48,48,48). The Dense layer
            gets channels[-1] inputs.
    strides: strides of the 9 blocks' depthwise convs (original 1,2,1,2,1,2,1,2,1). Changing a 2 to 1 keeps a higher
            internal resolution from that block on (no weights change).
    init: 'glorot' = original (Keras default GlorotUniform in every layer); 'he' = modification: He (Kaiming)
            initialization, truncated normal with variance 2 / fan_in, for the stem, the 1x1 convs and the Dense
            layer (keras he_normal). For the depthwise convs the true fan_in is 9 (each output sees a 3x3 window of
            ONE channel), but Keras counts 9·C for a (3, 3, C, 1) kernel; there VarianceScaling(2, mode='fan_out')
            is used, whose fan_out = 9 x depth_multiplier = 9, i.e. variance 2 / 9 (He with the correct fan_in).
            BN layers keep their defaults (gamma 1, beta 0).
    """
    if len(channels) != len(strides):
        raise ValueError((channels, strides))
    if output not in ('sigmoid', 'logits'):
        raise ValueError(output)
    if head not in ('maxpool', 'gap', 'gmp'):
        raise ValueError(head)
    if init not in ('glorot', 'he'):
        raise ValueError(init)
    L = keras.layers
    if init == 'he':
        kinit = lambda: keras.initializers.VarianceScaling(2.0, 'fan_in', 'truncated_normal')      # = he_normal
        dwinit = lambda: keras.initializers.VarianceScaling(2.0, 'fan_out', 'truncated_normal')    # fan_out = 9
    else:
        kinit = dwinit = lambda: 'glorot_uniform'                                                   # Keras default

    def bn(x, layer_name):
        return L.BatchNormalization(name=layer_name)(x) if batchnorm else x

    inp = keras.Input((input_size, input_size, 3), name='image')
    x = L.Rescaling(input_scale, name='scale_input')(inp)
    if stem_pad:
        x = L.ZeroPadding2D(name='stem_pad')(x)
    x = L.Conv2D(stem_filters, 3, strides=2, padding='valid', use_bias=False, kernel_initializer=kinit(),
                 name='stem')(x)
    x = bn(x, 'stem_bn')
    for i, (s, c) in enumerate(zip(strides, channels), 1):
        x = L.ZeroPadding2D(name=f'b{i}_pad')(x)
        x = L.DepthwiseConv2D(3, strides=s, padding='valid', use_bias=False, depthwise_initializer=dwinit(),
                               name=f'b{i}_dw')(x)
        x = bn(x, f'b{i}_dw_bn')
        x = L.ReLU(6.0, name=f'b{i}_dw_relu6')(x)
        x = L.Conv2D(c, 1, padding='same', use_bias=False, kernel_initializer=kinit(), name=f'b{i}_pw')(x)
        x = bn(x, f'b{i}_pw_bn')
        x = L.ReLU(6.0, name=f'b{i}_pw_relu6')(x)
    if head == 'maxpool':
        x = L.MaxPool2D(3, name='maxpool')(x)
        x = L.Dropout(dropout, name='dropout')(x)
        x = L.Flatten(name='flatten')(x)
    else:
        x = (L.GlobalAveragePooling2D(name='gap') if head == 'gap' else L.GlobalMaxPooling2D(name='gmp'))(x)
        x = L.Dropout(dropout, name='dropout')(x)
    out = L.Dense(2, activation='sigmoid' if output == 'sigmoid' else None, dtype='float32', kernel_initializer=kinit(),
                  name='probs' if output == 'sigmoid' else 'logits')(x)
    return keras.Model(inp, out, name=name or f'edgedcnet9_{output}_{input_size}')


def unfuse_batchnorm(model):
    """Switches every BatchNormalization layer in `model` (recursively) to the non-fused implementation.

    Needed to fine-tune frozen-statistics BatchNorm (called with training=False) on the GPU with op determinism
    enabled: TF has no deterministic GPU kernel for the fused batch-norm gradient in inference mode
    (FusedBatchNormGradV3), while the non-fused version is plain element-wise math. The computed function is the
    same; only the kernel differs. Returns the number of layers changed.
    """
    n = 0
    for layer in model.submodules:
        if isinstance(layer, keras.layers.BatchNormalization) and layer.fused:
            layer.fused = False
            n += 1
    return n
