"""Model definitions. Every model takes raw pixels (float32 in [0, 255]) and outputs 2 logits (no softmax)."""
import os

import numpy as np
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


def deploy_variant(model):
    """Deployment version of a trained chain-shaped model (EdgeDCNet9 family) with the same function and weights,
    without the operators that are slow on the ESP32-S3 but compute nothing the network needs (latency study
    2026-12-22, per-operator profile):

    * the input Rescaling(1/255) layer becomes an int8 MUL that maps every value to itself (input quantized as
      pixel - 128 at scale 1, MUL output at scale 1/255 with the same zero point) and costs ~9.6 ms on the board.
      It is folded into the first convolution: conv(s * x) = conv'(x) with kernel' = s * kernel (the bias is
      unchanged; ZeroPadding2D layers in between pad zeros in both domains). Only a Rescaling with offset 0.
    * GlobalMaxPooling2D (REDUCE_MAX, ~3.8 ms on 6x6x128) becomes MaxPool2D over the whole map + Flatten, and
      GlobalAveragePooling2D (MEAN) becomes AveragePooling2D over the whole map + Flatten - exactly the same values
      for a fixed input size, with fast ESP-NN kernels. The Flatten keeps the name of the replaced layer.

    Every other layer is cloned with its config and weights. Returns a new model; `model` is not changed.
    """
    L = keras.layers
    layers = model.layers
    for i in range(1, len(layers)):                     # a plain chain: every layer reads the previous one
        if layers[i].input is not layers[i - 1].output:
            raise ValueError(f'deploy_variant needs a chain-shaped model; {layers[i].name} breaks it')
    inp = keras.Input(model.input_shape[1:], name=layers[0].name)
    x, scale, weights = inp, None, {}
    for layer in layers[1:]:
        if isinstance(layer, L.Rescaling):
            if float(np.asarray(layer.offset)) != 0.0 or scale is not None:
                raise ValueError('only one Rescaling with offset 0 can be folded')
            scale = float(np.asarray(layer.scale))
            continue
        if isinstance(layer, (L.GlobalMaxPooling2D, L.GlobalAveragePooling2D)):
            h, w = layer.input_shape[1:3]
            pool = L.MaxPool2D if isinstance(layer, L.GlobalMaxPooling2D) else L.AveragePooling2D
            x = pool((h, w), name=f'{layer.name}_pool')(x)
            x = L.Flatten(dtype=layer.dtype, name=layer.name)(x)
            continue
        new = layer.__class__.from_config(layer.get_config())
        x = new(x)
        w = layer.get_weights()
        if scale is not None and w:
            if not isinstance(layer, L.Conv2D):
                raise ValueError(f'the Rescaling cannot be folded into {layer.name} ({type(layer).__name__})')
            w = [w[0] * scale] + w[1:]
            scale = None
        elif scale is not None and not isinstance(layer, L.ZeroPadding2D):
            raise ValueError(f'unexpected {type(layer).__name__} between the Rescaling and the first convolution')
        weights[new.name] = w
    out = keras.Model(inp, x, name=f'{model.name}_deploy')
    for layer in out.layers:
        if layer.name in weights and weights[layer.name]:
            layer.set_weights(weights[layer.name])
    return out


def remove_blocks(model, blocks):
    """Depth pruning of a chain-shaped EdgeDCNet9 model: a copy without the blocks `blocks` (1-based block numbers;
    every layer named 'b<k>_*' is dropped). Only blocks whose output shape equals their input shape (stride 1, equal
    input and output width) can be removed. The other layers keep their names, configs and weights (so b2..b9 keep
    their numbers and the remaining weights map 1:1 to the unpruned model). Returns a new model; `model` is not
    changed."""
    layers = model.layers
    for i in range(1, len(layers)):
        if layers[i].input is not layers[i - 1].output:
            raise ValueError(f'remove_blocks needs a chain-shaped model; {layers[i].name} breaks it')
    blocks = sorted(set(int(b) for b in blocks))
    for b in blocks:
        idx = [i for i, l in enumerate(layers) if l.name.startswith(f'b{b}_')]
        if not idx:
            raise ValueError(f'no layers named b{b}_* in {model.name}')
        if idx != list(range(idx[0], idx[-1] + 1)):
            raise ValueError(f'the layers of block {b} are not contiguous')
        if layers[idx[0]].input_shape != layers[idx[-1]].output_shape:
            raise ValueError(f'block {b} changes the shape {layers[idx[0]].input_shape} -> '
                             f'{layers[idx[-1]].output_shape}; only shape-preserving blocks can be removed')
    drop = tuple(f'b{b}_' for b in blocks)
    inp = keras.Input(model.input_shape[1:], name=layers[0].name)
    x, weights = inp, {}
    for layer in layers[1:]:
        if layer.name.startswith(drop):
            continue
        new = layer.__class__.from_config(layer.get_config())
        x = new(x)
        weights[new.name] = layer.get_weights()
    out = keras.Model(inp, x, name=model.name)
    for layer in out.layers:
        if weights.get(layer.name):
            layer.set_weights(weights[layer.name])
    return out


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
                     strides=EDGEDCNET9_STRIDES, init='glorot', pad_mode='explicit', name=None):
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
            'conv_gmp' = modification (notebook 26): Dropout -> Conv2D(2, 1x1, with bias) -> GlobalMaxPooling2D: a
            score for both classes at every position of the last map, then the maximum over the positions ("is there
            a person anywhere"). Same parameters as the Dense head (channels[-1] x 2 + 2), only output='logits'.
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
    pad_mode: 'explicit' = original: ZeroPadding2D(1) before every depthwise conv, which is 'valid' (a separate PAD
            operation in the deployed graph). 'same_stride1' = deployment variant (2026-12-22, latency study): the
            stride-1 depthwise convs use padding='same' and no ZeroPadding2D layer – mathematically identical (zero
            padding of 1 on every side for a 3x3 kernel), the same weights, one PAD operation less per stride-1 block.
            Stride-2 blocks keep the explicit padding (TF 'same' would pad only bottom/right, which is not the same).
            The layer names of the convolutions do not change, so trained weights load into either variant.
    """
    if len(channels) != len(strides):
        raise ValueError((channels, strides))
    if output not in ('sigmoid', 'logits'):
        raise ValueError(output)
    if head not in ('maxpool', 'gap', 'gmp', 'conv_gmp'):
        raise ValueError(head)
    if init not in ('glorot', 'he'):
        raise ValueError(init)
    if pad_mode not in ('explicit', 'same_stride1'):
        raise ValueError(pad_mode)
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
        same = pad_mode == 'same_stride1' and s == 1
        if not same:
            x = L.ZeroPadding2D(name=f'b{i}_pad')(x)
        x = L.DepthwiseConv2D(3, strides=s, padding='same' if same else 'valid', use_bias=False,
                               depthwise_initializer=dwinit(), name=f'b{i}_dw')(x)
        x = bn(x, f'b{i}_dw_bn')
        x = L.ReLU(6.0, name=f'b{i}_dw_relu6')(x)
        x = L.Conv2D(c, 1, padding='same', use_bias=False, kernel_initializer=kinit(), name=f'b{i}_pw')(x)
        x = bn(x, f'b{i}_pw_bn')
        x = L.ReLU(6.0, name=f'b{i}_pw_relu6')(x)
    if head == 'conv_gmp':
        if output != 'logits':
            raise ValueError("head='conv_gmp' needs output='logits'")
        x = L.Dropout(dropout, name='dropout')(x)
        x = L.Conv2D(2, 1, use_bias=True, kernel_initializer=kinit(), name='logits_conv')(x)   # per-position scores
        out = L.GlobalMaxPooling2D(dtype='float32', name='logits')(x)
        return keras.Model(inp, out, name=name or f'edgedcnet9_{output}_{input_size}')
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


# Assistant (teacher assistant for TAKD, Mirzadeh et al. 2020): stem filters and stages (channels, blocks, stride of the
# first block). Both reach ~300 k parameters at 96x96 and use the same stage resolutions as EdgeDCNet (48, 24, 12, 6).
ASISTENT_CONFIGS = {
    'cnn': (12, ((12, 2, 1), (24, 2, 2), (48, 2, 2), (80, 2, 2))),       # standard 3x3 convolutions
    'ds': (16, ((32, 1, 1), (64, 2, 2), (128, 3, 2), (256, 4, 2))),      # depthwise separable (EdgeDCNet style)
}


def build_asistent(kind='cnn', input_size=96, dropout=0.2, stem_filters=None, stages=None, input_scale=1.0 / 255.0,
                   name=None):
    """The "asistent": a mid-size network between the teacher (MobileNetV2, 2.2 M) and the student (EdgeDCNet, 37 k).

    Pre-activation residual network (He et al. 2016, "Identity Mappings in Deep Residual Networks"):
    Rescaling(1/255) -> ZeroPadding2D(1) -> stem Conv 3x3 stride 2 (no BN/activation after it: the first block
    pre-activates) -> stages of pre-activation blocks -> BN -> ReLU6 -> GlobalAveragePooling2D -> Dropout -> Dense(2)
    logits.
    kind 'cnn' block: BN -> ReLU6 -> Conv 3x3 (stride s) -> BN -> ReLU6 -> Conv 3x3.
    kind 'ds'  block: BN -> ReLU6 -> DepthwiseConv 3x3 (stride s) -> BN -> ReLU6 -> Conv 1x1 (EdgeDCNet-style block).
    Residual connection (x + F(x)) only in blocks whose output has the same shape as their input (stride 1, same
    channels); blocks that downsample or change the channel count have no shortcut, so there are no 1x1 projection
    convolutions (as in MobileNetV2). Stride-2 convs use ZeroPadding2D(1) + valid (symmetric, as in EdgeDCNet), stride-1
    convs padding 'same'. No biases in the convolutions (BN), ReLU6 everywhere, Keras default initializers.
    stem_filters / stages: override ASISTENT_CONFIGS[kind]; stages = ((channels, blocks, first stride), ...).
    """
    if kind not in ASISTENT_CONFIGS:
        raise ValueError(kind)
    d_stem, d_stages = ASISTENT_CONFIGS[kind]
    stem_filters = stem_filters or d_stem
    stages = stages or d_stages
    L = keras.layers

    def spatial(x, layer, stride, lname, **kw):
        if stride == 1:
            return layer(3, padding='same', use_bias=False, name=lname, **kw)(x)
        x = L.ZeroPadding2D(name=f'{lname}_pad')(x)
        return layer(3, strides=stride, padding='valid', use_bias=False, name=lname, **kw)(x)

    def bn_relu(x, lname):
        x = L.BatchNormalization(name=f'{lname}_bn')(x)
        return L.ReLU(6.0, name=f'{lname}_relu6')(x)

    inp = keras.Input((input_size, input_size, 3), name='image')
    x = L.Rescaling(input_scale, name='scale_input')(inp)
    x = spatial(x, lambda *a, **k: L.Conv2D(stem_filters, *a, **k), 2, 'stem')
    c_in = stem_filters
    for si, (c, n_blocks, first_stride) in enumerate(stages, 1):
        for bi in range(1, n_blocks + 1):
            s = first_stride if bi == 1 else 1
            p = f's{si}b{bi}'
            y = bn_relu(x, f'{p}_pre')
            if kind == 'cnn':
                y = spatial(y, lambda *a, **k: L.Conv2D(c, *a, **k), s, f'{p}_conv1')
                y = bn_relu(y, f'{p}_mid')
                y = spatial(y, lambda *a, **k: L.Conv2D(c, *a, **k), 1, f'{p}_conv2')
            else:
                y = spatial(y, L.DepthwiseConv2D, s, f'{p}_dw')
                y = bn_relu(y, f'{p}_mid')
                y = L.Conv2D(c, 1, use_bias=False, name=f'{p}_pw')(y)
            x = L.Add(name=f'{p}_add')([x, y]) if (s == 1 and c == c_in) else y
            c_in = c
    x = bn_relu(x, 'final')
    x = L.GlobalAveragePooling2D(name='gap')(x)
    x = L.Dropout(dropout, name='dropout')(x)
    out = L.Dense(2, dtype='float32', name='logits')(x)
    return keras.Model(inp, out, name=name or f'asistent_{kind}_{input_size}')


def deployed_param_count(model):
    """Parameter count after BN folding, as in the INT8/FP32 .tflite.

    A BN layer directly after a convolution folds into it (its 4 vectors vanish, the conv gets 1 bias per channel).
    A BN after anything else (e.g. after an Add in a pre-activation network) cannot be folded and stays as a
    per-channel scale and offset (2 values per channel)."""
    conv_types = (keras.layers.Conv2D, keras.layers.DepthwiseConv2D)
    total = 0
    for layer in model.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            src = layer._inbound_nodes[0].inbound_layers
            channels = int(layer.gamma.shape[0])
            total += channels if isinstance(src, conv_types) else 2 * channels
        else:
            total += layer.count_params()
    return total
