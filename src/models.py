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
