"""Model definitions. Every model takes raw pixels (float32 in [0, 255]) and outputs 2 logits (no softmax)."""
import tf_keras as keras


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
