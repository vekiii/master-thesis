"""Training-time augmentation (fixed for all models; see CLAUDE.md).

* horizontal flip (p = 0.5)
* rotation, uniform in +-ROTATION_DEG, edges filled by reflection
* brightness (additive, +-BRIGHTNESS of the 0-255 range), contrast and saturation (factor 1 +- CONTRAST / SATURATION)

The layer runs inside the training model, so it executes on the GPU and is skipped at inference (training=False).
It accepts one image batch or a list of batches of the same images at different resolutions (teacher 160 + student
96 for distillation); every image then gets the same random parameters in all resolutions.
Inputs and outputs are float32 pixels in [0, 255].
"""
import math

import tensorflow as tf
import tf_keras as keras

ROTATION_DEG = 10.0
BRIGHTNESS = 0.15
CONTRAST = 0.20
SATURATION = 0.20


class VWWAugment(keras.layers.Layer):
    def __init__(self, seed, rotation_deg=ROTATION_DEG, brightness=BRIGHTNESS, contrast=CONTRAST,
                 saturation=SATURATION, **kwargs):
        kwargs.setdefault('dtype', 'float32')          # keep float32 under mixed precision
        super().__init__(**kwargs)
        self.seed = int(seed)
        self.rotation_deg = float(rotation_deg)
        self.brightness = float(brightness)
        self.contrast = float(contrast)
        self.saturation = float(saturation)
        self.rng = tf.random.Generator.from_seed(self.seed)   # its state is saved in training checkpoints

    def get_config(self):
        cfg = super().get_config()
        cfg.update(seed=self.seed, rotation_deg=self.rotation_deg, brightness=self.brightness,
                   contrast=self.contrast, saturation=self.saturation)
        return cfg

    def sample(self, n):
        r = self.rotation_deg * math.pi / 180.0
        return {
            'flip':       self.rng.uniform([n]) < 0.5,
            'angle':      self.rng.uniform([n], -r, r),
            'brightness': self.rng.uniform([n, 1, 1, 1], -self.brightness, self.brightness) * 255.0,
            'contrast':   self.rng.uniform([n, 1, 1, 1], 1.0 - self.contrast, 1.0 + self.contrast),
            'saturation': self.rng.uniform([n, 1, 1, 1], 1.0 - self.saturation, 1.0 + self.saturation),
        }

    @staticmethod
    def apply(x, p):
        x = tf.cast(x, tf.float32)
        x = tf.where(p['flip'][:, None, None, None], tf.reverse(x, axis=[2]), x)

        # rotation about the image centre (same angle in every resolution)
        shape = tf.shape(x)
        h, w = tf.cast(shape[1], tf.float32), tf.cast(shape[2], tf.float32)
        cos, sin = tf.cos(p['angle']), tf.sin(p['angle'])
        x_off = ((w - 1) - (cos * (w - 1) - sin * (h - 1))) / 2.0
        y_off = ((h - 1) - (sin * (w - 1) + cos * (h - 1))) / 2.0
        zeros = tf.zeros_like(cos)
        transforms = tf.stack([cos, -sin, x_off, sin, cos, y_off, zeros, zeros], axis=1)
        x = tf.raw_ops.ImageProjectiveTransformV3(
            images=x, transforms=transforms, output_shape=shape[1:3], fill_value=0.0,
            interpolation='BILINEAR', fill_mode='REFLECT')

        # photometric
        x = tf.clip_by_value(x + p['brightness'], 0.0, 255.0)
        mean = tf.reduce_mean(x, axis=[1, 2], keepdims=True)
        x = tf.clip_by_value((x - mean) * p['contrast'] + mean, 0.0, 255.0)
        gray = tf.reduce_sum(x * tf.constant([0.2989, 0.5870, 0.1140]), axis=-1, keepdims=True)
        x = tf.clip_by_value(gray + (x - gray) * p['saturation'], 0.0, 255.0)
        return x

    def call(self, inputs, training=None):
        if training is None:
            training = keras.backend.learning_phase()
        if isinstance(training, (bool, int)) and not training:
            return inputs

        def augmented():
            xs = list(inputs) if isinstance(inputs, (list, tuple)) else [inputs]
            p = self.sample(tf.shape(xs[0])[0])
            out = [self.apply(x, p) for x in xs]
            return out if isinstance(inputs, (list, tuple)) else out[0]

        if isinstance(training, (bool, int)):
            return augmented()
        return tf.cond(tf.cast(training, tf.bool), augmented, lambda: inputs)


# ---- Stored augmentation parameters (knowledge distillation with precomputed teacher outputs) --------------------
# One augmentation of one image is fully described by 5 numbers, drawn from the same distributions as
# VWWAugment.sample: flip (0/1), angle (radians), brightness (additive, in pixel units 0-255), contrast factor,
# saturation factor. Stored as float32 arrays (..., 5); the same row applied to the 160 and the 96 version of an image
# gives the same augmentation in both resolutions (VWWAugment.apply).
PARAM_NAMES = ('flip', 'angle', 'brightness', 'contrast', 'saturation')


def sample_params_np(rng, shape, rotation_deg=ROTATION_DEG, brightness=BRIGHTNESS, contrast=CONTRAST,
                     saturation=SATURATION):
    """numpy Generator -> float32 array shape + (5,) of augmentation parameters (see PARAM_NAMES)."""
    import numpy as np
    shape = tuple(shape)
    r = rotation_deg * math.pi / 180.0
    p = np.empty(shape + (5,), np.float32)
    p[..., 0] = rng.uniform(size=shape) < 0.5
    p[..., 1] = rng.uniform(-r, r, size=shape)
    p[..., 2] = rng.uniform(-brightness, brightness, size=shape) * 255.0
    p[..., 3] = rng.uniform(1.0 - contrast, 1.0 + contrast, size=shape)
    p[..., 4] = rng.uniform(1.0 - saturation, 1.0 + saturation, size=shape)
    return p


def params_from_array(p):
    """(n, 5) parameter rows -> the dict VWWAugment.apply expects."""
    p = tf.convert_to_tensor(p, tf.float32)
    col = lambda i: tf.reshape(p[:, i], [-1, 1, 1, 1])
    return {'flip': p[:, 0] > 0.5, 'angle': p[:, 1], 'brightness': col(2), 'contrast': col(3),
            'saturation': col(4)}
