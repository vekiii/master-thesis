"""Losses that take integer class labels (the datasets yield labels as int32)."""
import tensorflow as tf
import tf_keras as keras


class BinaryCEOneHot(keras.losses.Loss):
    """Binary cross-entropy of a 2-unit sigmoid head against one-hot labels: what the original EdgeDCNet9 uses
    (Dense(2, sigmoid) + loss='binary_crossentropy' with one-hot targets), fed with integer labels."""

    def __init__(self, num_classes=2, name='binary_ce_onehot', **kw):
        super().__init__(name=name, **kw)
        self.num_classes = num_classes

    def call(self, y_true, y_pred):
        y = tf.one_hot(tf.cast(tf.reshape(y_true, [-1]), tf.int32), self.num_classes, dtype=y_pred.dtype)
        return keras.losses.binary_crossentropy(y, y_pred)

    def get_config(self):
        return {**super().get_config(), 'num_classes': self.num_classes}
