"""Resumable training: early stopping on val_loss, best-weight tracking and periodic checkpoints on Drive.

A checkpoint (every `every` epochs, and when the phase ends) holds everything needed to continue in a new Colab
session: model + optimizer state (incl. the augmentation RNG, which is part of the training model), the best weights
so far, the early-stopping state and the per-epoch history. Two slots (a/b) are written alternately and state.json
is replaced last, so an interrupted write never corrupts the last good checkpoint.
"""
import csv
import json
import os
import time

import numpy as np
import tensorflow as tf
import tf_keras as keras


class ResumableTraining(keras.callbacks.Callback):
    def __init__(self, ckpt_dir, target, patience=5, min_delta=1e-4, every=2, monitor='val_loss'):
        """target: the model whose weights are kept as 'best' (e.g. the teacher without the augmentation layer)."""
        super().__init__()
        self.ckpt_dir, self.target = ckpt_dir, target
        self.patience, self.min_delta, self.every, self.monitor = patience, min_delta, every, monitor
        self.state = {'epoch': 0, 'best': None, 'best_epoch': 0, 'wait': 0, 'done': False, 'slot': None,
                      'history': []}
        self.best_weights = None
        self._ckpt = None
        self._t0 = None
        os.makedirs(ckpt_dir, exist_ok=True)

    @property
    def _state_path(self):
        return os.path.join(self.ckpt_dir, 'state.json')

    def restore(self, train_model):
        """Loads the last checkpoint, if any. Call after compile(). Returns the epoch to continue from."""
        self._ckpt = tf.train.Checkpoint(model=train_model, optimizer=train_model.optimizer)
        if not os.path.exists(self._state_path):
            return 0
        with open(self._state_path) as f:
            self.state = json.load(f)
        slot = self.state['slot']
        with np.load(os.path.join(self.ckpt_dir, f'best_{slot}.npz')) as data:
            self.best_weights = [data[f'arr_{i}'] for i in range(len(data.files))]
        if not self.state['done']:
            status = self._ckpt.read(os.path.join(self.ckpt_dir, f'ckpt_{slot}'))
            status.assert_existing_objects_matched()     # optimizer slots are restored on the first step
        return self.state['epoch']

    def save(self):
        slot = 'b' if self.state['slot'] == 'a' else 'a'
        self._ckpt.write(os.path.join(self.ckpt_dir, f'ckpt_{slot}'))
        np.savez(os.path.join(self.ckpt_dir, f'best_{slot}.npz'), *self.best_weights)
        self.state['slot'] = slot
        tmp = self._state_path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(self.state, f, indent=1)
        os.replace(tmp, self._state_path)
        hist = self.state['history']
        if hist:
            keys = list(dict.fromkeys(k for rec in hist for k in rec))
            with open(os.path.join(self.ckpt_dir, 'history.csv'), 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                writer.writerows(hist)

    def on_epoch_begin(self, epoch, logs=None):
        self._t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        logs = {k: float(v) for k, v in (logs or {}).items()}
        current = logs[self.monitor]
        rec = {'epoch': epoch + 1, **logs, 'time_s': round(time.time() - self._t0, 1)}
        try:
            rec['lr'] = float(keras.backend.get_value(self.model.optimizer.learning_rate))
        except Exception:
            pass
        st = self.state
        st['history'].append(rec)
        st['epoch'] = epoch + 1
        if st['best'] is None or current < st['best'] - self.min_delta:
            st['best'], st['best_epoch'], st['wait'] = current, epoch + 1, 0
            self.best_weights = self.target.get_weights()
        else:
            st['wait'] += 1
        print(f'    -> {self.monitor} {current:.4f} | best {st["best"]:.4f} (epoch {st["best_epoch"]}) | '
              f'no improvement {st["wait"]}/{self.patience} | {rec["time_s"]:.0f} s', flush=True)
        if st['wait'] >= self.patience:
            self.model.stop_training = True
            st['done'] = True
            self.save()
        elif (epoch + 1) % self.every == 0:
            self.save()

    def finish(self):
        """Call after fit() returns: marks the phase as finished (patience or epoch cap) and saves."""
        if not self.state['done']:
            self.state['done'] = True
            self.save()


def run_phase(name, train_model, target, train_ds, val_ds, ckpt_dir, max_epochs, patience=5, min_delta=1e-4,
              every=2, verbose=2):
    """Trains (or resumes) one phase, then loads the best weights into `target`. Returns the phase state."""
    cb = ResumableTraining(ckpt_dir, target, patience=patience, min_delta=min_delta, every=every)
    start = cb.restore(train_model)
    if cb.state['done']:
        print(f'{name}: already finished earlier (best epoch {cb.state["best_epoch"]}, '
              f'val_loss {cb.state["best"]:.4f}); loading its best weights.')
    else:
        print(f'{name}: ' + (f'resuming after epoch {start}' if start else 'starting') +
              f' (early stopping: patience {patience}, cap {max_epochs} epochs)')
        train_model.fit(train_ds, validation_data=val_ds, initial_epoch=start, epochs=max_epochs,
                        callbacks=[cb], verbose=verbose)
        cb.finish()
        print(f'{name}: finished after {cb.state["epoch"]} epochs, best epoch {cb.state["best_epoch"]} '
              f'(val_loss {cb.state["best"]:.4f})')
    target.set_weights(cb.best_weights)
    return cb.state
