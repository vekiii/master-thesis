"""Resumable training: early stopping on val_loss, best-weight tracking and periodic checkpoints on Drive.

A checkpoint (every `every` epochs, and when the phase ends) holds everything needed to continue in a new Colab
session: model + optimizer state (incl. the augmentation RNG, which is part of the training model), the best weights
so far, the early-stopping state and the per-epoch history. Two slots (a/b) are written alternately and state.json
is replaced last, so an interrupted write never corrupts the last good checkpoint.

Optional learning-rate reduction on plateau (`reduce_lr`), same rule as keras.callbacks.ReduceLROnPlateau
(cooldown 0): when the monitored value has not improved by more than min_delta for `patience` epochs, the LR is
multiplied by `factor` (not below `min_lr`) and the LR counter restarts. It is part of this callback so that its
state (current LR, counter) is saved in the checkpoint and a resumed run continues exactly. The early-stopping
counter is not reset by an LR reduction (as with the Keras callbacks).

Optional `select_from` (notebooks 63 on): epochs before it are a ramp (e.g. the sparsity still grows), so they cannot
be the best epoch and do not count for early stopping or the LR reduction.
"""
import csv
import json
import os
import time

import numpy as np
import tensorflow as tf
import tf_keras as keras


class ResumableTraining(keras.callbacks.Callback):
    def __init__(self, ckpt_dir, target, patience=5, min_delta=1e-4, every=2, monitor='val_loss', reduce_lr=None,
                 select_from=1):
        """target: the model whose weights are kept as 'best' (e.g. the teacher without the augmentation layer).
        reduce_lr: None, or dict(factor=0.5, patience=5, min_lr=1e-5) for LR reduction on plateau.
        select_from: first epoch (1-based) that may be kept as the best one; earlier epochs are only trained."""
        super().__init__()
        self.ckpt_dir, self.target = ckpt_dir, target
        self.patience, self.min_delta, self.every, self.monitor = patience, min_delta, every, monitor
        self.reduce_lr, self.select_from = reduce_lr, select_from
        self.state = {'epoch': 0, 'best': None, 'best_epoch': 0, 'wait': 0, 'done': False, 'slot': None,
                      'history': [], 'lr_wait': 0, 'lr_reductions': []}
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
            if self.reduce_lr and self.state.get('lr') is not None:     # self.model is set only inside fit()
                keras.backend.set_value(train_model.optimizer.learning_rate, self.state['lr'])
        return self.state['epoch']

    def _get_lr(self):
        return float(keras.backend.get_value(self.model.optimizer.learning_rate))

    def _set_lr(self, value):
        keras.backend.set_value(self.model.optimizer.learning_rate, value)     # a variable: no retracing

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
            rec['lr'] = self._get_lr()                   # the LR used in this epoch
        except Exception:
            pass
        st = self.state
        st['history'].append(rec)
        st['epoch'] = epoch + 1
        # up to select_from every epoch replaces the previous 'best', so no epoch of the ramp survives as the best
        improved = (st['best'] is None or epoch + 1 <= self.select_from
                    or current < st['best'] - self.min_delta)
        if improved:
            st['best'], st['best_epoch'], st['wait'] = current, epoch + 1, 0
            self.best_weights = self.target.get_weights()
        else:
            st['wait'] += 1
        lr_msg = ''
        if self.reduce_lr:
            lr = self._get_lr()
            st['lr_wait'] = 0 if improved else st.get('lr_wait', 0) + 1
            if st['lr_wait'] >= self.reduce_lr['patience'] and lr > self.reduce_lr['min_lr'] * (1 + 1e-6):
                lr = max(lr * self.reduce_lr['factor'], self.reduce_lr['min_lr'])
                self._set_lr(lr)
                st['lr_wait'] = 0
                st.setdefault('lr_reductions', []).append({'after_epoch': epoch + 1, 'lr': lr})
                lr_msg = f' | LR reduced to {lr:.2e}'
            st['lr'] = lr
            lr_msg = f' | lr {rec.get("lr", lr):.2e} (plateau {st["lr_wait"]}/{self.reduce_lr["patience"]})' + lr_msg
        print(f'    -> {self.monitor} {current:.4f} | best {st["best"]:.4f} (epoch {st["best_epoch"]}) | '
              f'no improvement {st["wait"]}/{self.patience}{lr_msg} | {rec["time_s"]:.0f} s', flush=True)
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
              every=2, verbose=2, reduce_lr=None, replay_data_order=False, select_from=1):
    """Trains (or resumes) one phase, then loads the best weights into `target`. Returns the phase state.
    reduce_lr: None (constant LR) or dict(factor=..., patience=..., min_lr=...), see ResumableTraining.
    select_from: first epoch that may be selected as the best one, see ResumableTraining.
    replay_data_order: on a resume after epoch k, first create (and drop) k iterators of `train_ds`. A seeded
    `shuffle(reshuffle_each_iteration=True)` draws a new order for every new iterator and fit() makes one iterator per
    epoch, so without this a resumed run restarts the order sequence at epoch 1 (statistically the same, but not
    bit-identical to an uninterrupted run). Only for in-memory datasets (array / index shuffles): on a dataset with
    .cache() the dropped iterators would only fill and discard partial caches."""
    cb = ResumableTraining(ckpt_dir, target, patience=patience, min_delta=min_delta, every=every,
                           reduce_lr=reduce_lr, select_from=select_from)
    start = cb.restore(train_model)
    if cb.state['done']:
        print(f'{name}: already finished earlier (best epoch {cb.state["best_epoch"]}, '
              f'val_loss {cb.state["best"]:.4f}); loading its best weights.')
    else:
        if start and replay_data_order:
            for _ in range(start):
                iter(train_ds)                  # advances the shuffle seed sequence by one epoch, nothing is trained
            print(f'{name}: data order replayed for {start} epochs')
        print(f'{name}: ' + (f'resuming after epoch {start}' if start else 'starting') +
              f' (early stopping: patience {patience}, cap {max_epochs} epochs' +
              (f'; LR x{reduce_lr["factor"]} after {reduce_lr["patience"]} epochs without improvement, '
               f'min {reduce_lr["min_lr"]:g}' if reduce_lr else '') + ')')
        train_model.fit(train_ds, validation_data=val_ds, initial_epoch=start, epochs=max_epochs,
                        callbacks=[cb], verbose=verbose)
        cb.finish()
        print(f'{name}: finished after {cb.state["epoch"]} epochs, best epoch {cb.state["best_epoch"]} '
              f'(val_loss {cb.state["best"]:.4f})')
    target.set_weights(cb.best_weights)
    return cb.state
