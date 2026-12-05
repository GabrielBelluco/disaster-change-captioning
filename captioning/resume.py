"""Validated batch-boundary resume; no writes to the source run.

New checkpoints keep the epoch permutation and the next unprocessed sample,
not just a seed. Legacy checkpoints remain restricted to completed epochs.
"""
import math
import os
import random
import signal
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
import torch


def validate_resume(state, vocab, config, epochs):
    required = ('encoder_dict', 'encoder_trans_dict', 'decoder_dict', 'optimizer_dict',
                'torch_rng', 'cuda_rng', 'data_generator_rng', 'epoch', 'steps', 'validation_loss', 'config')
    if any(k not in state for k in required):
        raise ValueError('Checkpoint lacks model/optimizer/RNG metadata')
    if state.get('vocab') != vocab:
        raise ValueError('Resume vocabulary mismatch')
    for key in ('manifest_sha256', 'vocab_sha256', 'max_length', 'batch_size', 'seed'):
        if state['config'].get(key) != config[key]:
            raise ValueError('Resume configuration mismatch: ' + key)
    if state.get('session_schema') == 2:
        validate_session(state, config, epochs)
        return
    if state.get('session_schema') is not None:
        raise ValueError('Unsupported session checkpoint schema')
    if not state.get('full_epoch', True):
        raise ValueError('Partial-epoch resume is not supported; use a full-epoch best checkpoint')
    if not 1 <= state['epoch'] < epochs or state['steps'] <= 0 or not math.isfinite(state['validation_loss']):
        raise ValueError('Invalid epoch/step/loss or no epochs remaining')


def restore_training(state, models, optimizer, generator, cuda=True):
    for model, key in zip(models, ('encoder_dict', 'encoder_trans_dict', 'decoder_dict')):
        model.load_state_dict(state[key], strict=True)
    optimizer.load_state_dict(state['optimizer_dict'])
    # load_state_dict moves Adam parameter states to the parameter devices.
    generator.set_state(state['data_generator_rng'])
    torch.set_rng_state(state['torch_rng'])
    if cuda:
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    if 'python_rng' in state:
        random.setstate(state['python_rng'])
    if 'numpy_rng' in state:
        rng = state['numpy_rng']
        np.random.set_state((rng['kind'], np.asarray(rng['keys'], dtype=np.uint32),
                             rng['position'], rng['has_gauss'], rng['cached_gaussian']))


def random_states(generator, cuda=True):
    """Primitive NumPy representation stays loadable with weights_only=True."""
    rng = np.random.get_state()
    return {'torch_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state_all() if cuda else [],
            'data_generator_rng': generator.get_state(), 'python_rng': random.getstate(),
            'numpy_rng': {'kind': rng[0], 'keys': rng[1].tolist(), 'position': rng[2],
                          'has_gauss': rng[3], 'cached_gaussian': rng[4]}}


class RemainingBatches:
    """Explicit permutation; cursor advances only AFTER a committed optimizer step.

    DataLoader must use num_workers=0 and a private generator: making a resumed
    iterator must not consume the model/dropout RNG or reshuffle the remainder.
    """
    def __init__(self, order, next_sample, batch_size):
        self.order, self.next_sample, self.batch_size = order, next_sample, batch_size

    def __iter__(self):
        for start in range(self.next_sample, len(self.order), self.batch_size):
            yield self.order[start:start + self.batch_size].tolist()

    def __len__(self):
        return math.ceil((len(self.order) - self.next_sample) / self.batch_size)


class DeferredStop:
    """SIGINT/SIGTERM request a pause; never interrupt Adam or checkpoint writing.

    Hard kill, power loss and device errors cannot be made graceful. Repeated
    signals remain requests, not an unsafe exception inside an optimizer step.
    """
    def __init__(self, seconds):
        self.seconds = seconds
        self.reason = None
        self.handlers = {}

    def request(self, signum=signal.SIGINT, frame=None):
        if self.reason is None:
            self.reason = 'user_interrupt' if signum == signal.SIGINT else 'user_terminate'
            print('Parada solicitada: aguarde a atualização atual e o salvamento de last.pth.', flush=True)

    def __enter__(self):
        self.started = time.monotonic()
        for signum in (signal.SIGINT, signal.SIGTERM):
            self.handlers[signum] = signal.signal(signum, self.request)
        return self

    def __exit__(self, *exc):
        for signum, handler in self.handlers.items():
            signal.signal(signum, handler)

    def requested(self):
        if self.reason is None and time.monotonic() - self.started >= self.seconds - 75:
            self.reason = 'time_budget'
        return self.reason is not None


class TrainingPause(Exception):
    """Only raised between validation batches; never inside optimizer updates."""


def stoppable_batches(loader, stop):
    for batch in loader:
        if stop.requested():
            raise TrainingPause()
        yield batch


def atomic_checkpoint(path, state):
    """Replace our own checkpoint only after successful save, flush and fsync.

    On a write error, the previous last/best remains intact and the uniquely
    named temporary file remains available for diagnosis. No source is deleted.
    """
    def tensor_bytes(value):
        if isinstance(value, torch.Tensor):
            return value.numel() * value.element_size()
        if isinstance(value, dict):
            return sum(tensor_bytes(v) for v in value.values())
        if isinstance(value, (tuple, list)):
            return sum(tensor_bytes(v) for v in value)
        return 0
    if path.is_symlink():
        raise ValueError('Refusing symlink checkpoint destination')
    require_disk_space(path.parent, tensor_bytes(state))
    tmp = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    with tmp.open('xb') as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    if path.name == 'best.pth' and path.exists():
        # Best and last are two files, not one atomic transaction. Keep ONE
        # prior best in case best commits but the following last write fails.
        # A same-filesystem hard link avoids another large copy on Linux.
        backup = path.with_name('best-previous.pth')
        pending_backup = path.with_name('best-previous.pth.tmp-' + uuid.uuid4().hex)
        try:
            os.link(path, pending_backup)
        except OSError:
            require_disk_space(path.parent, path.stat().st_size)
            with path.open('rb') as src, pending_backup.open('xb') as dst:
                shutil.copyfileobj(src, dst)
                dst.flush()
                os.fsync(dst.fileno())
        pending_backup.replace(backup)
    tmp.replace(path)


def validate_session(state, config, epochs):
    loop = state.get('loop')
    if not isinstance(loop, dict) or state.get('checkpoint_role') not in ('best', 'last'):
        raise ValueError('Missing session cursor/role')
    for key in ('patience', 'generation_limit', 'train_pairs'):
        if state['config'].get(key) != config.get(key):
            raise ValueError('Resume configuration mismatch: ' + key)
    required = ('epoch', 'phase', 'order', 'next_sample', 'batches', 'total_loss',
                'token_count', 'history', 'best_loss', 'stale', 'best_checkpoint')
    if any(k not in loop for k in required) or any(k not in state for k in ('python_rng','numpy_rng','training_wall_seconds')):
        raise ValueError('Session checkpoint lacks cursor/history/RNG')
    n = config['train_pairs']
    if (type(loop['epoch']) is not int or not 1 <= loop['epoch'] <= epochs or
            loop['phase'] not in ('train', 'validate')):
        raise ValueError('Invalid epoch/phase or no epochs remaining')
    if type(loop['stale']) is not int or not 0 <= loop['stale'] < config['patience']:
        raise ValueError('Invalid patience state or training already stopped by validation patience')
    cursor = loop['next_sample']
    if type(cursor) is not int or not 0 <= cursor <= n:
        raise ValueError('Invalid sample cursor')
    order = loop['order']
    if order is None:
        if cursor != 0 or loop['batches'] != 0 or loop['phase'] != 'train':
            raise ValueError('Missing epoch permutation')
    elif (not isinstance(order, torch.Tensor) or order.device.type != 'cpu' or
          order.dtype != torch.int64 or tuple(order.shape) != (n,) or
          not torch.equal(order.sort().values, torch.arange(n))):
        raise ValueError('Invalid epoch permutation')
    if cursor < n and cursor % config['batch_size']:
        raise ValueError('Cursor is not at a completed batch boundary')
    if (loop['batches'] != math.ceil(cursor / config['batch_size']) or
            (loop['phase'] == 'validate' and cursor != n) or
            not math.isfinite(loop['total_loss']) or loop['total_loss'] < 0 or
            type(loop['token_count']) is not int or loop['token_count'] < 0 or
            (cursor > 0 and loop['token_count'] == 0)):
        raise ValueError('Inconsistent epoch counters/validation phase')
    history = loop['history']
    if not isinstance(history, list) or [h['epoch'] for h in history] != list(range(1, loop['epoch'])):
        raise ValueError('Session history is incomplete')
    if any(not h['full_epoch'] or not math.isfinite(h['val_loss']) for h in history):
        raise ValueError('Selection history contains incomplete/non-finite validation')
    full = loop['phase'] == 'train' and order is None and bool(history)
    expected_epoch = history[-1]['epoch'] if full else loop['epoch']
    expected_loss = history[-1]['val_loss'] if history else None
    if (state.get('full_epoch') is not full or state['epoch'] != expected_epoch or
            state['validation_loss'] != expected_loss):
        raise ValueError('Checkpoint header disagrees with session phase/history')
    if state['checkpoint_role'] == 'best' and not full:
        raise ValueError('Best checkpoint must be a completed epoch, never partial weights')
    expected_steps = sum(h['batches'] for h in history) + loop['batches']
    if state['steps'] != expected_steps:
        raise ValueError('Step count disagrees with cursor/history')
    best = loop['best_checkpoint']
    if best is None:
        if history or loop['best_loss'] != math.inf or state['validation_loss'] is not None:
            raise ValueError('Missing selected checkpoint')
    else:
        entry = next((h for h in history if h['epoch'] == best['epoch']), None)
        if (entry is None or entry['steps'] != best['steps'] or entry['val_loss'] != best['validation_loss'] or
                loop['best_loss'] != min(h['val_loss'] for h in history) or
                best['validation_loss'] != loop['best_loss']):
            raise ValueError('Best model disagrees with complete validation history')
        if state['checkpoint_role'] == 'best' and best['epoch'] != state['epoch']:
            raise ValueError('Best checkpoint weights/selection epoch mismatch')


def validate_best_source(state, source):
    """Latest weights and selected weights are different files, never relabel last.

    A resumed session copies the matching best alongside last; its history is
    carried over so evaluation can still validate the selected epoch.
    """
    from data.RSCC.rscc import sha256_file
    if state.get('session_schema') != 2:
        return source
    if state['checkpoint_role'] == 'best':
        if source.name != 'best.pth':
            raise ValueError('Checkpoint role/name mismatch')
        return source
    if source.name != 'last.pth':
        raise ValueError('Checkpoint role/name mismatch')
    best = state['loop']['best_checkpoint']
    if best is None:
        return None
    for name in ('best.pth', 'best-previous.pth'):
        path = source.parent / name
        if path.is_file() and sha256_file(path) == state.get('best_checkpoint_sha256'):
            return path
    raise ValueError('Selected best.pth is missing/changed; source last preserved')


def require_disk_space(directory, checkpoint_bytes, copies=1):
    directory = Path(directory)
    while not directory.exists():
        directory = directory.parent
    required = copies * checkpoint_bytes + 1024 ** 3
    available = shutil.disk_usage(directory).free
    if available < required:
        raise OSError(f'Insufficient disk space: need {required / 1024**3:.1f} GiB, have {available / 1024**3:.1f} GiB. Source checkpoint preserved.')
