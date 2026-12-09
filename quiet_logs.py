"""
quiet_logs.py
=============
`import quiet_logs` before training removes Ultralytics' per-iteration progress bars.
"""

from ultralytics.utils import tqdm as _tqdm


def quiet_progress():
    if getattr(_tqdm.TQDM, "_quiet_patched", False):
        return
    original_init = _tqdm.TQDM.__init__

    def __init__(self, *args, **kwargs):
        kwargs["disable"] = True
        original_init(self, *args, **kwargs)

    _tqdm.TQDM.__init__ = __init__
    _tqdm.TQDM._quiet_patched = True


quiet_progress()
