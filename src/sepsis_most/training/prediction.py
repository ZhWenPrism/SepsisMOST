"""Batch-sized accumulation of ensemble-member predictions."""
import numpy as np


class _MemberMean:
    def __init__(self):
        self.count = 0
        self.dtype = None
        self.wide = None
        self.narrow = None

    def add(self, values):
        self.dtype = values.dtype if self.dtype is None else np.result_type(self.dtype, values.dtype)
        if self.wide is None:
            self.wide = np.array(values, dtype=np.float64, copy=True)
            if np.result_type(self.dtype, np.float32) == np.dtype(np.float32):
                self.narrow = np.array(values, dtype=np.float32, copy=True)
        else:
            self.wide += values
            if np.result_type(self.dtype, np.float32) != np.dtype(np.float32):
                self.narrow = None
            elif self.narrow is not None:
                self.narrow += values
        self.count += 1

    def mean(self):
        if not self.count:
            raise ValueError("member mean requires at least one prediction")
        total = self.narrow if self.dtype == np.dtype(np.float32) else self.wide
        return total / self.count
