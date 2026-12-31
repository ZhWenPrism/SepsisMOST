"""Owned CPU cohort tensors and deterministic mini-batch traversal."""
import torch


class CohortBatches:
    def __init__(self, X, S, data):
        self.cause = torch.tensor(data.cause)
        self.ebin = torch.tensor(data.ebin)
        self.atrisk = torch.tensor(data.atrisk)
        self.evt = torch.tensor(data.evt)
        self.etime = torch.tensor(data.etime)
        self.events = torch.tensor(data.events).float()
        self.X, self.S = torch.tensor(X), torch.tensor(S)

    @staticmethod
    def indices(ids, batch_size, shuffle, rng):
        ids = ids.copy()
        if shuffle:
            rng.shuffle(ids)
        for start in range(0, len(ids), batch_size):
            yield ids[start:start + batch_size]

    def features(self, ids, device):
        rows = torch.tensor(ids)
        return rows, self.X[rows].to(device), self.S[rows].to(device)

    def targets(self, rows, device):
        return tuple(value[rows].to(device) for value in
                     (self.cause, self.ebin, self.atrisk, self.etime, self.evt, self.events))
