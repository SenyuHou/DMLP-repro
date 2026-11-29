"""Evaluate a frozen CIFAR-100 encoder with a deterministic kNN reference set."""

import numpy as np
import torch

from _simclr import infer_features


class KNNMonitor:
    def __init__(self, training, test, train_ids, meta_ids, args, device):
        reference_ids = train_ids[:args.monitor_reference_size]
        targets = np.asarray(training.targets, dtype=np.int64)
        self.reference_images = training.data[reference_ids]
        self.reference_labels = torch.tensor(targets[reference_ids], device=device)
        self.validation = training.data[meta_ids], targets[meta_ids]
        self.test = None if test is None else (
            test.data[:args.monitor_test_limit], np.asarray(test.targets[:args.monitor_test_limit], dtype=np.int64)
        )
        self.classes = len(training.classes)
        self.device = device
        self.batch_size = args.batch_size
        self.k = min(args.monitor_k, len(reference_ids))
        self.temperature = args.monitor_temperature

    def accuracy(self, encoder, reference, samples):
        images, labels = samples
        features = infer_features(encoder, images, self.batch_size, self.device)
        correct = 0
        for start in range(0, len(features), self.batch_size):
            queries = torch.from_numpy(features[start:start + self.batch_size]).to(self.device)
            scores, neighbors = (queries @ reference.T).topk(self.k, dim=1)
            weights = ((scores - scores[:, :1]) / self.temperature).exp()
            votes = torch.zeros(len(queries), self.classes, device=self.device)
            votes.scatter_add_(1, self.reference_labels[neighbors], weights)
            expected = torch.as_tensor(labels[start:start + len(queries)], device=self.device)
            correct += int((votes.argmax(dim=1) == expected).sum().item())
        return 100.0 * correct / len(features)

    @torch.no_grad()
    def evaluate(self, encoder):
        was_training = encoder.training
        encoder.eval()
        try:
            features = infer_features(encoder, self.reference_images, self.batch_size, self.device)
            reference = torch.from_numpy(features).to(self.device)
            metrics = {"knn_meta_accuracy_pct": self.accuracy(encoder, reference, self.validation)}
            if self.test is not None:
                metrics["knn_test_accuracy_pct"] = self.accuracy(encoder, reference, self.test)
            return metrics
        finally:
            encoder.train(was_training)
