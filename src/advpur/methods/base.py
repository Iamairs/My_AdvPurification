from __future__ import annotations

from torch import nn


class Defence(nn.Module):
    def purify(self, x):
        raise NotImplementedError

    def classify(self, x):
        raise NotImplementedError

    def forward(self, x):
        return self.classify(self.purify(x))

    def attack_view(self, gradient="exact"):
        if gradient not in {"exact", "bpda_identity"}:
            raise ValueError(f"Unknown gradient mode {gradient}")
        return AttackView(self, gradient)


class AttackView(nn.Module):
    def __init__(self, system, gradient):
        super().__init__()
        self.system, self.gradient = system, gradient

    def forward(self, x):
        if self.gradient == "exact":
            return self.system(x)
        # Exact forward values; explicit identity surrogate for the purifier only.
        purified = self.system.purify(x)
        return self.system.classify(x + (purified - x).detach())


class ClassifierDefence(Defence):
    def __init__(self, purifier, classifier):
        super().__init__()
        self.purifier, self.classifier = purifier, classifier

    def purify(self, x):
        return self.purifier(x)

    def classify(self, x):
        return self.classifier(x)
