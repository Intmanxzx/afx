"""Serializable policies; legal domains are supplied by family rules."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Distribution:
    kind: str = 'uniform'
    weights: tuple = ()
    boundary_probability: float = 0.7

    def __post_init__(self):
        if self.kind not in {'uniform', 'categorical', 'boundary_weighted'}:
            raise ValueError('unknown distribution')
        if not isinstance(self.weights, tuple):
            raise ValueError('weights must be immutable')
        if type(self.boundary_probability) not in (float, int) or not math.isfinite(self.boundary_probability) or not 0 <= self.boundary_probability <= 1:
            raise ValueError('invalid boundary probability')
        if self.kind == 'categorical':
            if not self.weights or any(type(w) not in (int, float) or not math.isfinite(w) or w < 0 for w in self.weights) or not math.isfinite(sum(self.weights)) or sum(self.weights) <= 0:
                raise ValueError('invalid weights')
        elif self.weights:
            raise ValueError('weights require categorical distribution')

    def choose(self, rng, candidates, *, boundaries=()):
        # Integer domains can be very large. Keep ranges lazy; policies only
        # require indexing, length, and membership rather than materialization.
        values = candidates if isinstance(candidates, range) else tuple(candidates)
        if not values:
            raise ValueError('empty legal domain')
        if self.kind == 'categorical':
            if len(values) != len(self.weights):
                raise ValueError('weight count mismatch')
            threshold = rng.random() * sum(self.weights)
            cumulative = 0
            for value, weight in zip(values, self.weights):
                cumulative += weight
                if threshold < cumulative:
                    return value
            return values[max(i for i, w in enumerate(self.weights) if w > 0)]
        if self.kind == 'boundary_weighted':
            edge = tuple(dict.fromkeys(boundaries))
            if not edge or any(v not in values for v in edge):
                raise ValueError('explicit legal boundaries required')
            if rng.random() < self.boundary_probability:
                return rng.choice(edge)
        return rng.choice(values)

    def to_dict(self):
        if self.kind == 'categorical':
            return {'kind': self.kind, 'weights': list(self.weights)}
        if self.kind == 'boundary_weighted':
            return {'kind': self.kind, 'boundary_probability': self.boundary_probability}
        return {'kind': self.kind}

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or set(value) - {'kind', 'weights', 'boundary_probability'}:
            raise ValueError('invalid distribution fields')
        return cls(**dict(value, weights=tuple(value.get('weights', ()))))
