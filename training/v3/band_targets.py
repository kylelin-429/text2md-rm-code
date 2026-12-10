"""Gemini scalar -> exact two-hot label, preserving old digit-to-score mappings.

The new zero-score band is LAST, so old tokens 0..9 still mean 30..100.
This is a deterministic soft label, not a sampled band or teacher distribution.
"""
from __future__ import annotations

import bisect
import base64
import math
from numbers import Real

OLD_CENTERS = (30., 50., 60., 70., 80., 85., 90., 95., 98., 100.)
CENTERS = OLD_CENTERS + (0.,)
ZERO_TOKEN = '<|score_zero|>'
BAND_TOKENS = tuple(str(i) for i in range(10)) + (ZERO_TOKEN,)
ZERO_BIAS_INIT = math.log(.01)
SORTED_CENTERS = (0.,) + OLD_CENTERS
SORTED_TO_MODEL = (10,) + tuple(range(10))


def two_hot(score: float) -> list[float]:
    """Neighbor interpolation with exact expectation; reject invalid labels."""
    if isinstance(score, bool) or not isinstance(score, Real):
        raise ValueError(f'Expected numeric Gemini score, got {score!r}')
    s = float(score)
    if not math.isfinite(s) or not 0 <= s <= 100:
        raise ValueError(f'Gemini score outside finite [0,100]: {s!r}')
    result = [0.] * len(CENTERS)
    hi = bisect.bisect_left(SORTED_CENTERS, s)
    if SORTED_CENTERS[hi] == s:
        result[SORTED_TO_MODEL[hi]] = 1.
    else:
        lo = hi - 1
        w_hi = (s - SORTED_CENTERS[lo]) / (SORTED_CENTERS[hi] - SORTED_CENTERS[lo])
        result[SORTED_TO_MODEL[lo]] = 1. - w_hi
        result[SORTED_TO_MODEL[hi]] = w_hi
    return result


def expectation(probabilities: list[float]) -> float:
    validate_distribution(probabilities)
    return math.fsum(p * c for p, c in zip(probabilities, CENTERS))


def validate_distribution(q: list[float]) -> None:
    if len(q) != 11 or any(not math.isfinite(p) or p < 0 or p > 1 for p in q):
        raise ValueError('Expected eleven finite probabilities in [0,1]')
    if not math.isclose(math.fsum(q), 1., abs_tol=1e-7, rel_tol=0):
        raise ValueError('Soft target probabilities do not sum to one')


def encode_soft(q: list[float]) -> str:
    validate_distribution(q)
    return 'q11:' + ','.join(format(p, '.17g') for p in q)


def decode_soft(channel: str) -> list[float]:
    if not isinstance(channel, str) or not channel.startswith('q11:'):
        raise ValueError('V2 requires a q11 soft target on every sample')
    probabilities, separator, encoded_id = channel.partition('|id=')
    if separator:
        decode_identity(channel)
    q = [float(x) for x in probabilities[4:].split(',')]
    validate_distribution(q)
    return q


def with_identity(channel: str, identity: str) -> str:
    decode_soft(channel)
    if '|id=' in channel or not isinstance(identity, str) or not identity:
        raise ValueError('Expected a nonempty evaluation identity on an untagged channel')
    return channel + '|id=' + base64.urlsafe_b64encode(identity.encode()).decode()


def decode_identity(channel: str) -> str | None:
    _, separator, encoded_id = channel.partition('|id=')
    if not separator:
        return None
    identity = base64.b64decode(encoded_id, altchars=b'-_', validate=True).decode()
    if not identity:
        raise ValueError('Empty evaluation identity')
    return identity
