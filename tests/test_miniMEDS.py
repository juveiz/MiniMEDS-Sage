import pytest

from minimeds_sage import SigmaProtocol, TensorSpace
from minimeds_sage.miniMEDS import MiniMeds


@pytest.fixture
def scheme():
    return MiniMeds(SigmaProtocol(TensorSpace(q=101, n=6), l=5), t=8)


def test_sign_verify_roundtrip(scheme):
    sk, pk = scheme.keygen()
    sig = scheme.sign(sk, pk, b"hello")
    assert scheme.verify(pk, b"hello", sig)


def test_wrong_message_rejected(scheme):
    sk, pk = scheme.keygen()
    sig = scheme.sign(sk, pk, b"hello")
    assert not scheme.verify(pk, b"hellp", sig)


def test_tampered_challenge_rejected(scheme):
    sk, pk = scheme.keygen()
    d, mus = scheme.sign(sk, pk, b"hello")
    d = [1 - d[0], *d[1:]]
    assert not scheme.verify(pk, b"hello", (d, mus))


def test_tampered_response_rejected(scheme):
    sk, pk = scheme.keygen()
    d, mus = scheme.sign(sk, pk, b"hello")
    mu = mus[0].parent().random_element()
    assert not scheme.verify(pk, b"hello", (d, [mu, *mus[1:]]))


def test_fixed_points_deterministic(scheme):
    sk, pk = scheme.keygen()
    points = [scheme.sigma.commit(pk)[1] for _ in range(scheme.t)]
    sig1 = scheme.sign(sk, pk, b"hello", points)
    sig2 = scheme.sign(sk, pk, b"hello", points)
    assert sig1 == sig2
    assert scheme.verify(pk, b"hello", sig1)
