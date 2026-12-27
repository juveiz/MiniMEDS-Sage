from __future__ import annotations

from hashlib import shake_256
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .isometry import Isometry
    from .sigma import Point, PublicKey, SigmaProtocol
    from .tensor import Tensor

Signature = tuple[list[int], list["Point"]]  # sigma = (d, (mu_0, ..., mu_{t-1}))


def encode_tensor(T: Tensor) -> bytes:
    """Serialise a tensor to bytes for hashing (2 bytes little-endian per entry, as in the C reference)."""
    n = T.n
    return b"".join(
        int(T.entry(a, b, c)).to_bytes(2, "little")
        for a in range(n)
        for b in range(n)
        for c in range(n)
    )


def hash_challenges(cmts: list[Tensor], msg: bytes, t: int) -> list[int]:
    """Alg 11, line 11: d <- Hash(T_0 | ... | T_{t-1} | m), as t challenge bits."""
    h = shake_256()
    for T in cmts:
        h.update(encode_tensor(T))
    h.update(msg)
    digest = h.digest((t + 7) // 8)
    return [(digest[i // 8] >> (i % 8)) & 1 for i in range(t)]


class MiniMeds:
    """miniMEDS signature scheme (Algorithms 10-12): Fiat-Shamir of the Alg 8 Σ-protocol."""

    def __init__(self, sigma: SigmaProtocol, t: int) -> None:
        self.sigma = sigma
        self.t = t

    def keygen(self) -> tuple[Isometry, PublicKey]:
        """Alg 10. KeyGen(): return (sk, pk)."""
        return self.sigma.keygen()

    def sign(
        self,
        sk: Isometry,
        pk: PublicKey,
        msg: bytes,
        points: list[Point] | None = None,
    ) -> Signature:
        """Alg 11. Sign(sk, pk, m): return sigma = (d, mu_0, ..., mu_{t-1}).

        points = (u_0, ..., u_{t-1}) fixes the corank-1 points (deterministic
        signing, used to cross-check against the C implementation).
        """
        cmts, states = [], []
        for i in range(self.t):  # lines 4-10
            cmt, u = self.sigma.commit(pk, None if points is None else points[i])
            cmts.append(cmt)
            states.append(u)
        d = hash_challenges(cmts, msg, self.t)  # line 11
        mus = [
            self.sigma.response(sk, u, ch) for u, ch in zip(states, d)
        ]  # lines 12-16
        return d, mus

    def verify(self, pk: PublicKey, msg: bytes, sig: Signature) -> bool:
        """Alg 12. Verify(pk, m, sigma): recompute the commitments and compare hashes."""
        d, mus = sig
        if len(d) != self.t or len(mus) != self.t:
            return False
        cmts = []
        for ch, mu in zip(d, mus):  # lines 2-7
            cmt = self.sigma.recompute_commitment(pk, ch, mu)
            if cmt is None:
                return False
            cmts.append(cmt)
        return hash_challenges(cmts, msg, self.t) == d  # lines 8-12
