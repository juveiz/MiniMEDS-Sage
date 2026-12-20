"""Byte-exact replica of the C reference (seeded KeyGen + Sign with the naive sampler)."""

from __future__ import annotations

from hashlib import shake_256

from sage.all import GF, identity_matrix, matrix, vector

from minimeds_sage import Tensor, ecanon
from minimeds_sage.signature import hash_challenges

SEED_LEN = 48  # cross_test e2e seeds rng.c with entropy[i] = i


class ShakeStream:
    """C's randombytes(): one SHAKE256 stream, read sequentially."""

    def __init__(self, seed: bytes) -> None:
        self.seed = seed
        self.buf = b""
        self.pos = 0

    def read(self, k: int) -> bytes:
        """Return the next k bytes of the stream."""
        if self.pos + k > len(self.buf):
            self.buf = shake_256(self.seed).digest(
                max(2 * len(self.buf), self.pos + k, 1024)
            )
        out = self.buf[self.pos : self.pos + k]
        self.pos += k
        return out


def rnd_gf(stream: ShakeStream, q: int, bits: int) -> int:
    """util.c rnd_GF(): 2 bytes little-endian, masked to `bits` bits, redrawn if >= q."""
    while True:
        b = stream.read(2)
        val = (b[0] | (b[1] << 8)) & ((1 << bits) - 1)
        if val < q:
            return val


def rnd_matrix(stream: ShakeStream, F, n: int, bits: int):
    """n x n matrix with entries drawn row-major by rnd_GF."""
    q = F.order()
    return matrix(F, n, n, [rnd_gf(stream, q, bits) for _ in range(n * n)])


def rnd_inv_matrix(stream: ShakeStream, F, n: int, bits: int):
    """util.c rnd_inv_matrix(): redraw the whole matrix until it is invertible."""
    while True:
        M = rnd_matrix(stream, F, n, bits)
        if M.is_invertible():
            return M


def fixed_piv_kernel(M):
    """Literal port of right_kernel_corank1_ct_fixed_piv (kernel.c): None where C fails."""
    n = M.nrows()
    F = M.base_ring()
    A = [list(row) for row in M.rows()]
    for r in range(n - 1):
        for r2 in range(r + 1, n):
            if A[r][r] == 0:
                for c in range(r, n):
                    A[r][c] += A[r2][c]
        if A[r][r] == 0:
            return None
        inv = 1 / A[r][r]
        for c in range(r, n):
            A[r][c] *= inv
        for r2 in range(r + 1, n):
            factor = A[r2][r]
            for c in range(r, n):
                A[r2][c] -= A[r][c] * factor
    if A[n - 1][n - 1] != 0:
        return None
    x = [F(0)] * n
    x[n - 1] = F(1)
    for r in range(n - 2, -1, -1):
        x[r] = -sum(A[r][c] * x[c] for c in range(r + 1, n))
    return vector(F, x)


def naive_point(stream: ShakeStream, T: Tensor, bits: int):
    """corank1_sampler_naive (corankone.c): draw u_0..u_{n-1} until T(u,-,-) has rank n-1."""
    q = T.F.order()
    while True:
        u = vector(T.F, [rnd_gf(stream, q, bits) for _ in range(T.n)])
        if T.contract_axis(0, u).rank() == T.n - 1:
            return u


def keygen_c(stream: ShakeStream, q: int, n: int, bits: int, log=print):
    """key_gen.c keygen(): return (T0, T1, A1^-1); log() narrates each step."""
    F = GF(q)
    # slice 0 = identity, slices 1..n-1 drawn row-major
    slices = [identity_matrix(F, n)] + [
        rnd_matrix(stream, F, n, bits) for _ in range(n - 1)
    ]
    T0 = Tensor(F, n, slices)
    log(f"  T0 drawn; stream position {stream.pos} bytes")
    A1 = rnd_inv_matrix(stream, F, n, bits)
    B1 = rnd_inv_matrix(stream, F, n, bits)
    C1 = rnd_inv_matrix(stream, F, n, bits)
    log(f"  A1,B1,C1 drawn; stream position {stream.pos} bytes")
    return T0, T0.transform(A1, B1, C1), A1.inverse()


def sign_c(
    stream: ShakeStream,
    T0: Tensor,
    A1_inv,
    l: int,
    t: int,
    msg: bytes,
    bits: int,
    log=print,
):
    """sign.c sign_sk() with the naive sampler: return (h bits, mu list); log() narrates each step."""
    F, n = T0.F, T0.n
    A = rnd_inv_matrix(stream, F, n, bits)
    B = rnd_inv_matrix(stream, F, n, bits)
    C = rnd_inv_matrix(stream, F, n, bits)
    T0p = T0.transform(A, B, C)
    A_inv = A.inverse()
    log(f"  blinding A,B,C drawn; stream position {stream.pos} bytes")

    cmts, xs = [], []
    for i in range(t):
        tries = 0
        while True:  # C retries the whole round (fresh point) on any failure
            tries += 1
            x = naive_point(stream, T0, bits)
            res = ecanon(T0p, A_inv * x, l, kernel=fixed_piv_kernel)
            if res is not None:
                break
            log(f"  round {i}: try {tries} rejected (walk/Scale failed), resampling")
        cmts.append(res[1])
        xs.append(x)
        log(
            f"  round {i}: ok after {tries} try(ies), x = {list(map(int, x))},"
            f" stream position {stream.pos}"
        )

    h = hash_challenges(cmts, msg, t)
    log(f"  challenge bits h = {''.join(map(str, h))}")
    mus = [x if bit == 0 else A1_inv * x for x, bit in zip(xs, h)]
    return h, mus
