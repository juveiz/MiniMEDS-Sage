from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from sage.all import diagonal_matrix, matrix, vector

if TYPE_CHECKING:
    from sage.structure.element import FieldElement, Matrix

    from .tensor import Tensor


def corank1_point(T: Tensor) -> list[FieldElement]:
    """Rejection-sample u until T(u, -, -) has rank n - 1."""
    while True:
        u = [T.F.random_element() for _ in range(T.n)]
        if T.contract_axis(0, u).rank() == T.n - 1:
            return u


def _in_span(F, L: list, x) -> bool:
    if not L:
        return False
    return matrix(F, L + [x]).rank() < len(L) + 1


Kernel = Callable[["Matrix"], "vector | None"]


def sage_kernel(M: Matrix):
    """Basis vector of the right kernel of M if it is 1-dimensional, else None."""
    K = M.right_kernel()
    return K.basis()[0] if K.dimension() == 1 else None


def corank1_walk(
    T: Tensor,
    u: list[FieldElement],
    steps: int | None = None,
    check_span: bool = True,
    kernel: Kernel = sage_kernel,
) -> tuple[Matrix, Matrix, Matrix] | None:
    """Walk u -> v -> w -> u' via 1-dim kernels; return (U, V, W) column matrices or None.

    kernel(M) returns a kernel vector of M or None (⊥); a custom one lets the walk
    reproduce the C kernel representative.
    """
    F = T.F
    n = T.n if steps is None else steps
    u_i = vector(F, u)

    LU: list = [u_i]
    LV: list = []
    LW: list = []

    for i in range(1, n + 1):
        # Right kernel of T(u,-,-)^T, i.e. v with T(u,v,-) = 0 (as in the C code)
        v_i = kernel(T.contract_axis(0, u_i).transpose())
        if v_i is None:
            return None
        if check_span and _in_span(F, LV, v_i):
            return None
        LV.append(v_i)

        w_i = kernel(T.contract_axis(1, v_i))
        if w_i is None:
            return None
        if check_span and _in_span(F, LW, w_i):
            return None
        LW.append(w_i)

        u_i = kernel(T.contract_axis(2, w_i).transpose())
        if u_i is None:
            return None
        if i == n:
            break
        if check_span and _in_span(F, LU, u_i):
            return None
        LU.append(u_i)

    return (
        matrix(F, LU).transpose(),
        matrix(F, LV).transpose(),
        matrix(F, LW).transpose(),
    )


def scale(T: Tensor) -> tuple[Matrix, Matrix, Matrix] | None:
    """Diagonal scaling (f, g, h) normalising fixed entries of T; None if a pivot is 0 or n < 5."""
    F = T.F
    l = T.n
    if l < 5:
        return None

    e = T.entry
    d1 = e(0, 1, 0)
    d2 = e(1, 2, 4)
    d3 = e(0, 2, 1)
    d4 = e(1, 0, 1)
    b3 = e(0, 2, 0)
    c5 = e(0, 1, 4)
    if 0 in (d1, d2, d3, d4, b3, c5):
        return None

    f = [F(0)] * l
    g = [F(0)] * l
    h = [F(0)] * l

    h[0] = F(1)
    g[1] = F(1)
    f[0] = 1 / d1
    f[1] = (b3 * c5) / (d1**2 * d2)
    h[1] = b3 / d3
    g[0] = 1 / (f[1] * h[1] * d4)

    for i in range(2, l):
        a_i = e(i, 1, 0)
        b_i = e(0, i, 0)
        c_i = e(0, 1, i)
        if 0 in (a_i, b_i, c_i):
            return None
        f[i] = d1 * f[0] / a_i
        g[i] = d1 * g[1] / b_i
        h[i] = d1 * h[0] / c_i

    return (
        diagonal_matrix(F, f),
        diagonal_matrix(F, g),
        diagonal_matrix(F, h),
    )


def ecanon(
    T: Tensor, u, l: int, check_span: bool = False, kernel: Kernel = sage_kernel
):
    """Alg 5: Ecanon(T, u) -> ((LU·F, LV·G, LW·H), T_C) or None.

    check_span=False matches the C reference, which omits the span checks of
    Alg 6 (lines 5, 8, 13); Scale rejects the degenerate cases. Use True for
    the paper-literal walk.
    """
    walk = corank1_walk(T, u, steps=l, check_span=check_span, kernel=kernel)
    if walk is None:
        return None
    R = T.transform(*walk)
    fgh = scale(R)
    if fgh is None:
        return None
    LU, LV, LW = walk
    F, G, H = fgh
    return (LU * F, LV * G, LW * H), R.transform(*fgh)
