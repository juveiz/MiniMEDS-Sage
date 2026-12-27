import pytest
from sage.all import matrix, vector

from minimeds_sage import TensorSpace, corank1_point, corank1_walk, ecanon, scale

L = 5  # shortened walk parameter for the toy parameters (q=101, n=6)


def _walk(T, steps=None):
    """Walk from a fresh corank-1 point, retrying until it does not return None."""
    for _ in range(50):
        u = corank1_point(T)
        res = corank1_walk(T, u, steps=steps, check_span=False)
        if res is not None:
            return u, res
    pytest.fail("corank1_walk always returned None")


def _scaled_tensor(space):
    for _ in range(50):
        T = space.random_tensor()
        fgh = scale(T)
        if fgh is not None:
            return T, fgh
    pytest.fail("scale always returned None")


def test_walk_columns_are_kernels(space):
    """Each step of Alg 6: T(u_i,v_i,-) = 0, T(-,v_i,w_i) = 0, T(u_{i+1},-,w_i) = 0."""
    T = space.random_tensor()
    u, (U, V, W) = _walk(T, steps=L)
    assert (U.ncols(), V.ncols(), W.ncols()) == (L, L, L)
    for i in range(L):
        assert T.contract_axis(0, U.column(i)).transpose() * V.column(i) == 0
        assert T.contract_axis(1, V.column(i)) * W.column(i) == 0
    for i in range(L - 1):
        assert T.contract_axis(2, W.column(i)).transpose() * U.column(i + 1) == 0
    assert list(U.column(0)) == list(u)


def test_walk_full_length_is_square(space):
    T = space.random_tensor()
    _, (U, V, W) = _walk(T)
    assert U.dimensions() == V.dimensions() == W.dimensions() == (space.n, space.n)


def test_walk_equivariant(space):
    """Walking T1 = phi(T0) from A^-1 u0 gives the columns of the T0 walk, up to scalars."""
    T0 = space.random_tensor()
    phi = space.group.random_element()
    T1 = phi.act(T0)
    for _ in range(50):
        u0 = corank1_point(T0)
        w0 = corank1_walk(T0, u0, steps=L, check_span=False)
        w1 = corank1_walk(
            T1, list(phi.A.inverse() * vector(space.F, u0)), steps=L, check_span=False
        )
        if w0 is not None and w1 is not None:
            break
    else:
        pytest.fail("no successful walk pair")
    for M0, M1, X in zip(w0, w1, (phi.A, phi.B, phi.C)):
        for i in range(L):
            pair = X.inverse() * M0.column(i), M1.column(i)
            assert matrix(space.F, list(pair)).rank() == 1


def test_scale_normalises_fixed_entries(space):
    T, (f, g, h) = _scaled_tensor(space)
    S = T.transform(f, g, h)
    e = S.entry
    fixed = [e(0, 1, 0), e(1, 2, 4), e(0, 2, 1), e(1, 0, 1), e(0, 2, 0), e(0, 1, 4)]
    assert all(x == 1 for x in fixed)
    for i in range(2, space.n):
        assert e(i, 1, 0) == e(0, i, 0) == e(0, 1, i) == 1


def test_scale_is_diagonal_invertible(space):
    _, (f, g, h) = _scaled_tensor(space)
    for D in (f, g, h):
        assert D.is_diagonal()
        assert D.is_invertible()


def test_ecanon_output_is_transform(space):
    """Alg 5: the returned isometry maps T onto the returned canonical form T_C."""
    T = space.random_tensor()
    for _ in range(50):
        res = ecanon(T, corank1_point(T), L)
        if res is not None:
            break
    else:
        pytest.fail("ecanon always returned None")
    (A, B, C), T_C = res
    assert T.transform(A, B, C) == T_C


def test_ecanon_is_canonical(space):
    """Isometric tensors with corresponding points give the same canonical form."""
    T0 = space.random_tensor()
    phi = space.group.random_element()
    T1 = phi.act(T0)
    for _ in range(50):
        u0 = corank1_point(T0)
        c0 = ecanon(T0, u0, L)
        c1 = ecanon(T1, list(phi.A.inverse() * vector(space.F, u0)), L)
        if c0 is not None and c1 is not None:
            assert c0[1] == c1[1]
            return
    pytest.fail("no successful ecanon pair")


def test_ecanon_small_n_returns_none():
    T = TensorSpace(q=101, n=4).random_tensor()
    assert ecanon(T, corank1_point(T), 3) is None
