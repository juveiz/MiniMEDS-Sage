"""Cross-check the Sage implementation against the C reference (ref/cross_test)."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from c_compat import SEED_LEN, ShakeStream, keygen_c, sign_c
from sage.all import identity_matrix, matrix, randint, set_random_seed, vector

from minimeds_sage import (
    Isometry,
    MiniMeds,
    SigmaProtocol,
    Tensor,
    TensorSpace,
    corank1_point,
    corank1_walk,
    scale,
)

# LEVEL -> (q, n, l); must match ref/config.h of the compiled cross_test
DEFAULT_DIR = Path(__file__).resolve().parent / "cross_check_out"

MODES = ["walk", "scale", "sign", "verify"]
LEVELS = {
    0: (101, 6, 5),
    1: (4093, 25, 9),
    3: (4093, 34, 11),
    5: (4093, 44, 12),
}
# LEVEL -> number of rounds t (level 0 is a toy value, Sage-only)
ROUNDS = {0: 8, 1: 128, 3: 192, 5: 256}
MSG_LEN = 16
# LEVEL -> GFq_bits of ref/config.h (rnd_GF mask)
BITS = {0: 7, 1: 12, 3: 12, 5: 12}


def flat(T: Tensor) -> list[int]:
    """Flatten T to n^3 ints in abc order (T[a][b][c]), as the C code stores it."""
    n = T.n
    return [int(T.entry(a, b, c)) for a in range(n) for b in range(n) for c in range(n)]


def from_flat(space: TensorSpace, vals: list[int]) -> Tensor:
    """Inverse of `flat`: build a Tensor from n^3 ints in abc order."""
    n, F = space.n, space.F
    slices = [matrix(F, n, n, vals[a * n * n : (a + 1) * n * n]) for a in range(n)]
    return Tensor(F, n, slices)


def write_ints(path: Path, *chunks: list[int]) -> None:
    """Write one line of space-separated ints per chunk."""
    path.write_text("\n".join(" ".join(map(str, c)) for c in chunks) + "\n")


def read_ints(path: Path) -> list[int]:
    """Read all ints of a file, ignoring line structure."""
    return [int(x) for x in path.read_text().split()]


def read_lines(path: Path) -> list[list[int]]:
    """Read a file as one list of ints per line."""
    return [[int(x) for x in line.split()] for line in path.read_text().splitlines()]


def parse_out(path: Path) -> dict[str, list[int]]:
    """Parse C output lines `key v1 v2 ...` into {key: [ints]}; skip other lines (debug prints)."""
    out = {}
    for line in path.read_text().splitlines():
        key, *vals = line.split() or [""]
        if key and all(v.isdigit() for v in vals):
            out[key] = [int(v) for v in vals]
    return out


def normalize(v):
    """Scale v so that its first non-zero entry is 1."""
    for x in v:
        if x != 0:
            return v / x
    return v


def make_scheme(args) -> tuple[TensorSpace, MiniMeds]:
    """Return (TensorSpace(q, n), MiniMeds) for args.level."""
    q, n, l = LEVELS[args.level]
    space = TensorSpace(q, n)
    return space, MiniMeds(SigmaProtocol(space, l), ROUNDS[args.level])


def gen_walk(args, dirpath: Path) -> None:
    """Write in_walk.txt: T (n^3) | u (n), a random tensor and corank-1 point."""
    q, n, _ = LEVELS[args.level]
    set_random_seed(args.seed)
    T = TensorSpace(q, n).random_tensor()
    u = corank1_point(T)
    write_ints(dirpath / "in_walk.txt", flat(T), [int(x) for x in u])


def gen_scale(args, dirpath: Path) -> None:
    """Write in_scale.txt: R (l^3), a random l x l x l tensor."""
    q, _, l = LEVELS[args.level]
    set_random_seed(args.seed)
    R = TensorSpace(q, l).random_tensor()
    write_ints(dirpath / "in_scale.txt", flat(R))


def gen_sign(args, dirpath: Path) -> None:
    """Write in_sign.txt: T0 (n^3) | T1 (n^3) | A1^-1 (n*n, row-major) | msg | u_0..u_{t-1} (t*n)."""
    _, scheme = make_scheme(args)
    set_random_seed(args.seed)
    sk, pk = scheme.keygen()
    # points for which Ecanon(T0, u) succeeds, so Sage never fails on them
    points = [scheme.sigma.commit(pk)[1] for _ in range(scheme.t)]
    msg = [randint(0, 255) for _ in range(MSG_LEN)]
    write_ints(
        dirpath / "in_sign.txt",
        flat(pk[0]),
        flat(pk[1]),
        [int(x) for x in sk.A.inverse().list()],
        msg,
        [int(x) for u in points for x in u],
    )


def gen_verify(args, dirpath: Path) -> None:
    """Write in_verify.txt: T0 | T1 | msg | h (t bits) | mu (t*n); valid for even seeds, one mu entry tampered for odd."""
    space, scheme = make_scheme(args)
    set_random_seed(args.seed)
    sk, pk = scheme.keygen()
    msg = [randint(0, 255) for _ in range(MSG_LEN)]
    d, mus = scheme.sign(sk, pk, bytes(msg))
    mu = [int(x) for m in mus for x in m]
    if args.seed % 2 == 1:  # odd seeds: tamper with one response entry
        mu[0] = (mu[0] + 1) % space.F.order()
    write_ints(dirpath / "in_verify.txt", flat(pk[0]), flat(pk[1]), msg, d, mu)


def check_walk(args, dirpath: Path) -> list[str]:
    """Compare out_walk.txt with Sage: walk_ok, LU/LV/LW (normalised columns), scale_ok and CF."""
    q, n, l = LEVELS[args.level]
    space = TensorSpace(q, n)
    F = space.F
    errors: list[str] = []

    vals = read_ints(dirpath / "in_walk.txt")
    T, u = from_flat(space, vals[: n**3]), vals[n**3 :]
    out = parse_out(dirpath / "out_walk.txt")

    if out.get("params") != [q, n, l]:
        return [f"params mismatch: C {out.get('params')} vs script {[q, n, l]}"]

    walk = corank1_walk(T, u, steps=l, check_span=False)
    c_ok, s_ok = out["walk_ok"][0] == 1, walk is not None

    if args.kernel == "fixed_piv" and not c_ok:
        pass  # fixed_piv may reject valid corank-1 matrices (Sec. 6.1)
    elif c_ok != s_ok:
        errors.append(f"walk_ok: C {c_ok} vs Sage {s_ok}")
    elif c_ok:
        for name, M in zip(("LU", "LV", "LW"), walk):
            cols = out[name]
            for j in range(l):
                vc = normalize(vector(F, cols[j * n : (j + 1) * n]))
                vs = normalize(M.column(j))
                if vc != vs:
                    errors.append(f"{name} column {j}: C {vc} vs Sage {vs}")

        R = T.transform(*walk)
        fgh = scale(R)
        sc_ok = out["scale_ok"][0] == 1
        if sc_ok != (fgh is not None):
            errors.append(f"walk scale_ok: C {sc_ok} vs Sage {fgh is not None}")
        elif sc_ok and out["CF"] != flat(R.transform(*fgh)):
            errors.append("walk CF differs")
    return errors


def check_scale(args, dirpath: Path) -> list[str]:
    """Compare out_scale.txt with Sage: scale_ok, f, g, h and CF (same R on both sides)."""
    q, _, l = LEVELS[args.level]
    errors: list[str] = []
    R = from_flat(TensorSpace(q, l), read_ints(dirpath / "in_scale.txt"))
    out = parse_out(dirpath / "out_scale.txt")
    fgh = scale(R)
    sc_ok = out["scale_ok"][0] == 1

    if sc_ok != (fgh is not None):
        errors.append(f"scale_ok: C {sc_ok} vs Sage {fgh is not None}")
    elif sc_ok:
        for name, D in zip("fgh", fgh):
            if out[name] != [int(x) for x in D.diagonal()]:
                errors.append(f"{name}: C {out[name]} vs Sage {list(D.diagonal())}")
        if out["CF"] != flat(R.transform(*fgh)):
            errors.append("scale CF differs")
    return errors


def split_vectors(F, vals: list[int], n: int) -> list:
    """Split a flat list of ints into vectors of length n over F."""
    return [vector(F, vals[i : i + n]) for i in range(0, len(vals), n)]


def check_sign(args, dirpath: Path) -> list[str]:
    """Compare out_sign.txt with Sage: h and mu must be equal, and Sage must accept C's signature.

    sign_ok = 0 in C is skipped (fixed_piv rejects ~1/q of the valid matrices).
    """
    q, n, l = LEVELS[args.level]
    space, scheme = make_scheme(args)
    F, t = space.F, scheme.t
    T0, T1, a_inv, msg, pts = read_lines(dirpath / "in_sign.txt")
    pk = (from_flat(space, T0), from_flat(space, T1))
    one = identity_matrix(F, n)
    sk = Isometry(matrix(F, n, n, a_inv).inverse(), one, one)
    out = parse_out(dirpath / "out_sign.txt")

    if out.get("params") != [q, n, l, t]:
        return [f"params mismatch: C {out.get('params')} vs script {[q, n, l, t]}"]
    if out["sign_ok"][0] != 1:
        return []

    try:
        d, mus = scheme.sign(sk, pk, bytes(msg), split_vectors(F, pts, n))
    except ValueError as e:
        return [f"Sage sign failed on the fixed points: {e}"]

    errors: list[str] = []
    if out["h"] != d:
        errors.append("sign: challenge bits h differ")
    if out["mu"] != [int(x) for m in mus for x in m]:
        errors.append("sign: responses mu differ")
    sig_c = (out["h"], split_vectors(F, out["mu"], n))
    if not scheme.verify(pk, bytes(msg), sig_c):
        errors.append("sign: Sage rejects the signature produced by C")
    return errors


def check_verify(args, dirpath: Path) -> list[str]:
    """Compare out_verify.txt with Sage: verify_ok must equal Sage's verdict."""
    q, n, l = LEVELS[args.level]
    space, scheme = make_scheme(args)
    F, t = space.F, scheme.t
    T0, T1, msg, d, mu = read_lines(dirpath / "in_verify.txt")
    pk = (from_flat(space, T0), from_flat(space, T1))
    out = parse_out(dirpath / "out_verify.txt")

    if out.get("params") != [q, n, l, t]:
        return [f"params mismatch: C {out.get('params')} vs script {[q, n, l, t]}"]
    s_ok = scheme.verify(pk, bytes(msg), (d, split_vectors(F, mu, n)))
    c_ok = out["verify_ok"][0] == 1
    if c_ok != s_ok:
        return [f"verify_ok: C {c_ok} vs Sage {s_ok}"]
    return []


def check_e2e(args, dirpath: Path) -> list[str]:
    """Replay the seeded C KeyGen + Sign in Sage (c_compat) and compare T0, T1, A1^-1, h, mu.

    Needs the C side built with `make NAIVE=1` and out_e2e.txt from `cross_test e2e <seed>`;
    the first mismatch is reported (keygen first), since later values depend on the stream.
    """
    q, n, l = LEVELS[args.level]
    t, bits = ROUNDS[args.level], BITS[args.level]
    out = parse_out(dirpath / "out_e2e.txt")
    if out.get("params") != [q, n, l, t]:
        return [f"params mismatch: C {out.get('params')} vs script {[q, n, l, t]}"]

    print(f"[e2e] level {args.level}: q={q} n={n} l={l} t={t} seed={args.seed}")
    print("[e2e] Sage replays keygen with the same SHAKE256 stream as C:")
    stream = ShakeStream(bytes((i + args.seed) % 256 for i in range(SEED_LEN)))
    T0, T1, a_inv = keygen_c(stream, q, n, bits)

    errors: list[str] = []
    for name, got, want in (
        ("T0", out["T0"], flat(T0)),
        ("T1", out["T1"], flat(T1)),
        ("A1inv", out["A1inv"], [int(x) for x in a_inv.list()]),
    ):
        same = got == want
        diff = sum(g != w for g, w in zip(got, want))
        print(
            f"[e2e] keygen {name}: {'match' if same else f'DIFFERS ({diff}/{len(want)} entries)'}"
        )
        if not same:
            errors.append(f"e2e keygen: {name} differs")

    if errors:
        print("[e2e] keygen mismatch: skipping sign (the streams are out of step)")
        return errors

    print(f"[e2e] C sign_ok = {out['sign_ok'][0]}")

    if out["sign_ok"][0] != 1:
        return ["e2e sign: C sign_ok = 0 (retry budget exhausted)"]

    print("[e2e] Sage replays sign:")

    h, mus = sign_c(stream, T0, a_inv, l, t, bytes(range(MSG_LEN)), bits)

    print(f"[e2e] C    h = {''.join(map(str, out['h']))}")
    print(f"[e2e] Sage h = {''.join(map(str, h))}")

    mu = [int(x) for m in mus for x in m]

    for name, same in (("h", out["h"] == h), ("mu", out["mu"] == mu)):
        print(f"[e2e] sign {name}: {'match' if same else 'DIFFERS'}")
        if not same:
            errors.append(f"e2e sign: {name} differs")
    if out["mu"] != mu:
        bad = [
            i
            for i in range(t)
            if out["mu"][i * n : (i + 1) * n] != mu[i * n : (i + 1) * n]
        ]
        print(f"[e2e] mu differs in rounds {bad}")
    return errors


def gen(args, dirpath: Path) -> None:
    """Write the Sage -> C input files of all modes."""
    gens = {
        "walk": gen_walk,
        "scale": gen_scale,
        "sign": gen_sign,
        "verify": gen_verify,
    }
    for mode in args.modes:
        gens[mode](args, dirpath)


def check(args, dirpath: Path) -> list[str]:
    """Compare every out_<mode>.txt with Sage; return the mismatches."""
    errors: list[str] = []
    checks = {
        "walk": check_walk,
        "scale": check_scale,
        "sign": check_sign,
        "verify": check_verify,
    }
    for mode in args.modes:
        errors += checks[mode](args, dirpath)
    if args.modes == MODES and (dirpath / "out_e2e.txt").exists():
        errors += check_e2e(args, dirpath)
    return errors


def run(args, dirpath: Path) -> list[str]:
    """For each seed: gen, run `cross_test <mode>` for all modes, check; return all mismatches."""
    failures: list[str] = []
    t_gen = t_c = t_check = 0.0
    for case in range(args.cases):
        args.seed = args.first_seed + case
        t0 = time.perf_counter()
        gen(args, dirpath)
        t_gen += time.perf_counter() - t0
        t0 = time.perf_counter()
        for mode, extra in (
            ("walk", [args.kernel]),
            ("scale", []),
            ("sign", []),
            ("verify", []),
        ):
            if mode not in args.modes:
                continue
            with (
                open(dirpath / f"in_{mode}.txt") as fin,
                open(dirpath / f"out_{mode}.txt", "w") as fout,
            ):
                subprocess.run(
                    [args.bin, mode, *extra], stdin=fin, stdout=fout, check=True
                )
        if args.e2e:
            with open(dirpath / "out_e2e.txt", "w") as fout:
                subprocess.run(
                    [args.bin, "e2e", str(args.seed)], stdout=fout, check=True
                )
        t_c += time.perf_counter() - t0
        t0 = time.perf_counter()
        failures += [f"seed {args.seed}: {e}" for e in check(args, dirpath)]
        t_check += time.perf_counter() - t0
    print(
        f"TIMING sage_gen={t_gen:.2f}s c_run={t_c:.2f}s sage_check={t_check:.2f}s "
        f"cases={args.cases}"
    )
    return failures


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--level", type=int, default=0, choices=sorted(LEVELS))
    p.add_argument(
        "--dir", type=Path, default=DEFAULT_DIR, help="folder for in_/out_ files"
    )
    p.add_argument(
        "--modes",
        default=",".join(MODES),
        help="comma-separated modes to generate/run/check, e.g. verify,sign "
        "(default: all four; e2e is checked only with all four)",
    )
    p.add_argument("--kernel", default="fast", choices=("fast", "fixed_piv"))
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen", help="write in_<mode>.txt for all modes")
    g.add_argument("--seed", type=int, default=0)

    c = sub.add_parser("check", help="compare out_<mode>.txt with Sage")
    c.add_argument("--seed", type=int, default=0, help="seed of out_e2e.txt")

    r = sub.add_parser("run", help="gen + run C + check, many seeds")
    r.add_argument(
        "--e2e",
        action="store_true",
        help="also run the seeded e2e mode (C built with NAIVE=1)",
    )
    r.add_argument("--bin", required=True, help="path to ref/cross_test")
    r.add_argument("--cases", type=int, default=100)
    r.add_argument("--first-seed", type=int, default=0)

    args = p.parse_args()
    args.modes = args.modes.split(",")
    bad = [m for m in args.modes if m not in MODES]
    if bad:
        p.error(f"unknown mode(s) {bad}; choose from {MODES}")
    args.dir.mkdir(parents=True, exist_ok=True)

    if args.cmd == "gen":
        gen(args, args.dir)
        print(f"wrote in_<mode>.txt for all modes in {args.dir}")
        return

    errors = check(args, args.dir) if args.cmd == "check" else run(args, args.dir)
    for e in errors:
        print("MISMATCH", e)
    total = 1 if args.cmd == "check" else args.cases
    status = "FAIL" if errors else "OK"
    print(f"{status}: {len(errors)} mismatch(es) over {total} case(s)")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
