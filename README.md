# miniMeds-Sage

A readable SageMath reference implementation of **miniMEDS** (Blom, Lamorgese, Niederhagen, Ran, Samardjiska, *"miniMEDS: Short GMW Signatures from Isometry Hints"*), written for the SDU project DM8113.

The code mirrors the paper's notation and every docstring cites the algorithm it implements. Priorities are readability and correctness, not speed or constant-time behaviour. The default parameters are small toy parameters and are **insecure**.

## What is implemented

| Paper | Code |
|---|---|
| Alg 3 / 5 / 6 / 7: canonical form, `Ecanon`, `Corank1Walk` (shortened walk `l`), `Scale` | `src/minimeds_sage/canonical.py` |
| Naive rejection corank-1 sampler | `canonical.py::corank1_point` |
| Alg 8: Σ-protocol | `src/minimeds_sage/sigma.py` |
| Alg 10–12: `KeyGen`, `Sign`, `Verify` (Fiat–Shamir) | `src/minimeds_sage/signature.py` |
| Tensors, isometries, parameters | `tensor.py`, `isometry.py`, `params.py` |

Not implemented: the Alg 9 BSGS-FLV sampler, seed trees and fixed-weight challenges, and the threshold, ring and blind variants.

## Setup

The environment is managed with [pixi](https://pixi.sh) (SageMath >= 10.9):

```
pixi install
```

## Usage

```python
from minimeds_sage import MiniMeds, SigmaProtocol, TensorSpace

space = TensorSpace(q=101, n=6)
scheme = MiniMeds(SigmaProtocol(space, l=5), t=8)   # toy parameters

sk, pk = scheme.keygen()
sig = scheme.sign(sk, pk, b"hello")
assert scheme.verify(pk, b"hello", sig)
```

## Development

```
pixi run test        # pytest tests
pixi run lint        # ruff check
pixi run fmt         # ruff format
pixi run check       # fmt-check + lint + test
pixi run demo        # scripts/demo_keygen.py
```

## Cross-check against the C reference

`scripts/cross_check.py` compares this implementation with the original C code (`MiniMEDS/ref`) through `cross_test.c`. Two kinds of check:

- **Component checks** (`walk`, `scale`, `sign`, `verify`): Sage generates inputs, C processes them, and the results are compared (kernel vectors after normalisation, canonical form, challenge bits, responses, verification verdicts).
- **End-to-end check** (`e2e`): both sides start from the same SHAKE256 seed, replay `KeyGen` and `Sign` with the same random stream, and must produce byte-identical T0, T1, A1⁻¹, `h` and `mu`. It uses the naive sampler instead of FLV, and `scripts/c_compat.py` holds the Sage replica of the C behaviour (stream, `rnd_GF`, `fixed_piv` kernel). The output is verbose: stream positions, rounds, retries and per-value verdicts.

Build the C side at the toy level (must match `--level`):

```
cd ../MiniMEDS/ref
make clean && make BIN=cross_test LEVEL=0 NAIVE=1
cd ../../miniMeds-Sage
```

Run several seeds, including the end-to-end check:

```
pixi run python scripts/cross_check.py --level 0 --dir /tmp/xc run \
    --bin ../MiniMEDS/ref/cross_test --cases 5 --e2e
```

The last line is `OK: 0 mismatch(es) over N case(s)` when everything agrees. `gen` and `check` run the two halves separately. Levels 1, 3 and 5 use the real parameters (q = 4093) and are very slow in Sage (minutes per case), so level 0 is the default.

## Report

The project report (LaTeX, SDU thesis template) is in [`report/`](report/): sources in `report/Chapters`, entry point `report/main.tex`, build with `make` inside that folder. The compiled PDF is `report/miniMeds_python-Juan_Velasco.pdf`.

## Layout

```
src/minimeds_sage/   library
tests/               pytest suite
scripts/             cross_check.py, c_compat.py, demo_keygen.py
report/              LaTeX report (main.tex, Chapters/, PDF)
```
