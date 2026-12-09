# numkit/linalg

[![License: 0BSD](https://img.shields.io/badge/License-0BSD-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://en.wikipedia.org/wiki/C%2B%2B20)

Dense linear algebra module for **[NumKit](https://github.com/numkit/numkit)**, built on `numkit_value`, `keel::linalg`, `keel::vmath`, `keel::random`, and `stem::poly` with optional Google Highway SIMD acceleration (`NUMKIT_WITH_SIMD`).

---

## SAST Tools

[![PVS-Studio](https://img.shields.io/badge/PVS--Studio-SAST%20Verified-01a8e5?style=for-the-badge)](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source)

[PVS-Studio](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source) - static code analyzer for Enterprise (C, C++, C#, Go, and Java) and Web (JS and TS) development.

---

## Features

- **Matrix Decompositions & Factor Updates (`include/numkit/linalg.hpp`)**: `chol`, `lu`, `qr`, `svd`, `ldl`, `qz`, `ordqz`, `gsvd`, `ordschur`, `hess`, `schur`, `balance`, `cholupdate`, `qrupdate`, `qrinsert`, `qrdelete`.
- **Eigenvalues, Singular Values & Subspaces**: `eig`, `eigs`, `svds`, `svdsketch`, `svdappend`, `condeig`, `pinv`, `orth`, `null`, `subspace`.
- **Solvers, Norms & Properties**: Linear system and least-squares solvers, `norm`, `vecnorm`, `normest`, `inv`, `trace`, `det`, `rank`, `cond`, `rcond`, `condest`, `cross`, `dot`, `kron`.
- **Matrix Functions, Predicates & Page Operations**: Matrix functions, structure predicates, page-wise batched linear algebra, structured/diagonal transformations, and gallery/test matrices.

---

## Building & Testing

CMake target: `numkit_linalg` (alias `numkit::linalg`), test binary: `numkit_linalg_test` (`tests/cpp_api_test.cpp`).

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

---

## License

This software is released under the **[BSD Zero Clause License (0BSD)](LICENSE)**.
