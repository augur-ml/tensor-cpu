# Tensor CPU

CPU tensor operations for March inference and training work on dense,
row-major FP32 matrices. `TensorCpu.from_f32(rows, cols, data)` checks the shape
against a `NativeF32Arr` and wraps that storage. `TensorCpu.matmul(a, b)`
checks the inner dimensions and uses `Blas.matmul_f32` for the result.
`TensorCpu.matmul_transposed_lhs(a, b)` computes `aᵀ @ b` directly from
row-major storage and requires equal input row counts. The
`TensorCpu.row_major_offset_in_bounds` lemma gives the storage bound for a
valid row and column.

`TensorCpu.shape(matrix)` returns `(rows, cols)`.
`TensorCpu.data_f32(matrix)` returns the underlying native array with
March's copy-on-write semantics.

The matrix multiply uses the blocking FFI pool. The single-caller BLAS
benchmark measures its latency cost. Measurements under concurrent inference
are needed before choosing a direct-call policy.

Build with a March toolchain that provides the FP32 FFI helpers and a Forge
build that supports `[ffi] dependencies` and OS-specific FFI tables. The manifest
opts in to the native bindings owned by the sibling `blas` project. Forge
selects Accelerate on macOS or OpenBLAS on Linux. On Ubuntu, install
`libopenblas-dev`.

Add it to a project:

```toml
[deps]
tensor-cpu = { registry = "forge", version = "0.1.2", grant = ["IO.Foreign"] }
blas = { registry = "forge", version = "0.1.0", grant = ["IO.Foreign"] }

[ffi]
dependencies = ["blas"]
```

Build and test this repository with:

```sh
forge build
forge test
```
