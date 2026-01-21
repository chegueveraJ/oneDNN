Dropout {#dev_guide_op_dropout}
============================

## General

Dropout operation is a regularization technique that randomly zeroes elements of
the input tensor during training, scaling the outputs to maintain the expected
sum. It is defined as:

- **Forward (Training):**
  for each element \f$i\f$ of the input tensor \f$src\f$:
  \f[
  mask_i \sim \mathrm{Bernoulli}(1-p) \\
  dst_i = \frac{src_i \cdot mask_i}{1-p}
  \f]
  where \f$mask\f$ is a tensor of the same shape as \f$src\f$.

- **Forward (Inference):**
  \f[
  dst_i = src_i
  \f]

- **Backward:**
  given gradient \f$diff\_dst\f$ and \f$mask\f$:
  \f[
  diff\_src_i = \frac{diff\_dst_i \cdot mask_i}{1-p}
  \f]

The Dropout operation uses the Philox algorithm for random number generation,
with reproducibility ensured by the `seed` and `offset` inputs.

## Execution arguments

The inputs and outputs must be provided according to the following index order
when constructing an operation.

### Inputs

| Index | Argument Name | Description                | Required or Optional |
|:------|:--------------|:---------------------------|:---------------------|
| 0     | `src`         | Input tensor               | Required             |
| 1     | `seed`        | Random seed                | Required             |
| 2     | `offset`      | Random offset              | Required             |
| 3     | `probability` | Dropout probability        | Required             |

### Outputs

| Index | Argument Name | Description                | Required or Optional |
|:------|:--------------|:---------------------------|:---------------------|
| 0     | `dst`         | Output tensor              | Required             |
| 1     | `mask`        | Dropout mask               | Optional             |

## Supported data types

Dropout operation supports the following data type combinations.

| src   | dst   | mask | seed  | offset | probability |
|:------|:------|:-----|:------|:-------|:------------|
| f32   | f32   | u8   | u64   | u64    | f32         |
| bf16  | bf16  | u8   | u64   | u64    | f32         |
| f16   | f16   | u8   | u64   | u64    | f32         |
