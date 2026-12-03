# KDA Optimizations on Ascend 950

The 950 backend uses the `flash_kda_npu.fwd` API and the Pre-Gram → Solve/WU →
persistent K2 pipeline. It adapts matrix layouts, Vector register arithmetic and
Cube/Vector data exchange for `dav-3510`. With the default chunk=64, row-wise
triangular-solve VF, Pre-Gram prefix/row VF and K2 direct C/V are enabled.
See the [950 benchmark](../BENCHMARK_950.md) for latency and FLA comparisons.

## 1. Computation and Optimization Targets

| Stage | Main computation | 950 optimization |
| --- | --- | --- |
| Pre-Gram | Q/K normalization, gate/beta activation, gate prefixes and Gram matrices | Keep prefix sums and row-wise arithmetic in registers; use 950 NZ loading layouts on Cube |
| Solve/WU | Triangular inversion, block coupling and W/U generation | Retain the active solve row in registers; split chunk=64 into two 32×32 diagonal blocks and fuse assembly with W/U |
| Persistent K2 | Sequential state updates and output generation | Retain FP32 state in AIV UB; send BF16 operands directly to AIC L1 and return FP32 products directly to AIV UB |

Pre-Gram and Solve parallelize across chunks and heads. K2 must advance state in
sequence order. Pre-Gram therefore targets Vector instructions and UB traffic,
Solve targets dependent row operations, and K2 targets GM round trips during
Cube/Vector exchange.

## 2. Matrix Layouts and Data Paths for dav-3510

[common.h](../csrc/ascendc950/common.h) implements loading, conversion and output.
The 950 L0A fractal grid is ordered by K, then M, while the shared L1 staging
layout consists of consecutive 16-row NZ bands. `LoadAFromBands` rearranges these
blocks during MTE1 loading while preserving the upstream GM/L1 storage contract.
Complete NZ matrices use `LoadData2DParamsV2`, with transpose and stride settings
chosen for each operand.

```text
Shared GM handoff: Vector UB → GM → Cube L1 → L0A/L0B → L0C → GM → Vector UB
950 K2 direct C/V: Vector UB ─────→ Cube L1 → L0A/L0B → L0C ─────→ Vector UB
```

`UbToL1Nz` uses explicit MTE3 copies to transfer ND operands into L1 NZ in
16-column blocks. `L0cToUb` uses `FixpipeParamsArch3510` to write into the two
AIV receive regions. Cube operands retain their BF16 rounding boundaries;
products return to Vector in FP32. Chunk 64 with row VF also uses direct C/V
inside Pre-Gram.

## 3. Pre-Gram: Reducing UB Traffic in Vector Arithmetic

The implementation is in [pre_gram.h](../csrc/ascendc950/pre_gram.h), called by the
shared [Pre-Gram kernel](../csrc/ascendc/fwd_kernel1_pre_gram.cpp).

### Register-resident gate prefixes

`GatePrefixVF` divides the 128 dimensions into two 64-lane halves and processes
eight rows at a time. It preserves the FP32 addition order within each group and
keeps the preceding group's total in registers. This removes reads of prefix
values just written to UB within the same VF invocation. Scaling after the
prefix sum retains its arithmetic boundary.

### Fused row-wise exponentials, products and BF16 conversion

`PublicRowsVF` generates Qg, Rk, Rv and Kg; `GramRowsVF` generates Gram operands.
Each invocation loads a row of gate values, Q/K and beta, performs exponentials,
products and BF16 conversion in registers, then writes the operands directly.

Q/K squaring, row reduction, Rsqrt and normalization rounding remain unchanged.
VF receives Q/K after BF16 normalization rounding and conversion back to FP32.
Subsequent products execute separately, with RINT conversion. For chunk=64, the
correction across the two 32-row bands retains its own arithmetic chain. These
boundaries determine the values used by recurrence.

### Pre-Gram direct C/V

[fwd_kernel1_pre_gram_cv.cpp](../csrc/ascendc950/fwd_kernel1_pre_gram_cv.cpp) uses
two L1 slots so Vector can prepare the next item while Cube reads the preceding
one. READY/DONE handshakes protect operands and results before slot reuse.
FP32 L and BF16 Aqk go to GM for the subsequent kernels.

With row VF enabled, Vector rounds and stores Gram operands directly in NZ
panels. Each panel needs one strided UB-to-L1 transfer per operand. This saves
the GM workspace for intermediate operands and raw Gram products. In both
paths, a `V_MTE2` event protects the last Vector read of the FP32 gate buffer
before MTE2 overwrites it.

On the six 950DT cases in section 5, direct Pre-Gram reduced the default
Python eager median by 1.7%–3.1% in a separate alternating benchmark.
At 96 heads and 8192 tokens, it removes 864 MiB of intermediate GM
allocations for a single sequence.

## 4. Solve/WU: Row-wise VF and Two-level Block Inversion

`SolveRowVF` in [solve.h](../csrc/ascendc950/solve.h) solves one row at a time:

```text
row = identity[i, :]
for j in 0 .. i-1:
    row = MulAddDst(row, previous_solved_row[j], negative_L[i, j])
store(row)
PIPE_V completion
```

VF retains the active row in registers and writes it to UB once the row is
complete. Preceding rows are read from UB in the same accumulation order. A
`PIPE_V` completion point publishes each row before the next row consumes it.
Only the active row, preceding row and coefficient occupy registers, keeping
the register arrays within the VF stack limit.

For chunk=64, Vector solves two 32×32 diagonal blocks and Cube computes the
off-diagonal coupling. The intermediate results retain two BF16 rounding points:

```text
P16 = round_bf16((-L21) @ X11)
X21 = round_bf16(X22 @ P16)
```

By default, `KDA_SOLVE_FUSE=1` combines inverse assembly and W/U generation in the
[fused kernel](../csrc/ascendc/fwd_kernel1_solve_fused.cpp).
[ascendc.py](../ascendc.py) divides tasks into slices and uses stream/event
dependencies to overlap Vector solve with Cube assembly on different slices.
L0A/L0B and UB capacity constrain batch size.

The [L1 solve kernel](../csrc/ascendc950/fwd_kernel1_solve_l1.cpp) retains
assembly intermediates through L0C→L1 NZ before continuing W/U, reducing GM
traffic while preserving both BF16 rounding points. W/U reads the coupled
inverse directly from L1. The chunk=64 path uses this by default and passes
slice offsets without creating tensor views.

`KDA_950_MIXED_SOLVE=1` runs the same arithmetic in one mixed AIC/AIV kernel.
Two AIVs solve a group of diagonal blocks while the AIC processes W/U for an
earlier group. Following the resident inverse in the CANNBot-DSL staged
KDA implementation, each AIV publishes its diagonal blocks and the negated
lower block directly into one of two L1 banks. The AIC composes the inverse
and consumes it for W/U before returning that bank's credit. The inverse
and negated lower block need no GM workspace. This option requires the L1
solve path.

On the six 950DT cases in section 5, the L1 handoff reduced mixed-solve Python
eager latency by 1.9%–2.6% after warmup. With 96 heads and 8192 tokens in one
sequence, it removes 120 MiB of GM allocations for the diagonal inverse and
negated block.

### Pre-Gram and Solve/WU in one launch

`KDA_950_PRE_SOLVE=1` enables the fused Prepare kernel on 950 with chunk 64,
direct Pre-Gram, row VF, solve VF, and L1 assembly. Vector masks and gathers
the FP32 Gram blocks in UB and uses the same triangular substitution. The
BF16 inverse tiles go to alternating Cube L1 banks. Cube computes the first
Gram of the next group while Vector solves the preceding group, then consumes
that group's L1 bank for assembly and W/U. The last group drains at the end
of the launch.

FP32 `L` stays on chip. At 96 heads and 8192 tokens, removing its GM buffer
saves 192 MiB. The Python call launches Prepare and K2. With `KDA_PROFILE=1`,
`prepare_ms` covers the combined Pre-Gram and Solve/WU stage.

On the six 950DT cases in section 5, the fused Prepare reduced the warmed
Python eager median by 6.6%–8.6% relative to direct Pre-Gram followed by
mixed Solve/WU. Each median uses 120 calls timed through NPU synchronization.

| Heads | Sequence layout | Direct Pre-Gram + mixed Solve/WU (ms) | Fused Prepare (ms) |
| ---: | --- | ---: | ---: |
| 64 | Single sequence | 2.80 | 2.56 |
| 64 | Six unequal sequences | 3.20 | 2.94 |
| 64 | 8 × 1024 | 2.88 | 2.64 |
| 96 | Single sequence | 3.98 | 3.69 |
| 96 | Six unequal sequences | 4.72 | 4.40 |
| 96 | 8 × 1024 | 4.08 | 3.81 |

## 5. Persistent K2: Resident State and Direct C/V Exchange

[fwd_kernel2_cv.cpp](../csrc/ascendc950/fwd_kernel2_cv.cpp) advances multiple chunks
within one mixed kernel call. Each group contains one AIC and two AIVs. Each AIV
owns 64 value rows; together they cover all 128 dimensions. FP32 state remains in
UB across chunks, avoiding full-state GM writeback between updates.

A group holds up to four heads, with the host and kernel sharing the
`KDA_PERSIST_LOOP_MAXH` limit. Heads provide independent work to interleave while
each head preserves its recurrence order.

The AIVs interleave their BF16 state and residual operands in L1. Cube loads
each full 128-column right operand and uses one MMAD per product. Fixpipe splits
the output products along columns and the state delta along rows into the two
AIVs' UB. The FP32 state delta has a contiguous receive slot separate from the
state packing scratch space.

K2 prefetches the next active head's operands into a second L1 bank while Cube
computes for the current head. It stages all Kg bands with a single ND-to-NZ
copy and uses a repeated transpose to pack each residual band. The two Cube
products share the packed residual in L1. Fused Prepare also computes the
normalization sums and causal masks in vector registers. It solves the two
diagonal blocks together in the two 32-lane halves of a Vector register.

With these changes, the fused path was compared against fla-npu on the same
950DT die. Each result is the median of 120 warmed Python eager calls timed
through synchronization. The two backends alternated every 10 calls.

| Heads | Sequence layout | FlashKDA (ms) | fla-npu (ms) |
| ---: | --- | ---: | ---: |
| 64 | Single sequence | 2.328 | 2.225 |
| 64 | Six unequal sequences | 2.666 | 2.681 |
| 64 | 8 × 1024 | 2.389 | 2.098 |
| 96 | Single sequence | 3.356 | 3.192 |
| 96 | Six unequal sequences | 3.990 | 3.937 |
| 96 | 8 × 1024 | 3.450 | 2.992 |

With `KDA_950_STATE_PACK_VF=1` and `KDA_950_K2_PREFETCH=1`, a separate
interleaved run measured 2.293, 2.595, and 2.337 ms at 64 heads, and 3.290,
3.867, and 3.372 ms at 96 heads, in the same order. In this run, fla-npu
measured 2.232, 2.693, 2.100, 3.193, 3.938, and 2.994 ms. The tuned path
matched the original output and final state bit for bit on 174 cases.

The next revision assigns fused Prepare to a single wave of Cube blocks and
rounds the K2 output in Vector registers. Prepare uses the native exponential
instruction for the gate and beta sigmoid denominators and for centered Gram
exponents when the gate bound is between −5 and 0. In that range, the largest
displacement from the midpoint of a 32-row band is 16 rows, which keeps the
centered exponential in the normal FP32 range.

The table below uses the same 950DT and interleaved Python timing protocol.
Each input has 8192 tokens and head dimension 128, with BF16 inputs and FP32
initial and final states. The six unequal lengths are 1300, 547, 2048, 963,
271, and 3063. Fused Prepare, state packing in Vector registers, and K2
prefetch were enabled.

| Heads | Sequence layout | FlashKDA (ms) | fla-npu (ms) |
| ---: | --- | ---: | ---: |
| 64 | Single sequence | 2.1880 | 2.2277 |
| 64 | Six unequal sequences | 2.4721 | 2.7036 |
| 64 | 8 × 1024 | 2.2242 | 2.0964 |
| 96 | Single sequence | 3.1030 | 3.2232 |
| 96 | Six unequal sequences | 3.6903 | 3.9381 |
| 96 | 8 × 1024 | 3.1950 | 2.9928 |

All 174 output and final-state comparisons matched bit for bit. The forward
suite reported 439 passed, 8 skipped, and the existing extreme-gate warning.

Fusing gate activation in Vector registers and casting fixed-length beta tiles
inside Prepare reduced host-side conversions. K2 prefetch now overlaps the
first active head's operands for the next chunk with the last head of the
current chunk, including blocks with multiple active heads.

| Heads | Sequence layout | FlashKDA (ms) | fla-npu (ms) |
| ---: | --- | ---: | ---: |
| 64 | Single sequence | 2.0610 | 2.2514 |
| 64 | Six unequal sequences | 2.3722 | 2.7431 |
| 64 | 8 × 1024 | 2.1538 | 2.1341 |
| 96 | Single sequence | 2.9452 | 3.2884 |
| 96 | Six unequal sequences | 3.5185 | 3.9378 |
| 96 | 8 × 1024 | 3.0697 | 3.0113 |

The updated path matched the original output and final state bit for bit on
the 174-case sweep. The forward suite reported 439 passed and 8 skipped.

The final revision reads BF16 beta directly in fused Prepare for fixed-length
inputs and equal aligned packed inputs. Prepare also keeps its identity tile
in UB and overlaps the first Q/K/V reads with gate processing. K2 uses
producer–consumer events for L1 bank, L0 operand, and accumulator reuse.

FlashKDA had lower median latency in all six cases in each of three runs on
the same 950DT. The table pools 360 warmed Python eager calls per backend and
case. The two backends alternated every 10 calls, timed through NPU
synchronization with graph replay disabled. FlashKDA used
`KDA_950_PRE_SOLVE=1`, `KDA_950_STATE_PACK_VF=1`, and `KDA_950_K2_PREFETCH=1`.

| Heads | Sequence layout | FlashKDA (ms) | fla-npu (ms) |
| ---: | --- | ---: | ---: |
| 64 | Single sequence | 2.0015 | 2.2454 |
| 64 | Six unequal sequences | 2.3301 | 2.7100 |
| 64 | 8 × 1024 | 2.0807 | 2.1193 |
| 96 | Single sequence | 2.8904 | 3.2666 |
| 96 | Six unequal sequences | 3.4792 | 3.9352 |
| 96 | 8 × 1024 | 3.0090 | 3.0472 |

All 174 output and final-state comparisons were bitwise identical to the
original implementation. With the three switches enabled and with them
disabled, the forward suite reported 439 passed and 8 skipped. Both runs
reported the same existing extreme-gate warning.

For packed sequences, the 950 direct path with `KDA_CHUNK=64` selects the stride
head map automatically. `KDA_PERSIST_HEAD_MAP=grouped` still selects the explicit
grouped map.

On an Ascend 950DT, the full-width K2, L1-only coupled inverse, and stride head
map reduced the median default Python eager latency as shown below. Each
measurement stops at NPU synchronization. The benchmark uses BF16 inputs,
FP32 initial and final states, and 120 timed calls per case after warmup.

| Heads | Sequence lengths | Previous default (ms) | Updated default (ms) | Updated mixed solve (ms) |
| ---: | --- | ---: | ---: | ---: |
| 64 | 8192 | 3.41 | 3.08 | 2.93 |
| 64 | 1300, 547, 2048, 963, 271, 3063 | 4.36 | 3.47 | 3.34 |
| 64 | 8 × 1024 | 3.42 | 3.14 | 3.01 |
| 96 | 8192 | 4.87 | 4.40 | 4.20 |
| 96 | 1300, 547, 2048, 963, 271, 3063 | 6.16 | 5.14 | 4.94 |
| 96 | 8 × 1024 | 4.95 | 4.50 | 4.30 |

`KDA_950_K2_PREFETCH=1` stages the first active head's W, Qg, Aqk and Kg for
the next chunk while the current chunk processes its last active head. The
next chunk waits for its recurrent state.

For each chunk:

1. AIV publishes a BF16 state copy to L1; AIC computes state-dependent products.
2. AIC returns FP32 products through L0C→UB. AIV computes the residual and sends
   its BF16 copy to L1.
3. AIC computes output products and state increments, returning them to AIV.
4. AIV combines the output and updates its resident FP32 state.

The direct path omits GM handoff buffers for D1–D4; the launcher ABI retains
their argument slots. `UpdateStateVF` in [state.h](../csrc/ascendc950/state.h)
reuses decay in registers and updates state with separate FP32 Mul and Add
operations.

### Slot ownership and buffer reuse

`STATE_READY`, `PRODUCTS_READY` and `RESID_READY` order state/residual exchange.
`UPDATE_READY` and `UPDATE_FREE` protect the reused product receive region.
Returning a credit requires completion of Vector reads and output DMA.

The kernel checks UB, L1, L0A/L0B and L0C layouts against their capacities:
256 KiB UB, 512 KiB L1, 64 KiB L0A/L0B and 256 KiB L0C. Head count, tile sizes
and aliased storage regions must fit together.

## 6. Shared Packed Path and Runtime Dispatch

[ascendc.py](../ascendc.py) builds sequence starts, lengths, chunk ranges and head
mappings for packed inputs. Kernels read the original tensors through this
metadata. Equal-length, aligned sequences can use a batch view; unequal lengths
and tails use the explicit metadata path. Each sequence has an independent state.

[device_config.py](../device_config.py) queries the active context/device for the
SoC and core counts. The 950 path uses `--npu-arch=dav-3510` and checks the
1 Cube : 2 Vector pairing. Source selection, compilation caches and workspaces
share the same device identity. A3 and 950 share the source package, API and
[source installation command](../README.md#installation). Installation builds
the host launcher against the active Python, CANN and PyTorch environment.
The 950 VF/CV switches apply only to the 950 implementation.

## 7. Defaults and Optional Paths

These switches are read at module import. Start a separate Python process for
each configuration.

| Switch | chunk=64 default | chunk=16/32 default | Purpose |
| --- | ---: | ---: | --- |
| `KDA_950_SOLVE_VF` | 1 | 1 | Row-wise triangular-solve VF |
| `KDA_950_DIRECT_CV` | 1 | 0 | Direct Cube/Vector exchange in K2 |
| `KDA_950_PREFIX_VF` | 1 | 0 | Register-resident gate prefixes |
| `KDA_950_ROW_VF` | 1 | 0 | Fused row-wise Pre-Gram arithmetic |
| `KDA_SOLVE_FUSE` | 1 | N/A | Fused inverse assembly and W/U |
| `KDA_950_PRE_CV` | 1 with row VF | 0 | Direct Pre-Gram exchange |
| `KDA_950_SOLVE_L1` | 1 | N/A | L1 assembly and W/U |
| `KDA_950_SOLVE_OFFSETS` | 1 | N/A | Offset parameters for separate L1 solve launches |
| `KDA_950_MIXED_SOLVE` | 0 | N/A | Run diagonal solve and L1 assembly/W/U in one launch |
| `KDA_950_PRE_SOLVE` | 0 | N/A | Fuse direct Pre-Gram and Solve/WU with FP32 L in UB |
| `KDA_950_K2_PREFETCH` | 0 | N/A | Optional cross-chunk operand prefetch with direct C/V |
| `KDA_950_RESIDUAL_VF` | 0 | 0 | Fused residual-to-NZ conversion; requires DIRECT_CV |
| `KDA_950_STATE_PACK_VF` | 0 | 0 | Fused state update and BF16 NZ publication; requires DIRECT_CV |

`KDA_CHUNK` supports 16, 32 and 64, with 64 as the default. Smaller chunks
reduce work within each block for short sequences but increase recurrence
iterations for long sequences. Each chunk size also has its own default
optimization combination.
