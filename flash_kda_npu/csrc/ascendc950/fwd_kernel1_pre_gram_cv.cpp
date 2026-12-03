// 950 direct-CV Pre-Gram. Vector arithmetic and BF16 boundaries match
// the shared GM implementation; two L1 slots protect the look-ahead producer.
// Retain FP32 Cube products in fixed UB receivers until masking and rounding.
// Adjacent event pairs protect reused staging without carrying event state
// between passes. Buffer placement is layout-sensitive on this CANN runtime;
// changes to declaration order or pipeline placement need hardware validation.
#include "kernel_operator.h"
using namespace AscendC;

#ifndef KDA_CHUNK
#define KDA_CHUNK 16
#endif
constexpr int32_t M = KDA_CHUNK;
constexpr int32_t D = 128;
constexpr int32_t N = M * D;
// Process row-local work in 16-row passes to fit the 192 KiB UB as chunks
// grow. Keep only the gate chunk-wide because its prefix sum couples rows.
constexpr int32_t MT = M > 16 ? 16 : M;
constexpr int32_t NP = M / MT;
constexpr int32_t NG = MT * D;
constexpr int32_t KF = M / 16;
constexpr int32_t DF = D / 16;
// Recenter gates per band to keep exponentials within FP32/BF16 range.
// Cross-band Gram operands must share a reference so their factors cancel.
constexpr int32_t BS = M > 32 ? 32 : M;
constexpr int32_t MID0 = BS / 2;
constexpr bool XBAND = M > BS;
constexpr float RCP_LN2 = 1.4426950216f;
constexpr float LN2 = 0.6931471805599453f;
constexpr float EPS = 1e-6f;
#ifdef KDA_950_PRE_SOLVE
constexpr ExpConfig SigmoidExp = {ExpAlgo::PRECISION_1ULP_FTZ_TRUE};
#endif
// Mode-2 waits consume both AIV publications together. Publish READY only
// after the previous DONE wait: flags are levels, so an early publication
// can satisfy the wrong step and leave a later wait blocked.
constexpr uint16_t FL_READY = 8;
constexpr uint16_t FL_DONE = 9;

// Halve rows before reduction to fit the 64-lane reduction while keeping
// independent rows in their own slots.
static __aicore__ inline void RowReduce(LocalTensor<float> rs, LocalTensor<float> tmp,
                                        const LocalTensor<float> tile) {
    Add(tmp, tile, tile[64], 64, MT, BinaryRepeatParams(1, 1, 1, 16, 16, 16));
    PipeBarrier<PIPE_V>();
    WholeReduceSum(rs, tmp, 64, MT, 1, 1, 16);
}



namespace kda950 {
#ifdef KDA_950_PRE_SOLVE
__aicore__ inline void FinishPrepareBatch(int first, int count, int start, int end,
                                         GM_ADDR rk, GM_ADDR rv, GM_ADDR w, GM_ADDR u) {
    const int bank = (start / PrepareBatch) & 1;
    CrossCoreWaitFlag(PrepareInverseReady + bank);
    const int begin = first + 2 * start;
    const int stop = count < first + 2 * end ? count : first + 2 * end;
    for (int tile = begin; tile < stop; tile += KDA_WU_NCHUNK)
        SolveL1(rk, rv, w, u, tile, stop, bank * 2 * PrepareBatch + tile - begin);
}
#endif

// The vector producer prepares u+1 while Cube consumes u. Two independent
// L1 slots are required; DONE for u is consumed before READY for u+1.
template<int Rows>
__aicore__ inline void PreGramCv(int unroll
#ifdef KDA_950_PRE_SOLVE
    , int first, int count, GM_ADDR pRk, GM_ADDR pRv, GM_ADDR pW, GM_ADDR pU
#endif
) {
    using namespace AscendC;
    using L = PreGramCvLayout<Rows>;
    constexpr int Depth = 128, Band = L::Band;
    LocalTensor<bfloat16_t> a2(TPosition::A2, 0, Rows * Depth);
    LocalTensor<bfloat16_t> k2(TPosition::A2, Rows * Depth * 2, Rows * Depth);
    LocalTensor<bfloat16_t> b2(TPosition::B2, 0, Rows * Depth);
    LocalTensor<float> co(TPosition::CO1, 0, Rows * Rows);
    LocalTensor<float> cl(TPosition::CO1, Rows * Rows * 4, Rows * Rows);
    LocalTensor<float> rq(TPosition::VECCALC, L::RxQ, Rows * Rows);
    LocalTensor<float> rl(TPosition::VECCALC, L::RxL, Rows * Rows);
    for (int u = 0; u < unroll; ++u) {
        CrossCoreWaitFlag(8);
        for (int iv = 0; iv < 2; ++iv) {
            const int base = L::Base(u & 1, iv);
            LocalTensor<bfloat16_t> a1(TPosition::A1, base + L::A, Rows * Depth);
            LocalTensor<bfloat16_t> k1(TPosition::A1, base + L::K, Rows * Depth);
            LocalTensor<bfloat16_t> b1(TPosition::B1, base + L::B, Rows * Depth);
            LocalTensor<bfloat16_t> x1(TPosition::B1, base + L::X, Band * Depth);
            PipeBarrier<PIPE_ALL>();
            LoadNz<Rows, Depth>(a2, a1); LoadNz<Rows, Depth>(k2, k1); LoadNz<Rows, Depth>(b2, b1);
            PipeBarrier<PIPE_ALL>();
            Mmad(co, a2, b2, MmadParams(Rows, Rows, Depth, 0, false, true));
            Mmad(cl, k2, b2, MmadParams(Rows, Rows, Depth, 0, false, true));
            PipeBarrier<PIPE_ALL>();
            L0cToUb<Rows, Rows>(rq, co, iv); L0cToUb<Rows, Rows>(rl, cl, iv);
            PipeBarrier<PIPE_ALL>();
            if constexpr (Rows > 32) {
                // Select lower rows from full NZ; preserve source row stride
                // while compacting them into the 32-row L0 matrices.
                LoadData2DParamsV2 slice{};
                slice.mStep = Band / 16; slice.kStep = Depth / 16;
                slice.srcStride = Rows / 16; slice.dstStride = Band / 16;
                LoadData(a2, a1[Band * 16], slice);
                LoadData(k2, k1[Band * 16], slice);
                LoadNz<Band, Depth>(b2, x1);
                PipeBarrier<PIPE_ALL>();
                Mmad(co, a2, b2, MmadParams(Band, Band, Depth, 0, false, true));
                Mmad(cl, k2, b2, MmadParams(Band, Band, Depth, 0, false, true));
                PipeBarrier<PIPE_ALL>();
                L0cToUb<Band, Band, Band, Rows>(rq[Band * Rows], co, iv);
                L0cToUb<Band, Band, Band, Rows>(rl[Band * Rows], cl, iv);
                PipeBarrier<PIPE_ALL>();
            }
        }
        CrossCoreSetFlag<2, PIPE_FIX>(9);
#ifdef KDA_950_PRE_SOLVE
        if (u != 0 && u % PrepareBatch == 0)
            FinishPrepareBatch(first, count, u - PrepareBatch, u, pRk, pRv, pW, pU);
#endif
    }
#ifdef KDA_950_PRE_SOLVE
    // No following Gram tile exists to overlap the final solve group.
    const int last = (unroll - 1) / PrepareBatch * PrepareBatch;
    FinishPrepareBatch(first, count, last, unroll, pRk, pRv, pW, pU);
#endif
}
}

#ifdef KDA_950_PRE_SOLVE
__simd_vf__ inline void MaskPrepareScores(
    __ubuf__ float* qry, __ubuf__ float* lower,
    __ubuf__ bfloat16_t* qOut, __ubuf__ float* neg, int base, float scale) {
    using namespace AscendC::Reg;
    uint32_t lanes = 64;
    auto all = UpdateMask<float>(lanes);
    RegTensor<float> zeros, q, l;
    Duplicate(zeros, 0.0f, all);
    for (int row = 0; row < 16; ++row) {
        uint32_t strict = base + row;
        uint32_t inclusive = strict + 1;
        auto qMask = UpdateMask<float>(inclusive);
        auto lMask = UpdateMask<float>(strict);
        LoadAlign(q, qry + row * 64);
        LoadAlign(l, lower + row * 64);
        Select(q, q, zeros, qMask);
        Select(l, l, zeros, lMask);
        Muls(q, q, scale, all);
        Muls(l, l, -1.0f, all);
        kda950::StoreRounded(qOut + row * 64, q, all);
        StoreAlign(neg + row * 64, l, all);
    }
}
template<int Batch>
__simd_vf__ inline void SolvePairedRows(
    __ubuf__ float* inverse, __ubuf__ float* lower, __ubuf__ float* eye, int row) {
    using namespace AscendC::Reg;
    constexpr int S = 32, Pair = 64, Stride = Pair * Batch;
    uint32_t lanes = Pair, half = S;
    auto full = UpdateMask<float>(lanes);
    auto low = UpdateMask<float>(half);
    RegTensor<float> result, previous, lo, hi, coefficient;
    for (int ch = 0; ch < Batch; ++ch) {
        auto l = lower + row * Stride + ch * Pair;
        LoadAlign(result, eye + row * Pair);
        for (int j = 0; j < row; ++j) {
            LoadAlign(previous, inverse + j * Stride + ch * Pair);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(lo, l + j);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(hi, l + S + j);
            Select(coefficient, lo, hi, low);
            MulAddDst(result, previous, coefficient, full);
        }
        StoreAlign(inverse + row * Stride + ch * Pair, result, full);
    }
}
static __aicore__ inline void PublishPrepareInverse(
    LocalTensor<float> coefficients, LocalTensor<float> inverse, LocalTensor<float> identity,
    LocalTensor<bfloat16_t> rounded, LocalTensor<bfloat16_t> zeros,
    int count, int lane, int batch, TEventID ev3) {
    constexpr int S = 32, NC = 2 * kda950::PrepareBatch, RW = NC * S;
    constexpr int Elems = S * RW;
    for (int row = 0; row < S; ++row) {
        SolvePairedRows<kda950::PrepareBatch>((__ubuf__ float*)inverse.GetPhyAddr(),
            (__ubuf__ float*)coefficients.GetPhyAddr(), (__ubuf__ float*)identity.GetPhyAddr(), row);
        PipeBarrier<PIPE_V>();
    }
    Cast(rounded, inverse, RoundMode::CAST_RINT, Elems);
    SetFlag<HardEvent::V_MTE3>(ev3);
    WaitFlag<HardEvent::V_MTE3>(ev3);
    const int bank = batch & 1;
    for (int ch = 0; ch < count; ++ch) {
        const int base = kda950::PrepareInverseBase + bank * kda950::PrepareInverseBank
                       + (2 * ch + lane) * kda950::PrepareInverseTile * 2;
        LocalTensor<bfloat16_t> dst(TPosition::A1, base, M * M);
        for (int k = 0; k < S; k += 16) {
            DataCopy(dst[k * M], rounded[2 * ch * S + k], DataCopyParams(S, 1, RW / 16 - 1, 0));
            DataCopy(dst[(S + k) * M], zeros[k], DataCopyParams(S, 1, S / 16 - 1, 0));
            DataCopy(dst[(S + k) * M + S * 16], rounded[(2 * ch + 1) * S + k],
                     DataCopyParams(S, 1, RW / 16 - 1, 0));
        }
    }
    CrossCoreSetFlag<2, PIPE_MTE3>(kda950::PrepareInverseReady + bank);
    PipeBarrier<PIPE_ALL>();
}
#endif

// Read FP32 Cube results directly from UB. Output queues protect their GM
// store sources; cached masks keep the original select/scale/round behavior.
static __aicore__ inline void post_gram(TQue<TPosition::VECIN, 1>& qmk,
                                        TQue<TPosition::VECOUT, 2>& qout,
                                        TQue<TPosition::VECOUT, 2>& qo16,
                                        const LocalTensor<uint8_t> mbitsAll,
                                        const GlobalTensor<float> L,
                                        const GlobalTensor<bfloat16_t> Aqk16,
                                        const GlobalTensor<float> MaskS,
                                        const GlobalTensor<float> MaskL,
                                        int32_t c, float scale, bool buildMasks
#ifdef KDA_950_PRE_SOLVE
                                        , LocalTensor<float> coefficients, int step, int lane,
                                        TEventID ev3, TEventID e3v
#endif
                                        ) {
    const uint64_t m0 = static_cast<uint64_t>(c) * M * M;
    CrossCoreWaitFlag(FL_DONE);
    // Build invariant mask bits once per block to avoid repeating conversion.
    constexpr int32_t BB = 16 * M / 8;
    // Fixed receivers remain owned by this consumer until the following READY.
    for (int32_t mm = 0; mm < KF; ++mm) {
    const uint64_t o = m0 + static_cast<uint64_t>(mm) * 16 * M;
    constexpr int32_t NB = 16 * M;
#ifndef KDA_950_PRE_SOLVE
    const uint64_t mo = static_cast<uint64_t>(mm) * 16 * M;
    LocalTensor<float> gmk, gmaskS, gmaskL;
    if (buildMasks) {
        gmk = qmk.AllocTensor<float>();
        gmaskS = gmk; gmaskL = gmk[NB];
        DataCopy(gmaskS, MaskS[mo], NB);
        DataCopy(gmaskL, MaskL[mo], NB);
        qmk.EnQue(gmk);
    }
#endif
    LocalTensor<float> ga32(TPosition::VECCALC, kda950::PreGramCvLayout<M>::RxQ + mm * NB * 4, NB);
    LocalTensor<float> gl32(TPosition::VECCALC, kda950::PreGramCvLayout<M>::RxL + mm * NB * 4, NB);
#ifdef KDA_950_PRE_SOLVE
    LocalTensor<float> gout = qout.AllocTensor<float>();
    LocalTensor<bfloat16_t> g16 = qo16.AllocTensor<bfloat16_t>();
    MaskPrepareScores((__ubuf__ float*)ga32.GetPhyAddr(),
        (__ubuf__ float*)gl32.GetPhyAddr(), (__ubuf__ bfloat16_t*)g16.GetPhyAddr(),
        (__ubuf__ float*)gout[NB].GetPhyAddr(), mm * 16, scale);
    PipeBarrier<PIPE_V>();
#else
    LocalTensor<float> gM;
    if (buildMasks) {
        gM = qmk.DeQue<float>();
        gmaskS = gM; gmaskL = gM[NB];
    }
    LocalTensor<float> gout = qout.AllocTensor<float>();
    LocalTensor<float> ga32o = gout, gl32o = gout[NB];
    LocalTensor<uint8_t> gmaskBits = mbitsAll[mm * BB];
    LocalTensor<uint8_t> gmaskBitsL = mbitsAll[M * M / 8 + mm * BB];
    // Select masked values to zero because multiplication would retain Inf/NaN.
    if (buildMasks) {
        Compares(gmaskBits, gmaskS, 0.5f, CMPMODE::GT, NB);
        PipeBarrier<PIPE_V>();
        Compares(gmaskBitsL, gmaskL, 0.5f, CMPMODE::GT, NB);
        PipeBarrier<PIPE_V>();
    }
    Select(ga32o, gmaskBits, ga32, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, NB);
    Muls(ga32o, ga32o, scale, NB);
    PipeBarrier<PIPE_V>();
    Select(gl32o, gmaskBitsL, gl32, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, NB);
    PipeBarrier<PIPE_V>();
    LocalTensor<bfloat16_t> g16 = qo16.AllocTensor<bfloat16_t>();
    Cast(g16, ga32o, RoundMode::CAST_RINT, NB);
    #endif
    qout.EnQue(gout);
    qo16.EnQue(g16);
    LocalTensor<float> gA2 = qout.DeQue<float>();
    LocalTensor<float> ga32s = gA2, gl32s = gA2[NB];
    LocalTensor<bfloat16_t> g16s = qo16.DeQue<bfloat16_t>();
#ifdef KDA_950_PRE_SOLVE
    // Keep diagonal blocks in row/interleave order for batched substitution.
    // The masked lower-left block is rounded and published separately for Cube.
    constexpr int S = 32, RW = 2 * kda950::PrepareBatch * S;
    const int sub = mm / 2;
    const int slot = step % kda950::PrepareBatch;
    const int bank = (step / kda950::PrepareBatch) & 1;
    const int offset = (mm % 2) * 16 * RW + (2 * slot + sub) * S;
    DataCopy(coefficients[offset], gl32s[sub * S],
             DataCopyParams(16, S / 8, (M - S) / 8, (RW - S) / 8));
    if (sub != 0) {
        auto neg = ga32s.ReinterpretCast<bfloat16_t>();
        Cast(neg, gl32s, RoundMode::CAST_RINT, NB);
        const int base = kda950::PrepareInverseBase + bank * kda950::PrepareInverseBank
                       + ((2 * slot + lane) * kda950::PrepareInverseTile + M * M) * 2;
        LocalTensor<bfloat16_t> dst(TPosition::B1, base, S * S);
        SetFlag<HardEvent::V_MTE3>(ev3);
        WaitFlag<HardEvent::V_MTE3>(ev3);
        for (int k = 0; k < S; k += 16)
            DataCopy(dst[k * S + (mm % 2) * 256], neg[k], DataCopyParams(16, 1, M / 16 - 1, 0));
        SetFlag<HardEvent::MTE3_V>(e3v);
        WaitFlag<HardEvent::MTE3_V>(e3v);
    }
#else
    DataCopy(L[o], gl32s, NB);
#endif
    DataCopy(Aqk16[o], g16s, NB);
    qout.FreeTensor(gA2);
    qo16.FreeTensor(g16s);
#ifndef KDA_950_PRE_SOLVE
    if (buildMasks) qmk.FreeTensor(gM);
#endif
    }
}

#ifdef KDA_950_PRE_SOLVE
extern "C" __global__ __aicore__ void kda_prepare_mix(
#else
extern "C" __global__ __aicore__ void kda_pre_gram_mix(
#endif
    GM_ADDR pQ, GM_ADDR pK, GM_ADDR pV, GM_ADDR pG, GM_ADDR pBeta,
    GM_ADDR pAlog, GM_ADDR pBias,
    GM_ADDR pDecay, GM_ADDR pRk, GM_ADDR pRv, GM_ADDR pQg, GM_ADDR pKg,
#ifndef KDA_950_PRE_SOLVE
    GM_ADDR pGa, GM_ADDR pGk, GM_ADDR pGb, GM_ADDR pGx,
    GM_ADDR pAqk32,
#endif
    GM_ADDR pAqk16,
#ifndef KDA_950_PRE_SOLVE
    GM_ADDR pL,
#endif
    GM_ADDR pMaskS, GM_ADDR pMaskL,
    GM_ADDR pLengths, GM_ADDR pSequences,
#ifdef KDA_950_PRE_SOLVE
    GM_ADDR pEye, GM_ADDR pW, GM_ADDR pU,
#endif
    int32_t B, int32_t T, int32_t H, float lower_bound, float scale, int32_t unroll,
    int32_t xRowBytes, int32_t gRowBytes, int32_t gateBf16
#ifdef KDA_950_PRE_SOLVE
    , int32_t betaBf16
#endif
    ) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    // Sequence offsets avoid packing the full input for variable-length batches.
    const auto sequences = reinterpret_cast<__gm__ int64_t *>(pSequences);
    const int32_t totalChunks = pSequences == nullptr ? B * H * ((T + M - 1) / M)
                                                      : sequences[B * 4 + 2] * H;
#ifdef KDA_950_PRE_SOLVE
    int block = GetBlockIdx();
    if ASCEND_IS_AIV { block /= GetTaskRation(); }
    const int first = block * 2 * unroll;
    const int remaining = (totalChunks - first + 1) / 2;
    const int steps = remaining < unroll ? remaining : unroll;
#endif
    if ASCEND_IS_AIC {
#ifdef KDA_950_PRE_SOLVE
        kda950::PreGramCv<M>(steps, first, totalChunks, pRk, pRv, pW, pU);
#else
        kda950::PreGramCv<M>(unroll);
#endif
    }
    if ASCEND_IS_AIV {
    const int32_t nt = (T + M - 1) / M;
    const DataCopyPadExtParams<bfloat16_t> padNop(false, 0, 0, 0);
    const DataCopyPadExtParams<float> padNopF(false, 0, 0, 0);
    const DataCopyPadExtParams<float> padScalar(true, 0, 7, 0);
    const int32_t nchunk = totalChunks;

    TPipe pipe;
    TEventID e2v = pipe.AllocEventID<HardEvent::MTE2_V>();
    TEventID e2vq = pipe.AllocEventID<HardEvent::MTE2_V>();
    TEventID e2vk = pipe.AllocEventID<HardEvent::MTE2_V>();
    TEventID e2vg = pipe.AllocEventID<HardEvent::MTE2_V>();
    TEventID e2vv = pipe.AllocEventID<HardEvent::MTE2_V>();
    TEventID e2vs = pipe.AllocEventID<HardEvent::MTE2_V>();
    TEventID ev3 = pipe.AllocEventID<HardEvent::V_MTE3>();
    TEventID evs = pipe.AllocEventID<HardEvent::V_S>();
    TEventID e3d = pipe.AllocEventID<HardEvent::MTE3_V>();
    // Drain stores before vector writes reuse their source buffers.
    TEventID e3p = pipe.AllocEventID<HardEvent::MTE3_V>();
    // Cross-band stores occur after the pass drain, so rvbo reuse needs
    // its own MTE3-to-vector dependency.
    TEventID e3x = pipe.AllocEventID<HardEvent::MTE3_V>();
    // Order the next pass's loads after the current pass's final buffer reads.
    TEventID em2 = pipe.AllocEventID<HardEvent::V_MTE2>();
    // Reserve explicit UB for queues because TPipe does not overlay them
    // with scratch buffers.
    TQue<TPosition::VECIN, 1> qgmk;
    TQue<TPosition::VECOUT, 2> qgout, qgo16;
    TBuf<TPosition::VECCALC> bQf, bKf, bT0, bT2, bEf, bRed,
        bQnb, bKnb, bRkb, bRvb, bQgb, bKgb, bBias, bBeta, bBb, bAlog, bZz,
        bGef, bGateBf16, bRvo, bMfull, bBetaIndex;
    pipe.InitBuffer(bQf, NG * 4); pipe.InitBuffer(bKf, NG * 4);
#ifdef KDA_950_PRE_SOLVE
    pipe.InitBuffer(bT0, N * 4 + 256);
#else
    pipe.InitBuffer(bT0, N * 4);
#endif
    pipe.InitBuffer(bT2, NG * 4);
    pipe.InitBuffer(bEf, NG * 4); pipe.InitBuffer(bRed, 384 * 4);
    pipe.InitBuffer(bQnb, NG * 2); pipe.InitBuffer(bKnb, NG * 2); pipe.InitBuffer(bRkb, NG * 2);
    pipe.InitBuffer(bRvb, NG * 2); pipe.InitBuffer(bQgb, NG * 2); pipe.InitBuffer(bKgb, NG * 2);
    pipe.InitBuffer(bBias, D * 4); pipe.InitBuffer(bBeta, M * 4);
    pipe.InitBuffer(bBetaIndex, M * sizeof(uint32_t));
    // A single 32-byte broadcast block per row avoids a full-width beta tile.
    pipe.InitBuffer(bBb, M * 8 * 4); pipe.InitBuffer(bAlog, 8 * 4);
#ifndef KDA_950_PRE_SOLVE
    pipe.InitBuffer(bZz, NG * 4);
    // Reuse consumed exponential and Q/K landing tiles to reduce UB pressure;
    // em2 prevents later loads from overwriting normalization's final reads.
    pipe.InitBuffer(bGef, NG * 4);
#else
    static_assert(M == 64 && kda950::PrepareBatch <= 4);
    TBuf<TPosition::VECCALC> packedL;
    pipe.InitBuffer(packedL, 2 * kda950::PrepareBatch * 32 * 32 * 4 + 256);
#endif
    pipe.InitBuffer(bGateBf16, N * 2);
    pipe.InitBuffer(bRvo, NG * 2);
    // Serial mask-band lifetimes allow a single queue slot.
#ifndef KDA_950_PRE_SOLVE
    pipe.InitBuffer(qgmk, 1, 2 * 16 * M * 4);
#endif
    pipe.InitBuffer(qgout, 2, 2 * 16 * M * 4);
    pipe.InitBuffer(qgo16, 2, 16 * M * 2);
    // Cache invariant mask bits to avoid rebuilding them for every chunk.
    pipe.InitBuffer(bMfull, 2 * M * M / 8 + 64);
    // Publish one pass at a time to limit operand staging. FL_READY on
    // MTE3 protects both the L1 operands and the GM Rk/Rv stores.
    TBuf<TPosition::VECCALC> bPga0, bPgk0, bPgb0;
    pipe.InitBuffer(bPga0, NG * 2);
    pipe.InitBuffer(bPgk0, NG * 2);
    pipe.InitBuffer(bPgb0, NG * 2);
    // M64 TPipe storage is below 192 KiB. The fixed Fixpipe receivers
    // occupy 192..224 KiB, leaving the high UB region for compiler scratch.
#ifdef KDA_950_PRE_SOLVE
    constexpr int solveBytes = 2 * kda950::PrepareBatch * 32 * 32 * 4 + 512;
#else
    constexpr int solveBytes = 2 * NG * 4;
#endif
    constexpr int producerBytes = 4 * NG * 4 + N * 4 + 384 * 4 + 10 * NG * 2 + N * 2
        + D * 4 + 2 * M * 4 + M * 8 * 4 + 8 * 4
        + 3 * (2 * 16 * M * 4) + 2 * 16 * M * 2 + 2 * M * M / 8 + 64 + solveBytes;
    static_assert(M <= 64 && producerBytes <= 192 * 1024, "Pre-Gram CV producer UB budget");
    LocalTensor<float> qf = bQf.Get<float>(), kf = bKf.Get<float>();
    LocalTensor<float> gf = bT0.Get<float>(), t2 = bT2.Get<float>();
    LocalTensor<float> ef = bEf.Get<float>(), red = bRed.Get<float>();
    LocalTensor<float> bias = bBias.Get<float>(), beta = bBeta.Get<float>();
    LocalTensor<float> bb = bBb.Get<float>(), alog = bAlog.Get<float>();
#ifndef KDA_950_PRE_SOLVE
    LocalTensor<float> zz = bZz.Get<float>();
    LocalTensor<float> gef = bGef.Get<float>();
#else
    auto coefficients = packedL.Get<float>();
    GlobalTensor<float> eye;
    eye.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pEye));
    constexpr int S = 32;
    auto inverseZeros = bQf.Get<bfloat16_t>();
    auto pairedEye = bEf.Get<float>();
    for (int half = 0; half < 2; ++half) {
        DataCopy(pairedEye[half * S], eye, DataCopyParams(S, S / 8, 0, S / 8));
    }
    SetFlag<HardEvent::MTE2_V>(e2v);
    Duplicate(inverseZeros.ReinterpretCast<half>(), half(0.0f), S * S);
    WaitFlag<HardEvent::MTE2_V>(e2v);
    Duplicate(coefficients, 0.0f, 2 * kda950::PrepareBatch * 32 * 32);
    PipeBarrier<PIPE_V>();
#endif
    LocalTensor<bfloat16_t> qnb2 = bQnb.Get<bfloat16_t>(), knb2 = bKnb.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> gnb = bGateBf16.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> rvbo = bRvo.Get<bfloat16_t>();
    LocalTensor<uint8_t> mbitsAll = bMfull.Get<uint8_t>();
    bool masksBuilt = false;
    LocalTensor<uint32_t> betaIndex = bBetaIndex.Get<uint32_t>();
    if (pSequences != nullptr
#ifdef KDA_950_PRE_SOLVE
        || betaBf16
#endif
        ) {
        for (int32_t row = 0; row < M; ++row) betaIndex.SetValue(row, row * 32);
        PipeBarrier<PIPE_ALL>();
    }

    LocalTensor<bfloat16_t> qnb = bQnb.Get<bfloat16_t>(), knb = bKnb.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> rkb = bRkb.Get<bfloat16_t>(), rvb = bRvb.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> qgb = bQgb.Get<bfloat16_t>(), kgb = bKgb.Get<bfloat16_t>();

    GlobalTensor<bfloat16_t> Q, K, V, Rk, Rv, Qg, Kg, Ga, Gk, Gb, Gx;
    GlobalTensor<bfloat16_t> GBf16;
    GlobalTensor<float> G, Beta, Alog, Bias, Decay;
    Q.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(pQ));
    K.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(pK));
    V.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(pV));
    Rk.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(pRk));
    Rv.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(pRv));
    Qg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(pQg));
    Kg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(pKg));
#ifndef KDA_950_PRE_SOLVE
    Ga.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(pGa));
#endif
#ifndef KDA_950_PRE_SOLVE
    Gk.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(pGk));
#endif
#ifndef KDA_950_PRE_SOLVE
    Gb.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(pGb));
#endif
#ifndef KDA_950_PRE_SOLVE
    Gx.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(pGx));
#endif
    GBf16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(pG));
    G.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(pG));
    Beta.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(pBeta));
#ifdef KDA_950_PRE_SOLVE
    GlobalTensor<bfloat16_t> BetaBf16;
    BetaBf16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(pBeta));
#endif
    Alog.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(pAlog));
    Bias.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(pBias));
    Decay.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(pDecay));

    GlobalTensor<bfloat16_t> Aqk16;
    GlobalTensor<float> Aqk32, L, MaskS, MaskL;
    Aqk16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(pAqk16));
#ifndef KDA_950_PRE_SOLVE
    Aqk32.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(pAqk32));
#endif
#ifndef KDA_950_PRE_SOLVE
    L.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(pL));
#endif
    MaskS.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(pMaskS));
    MaskL.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(pMaskL));
    // Interleave subcore chunks so Cube reads adjacent operand tiles.
    // Clamp out-of-range chunks to balance flag counts; repeated work
    // is idempotent.
    const int32_t ratio = static_cast<int32_t>(GetTaskRation());
    const int32_t group = ratio == 0 ? static_cast<int32_t>(GetBlockIdx())
                                     : static_cast<int32_t>(GetBlockIdx()) / ratio;
    const int32_t sub = static_cast<int32_t>(GetSubBlockIdx());
    int32_t cprev = -1;
    int32_t cachedHead = -1;
    float aexp = 0.0f;
#ifdef KDA_950_PRE_SOLVE
    const int iterations = steps;
#else
    const int iterations = unroll;
#endif
    for (int32_t u = 0; u < iterations; ++u) {
    int32_t c = group * 2 * unroll + 2 * u + sub;
    if (c >= nchunk) c = nchunk - 1;
    int32_t sequence = c / (nt * H);
    int32_t sequenceNt = nt;
    int32_t localChunk = c - sequence * H * nt;
    int64_t tokenStart = static_cast<int64_t>(sequence) * T;
    int32_t sequenceLength = T;
    if (pSequences != nullptr) {
        // Choose the rightmost prefix to skip empty sequences with repeated offsets.
        int32_t lo = 0, hi = B;
        while (lo + 1 < hi) {
            const int32_t mid = lo + (hi - lo) / 2;
            if (sequences[mid * 4 + 2] * H <= c) lo = mid;
            else hi = mid;
        }
        sequence = lo;
        tokenStart = sequences[lo * 4];
        sequenceLength = sequences[lo * 4 + 1];
        sequenceNt = sequences[lo * 4 + 3];
        localChunk = c - sequences[lo * 4 + 2] * H;
    }
    const int32_t head = localChunk / sequenceNt;
    const int32_t ck = localChunk % sequenceNt;
    const bool headChanged = head != cachedHead;
    const uint64_t m0 = static_cast<uint64_t>(c) * M * M;
    const uint64_t x0 = static_cast<uint64_t>(c) * N;
    const uint64_t xg = static_cast<uint64_t>(c) * BS * D;
    const uint64_t cm = static_cast<uint64_t>(c) * M;
    // Read the public strided layout directly to avoid packing a full input copy.
    const int32_t b = sequence;
    const int32_t physicalRows = sequenceLength - ck * M;
    int32_t validRows = physicalRows < M ? physicalRows : M;
    if (pLengths != nullptr) {
        const int32_t remaining = reinterpret_cast<__gm__ int32_t *>(pLengths)[b] - ck * M;
        const int32_t logicalRows = remaining < 0 ? 0 : remaining;
        if (logicalRows < validRows) validRows = logicalRows;
    }
    const uint64_t token = tokenStart + static_cast<int64_t>(ck) * M;
    const uint64_t xb = token *
                            static_cast<uint64_t>(H) * D +
                        static_cast<uint64_t>(head) * D;

    // Use byte-strided DataCopyPad because block-strided DataCopy is
    // unreliable for this GM gather on the target hardware.
    // Keep the row-coupled prefix sum chunk-wide; use small passes for
    // row-local work to limit UB staging.
    if (validRows > 0) {
        if (gateBf16) {
            DataCopyPad(gnb, GBf16[xb], DataCopyExtParams(validRows, D * 2, gRowBytes, 0, 0), padNop);
        } else {
            DataCopyPad(gf, G[xb], DataCopyExtParams(validRows, D * 4, gRowBytes, 0, 0), padNopF);
        }
    }
    SetFlag<HardEvent::MTE2_V>(e2vg);
    if (headChanged) {
        // Load only A_log's scalar to avoid reading past GM for the final head.
        DataCopyPad(alog, Alog[head], DataCopyExtParams(1, sizeof(float), 0, 0, 0),
                    padScalar);
    }
#ifdef KDA_950_PRE_SOLVE
    if (betaBf16) {
        if (validRows > 0) {
            DataCopyPad(bb.ReinterpretCast<bfloat16_t>(), BetaBf16[token * H + head],
                DataCopyExtParams(validRows, sizeof(bfloat16_t), (H - 1) * sizeof(bfloat16_t), 0, 0),
                DataCopyPadExtParams<bfloat16_t>(true, 0, 15, 0));
        }
    } else
#endif
    if (pSequences == nullptr) {
        DataCopy(beta, Beta[cm], DataCopyParams(1, M / 8, 0, 0));
    } else {
        // Reuse beta broadcast storage for aligned scalar loads to avoid extra UB.
        DataCopyPad(bb, Beta[token * H + head],
                    DataCopyExtParams(validRows, sizeof(float), (H - 1) * sizeof(float), 0, 0), padScalar);
    }
    // Wait for gate/log/beta loads before vector consumers read their UB buffers.
    SetFlag<HardEvent::MTE2_V>(e2vs);
#ifdef KDA_950_PRE_SOLVE
    const int firstRows = validRows < MT ? validRows : MT;
    if (firstRows > 0) {
        DataCopyPad(qnb, Q[xb], DataCopyExtParams(firstRows, D * 2, xRowBytes, 0, 0), padNop);
    }
    SetFlag<HardEvent::MTE2_V>(e2vq);
    if (firstRows > 0) {
        DataCopyPad(knb, K[xb], DataCopyExtParams(firstRows, D * 2, xRowBytes, 0, 0), padNop);
    }
    SetFlag<HardEvent::MTE2_V>(e2vk);
    if (firstRows > 0) {
        DataCopyPad(rvb, V[xb], DataCopyExtParams(firstRows, D * 2, xRowBytes, 0, 0), padNop);
    }
    SetFlag<HardEvent::MTE2_V>(e2vv);
#endif
    WaitFlag<HardEvent::MTE2_V>(e2vg);
    if (gateBf16) {
        Cast(gf, gnb, RoundMode::CAST_NONE, N);
        PipeBarrier<PIPE_V>();
    }
    if (validRows < M) {
        Duplicate(gf[validRows * D], 0.0f, (M - validRows) * D);
        PipeBarrier<PIPE_V>();
    }

    WaitFlag<HardEvent::MTE2_V>(e2vs);
#ifdef KDA_950_PRE_SOLVE
    if (betaBf16) {
        // The padded DMA places each BF16 in the low halfword of a
        // separate block. Gather those words and expand them to FP32 bits.
        auto staged = bb.ReinterpretCast<uint32_t>();
        auto bits = beta.ReinterpretCast<uint32_t>();
        if (validRows < M) Duplicate(staged[validRows * 8], uint32_t(0), (M - validRows) * 8);
        PipeBarrier<PIPE_V>();
        Gather(bits, staged, betaIndex, 0, M);
        PipeBarrier<PIPE_V>();
        ShiftLeft(bits, bits, uint32_t(16), M);
        PipeBarrier<PIPE_V>();
    } else
#endif
    if (pSequences != nullptr) {
        if (validRows < M) {
            // Align every staging row to 32 bytes so one-token tails remain valid.
            Duplicate(bb[validRows * 8], 0.0f, (M - validRows) * 8);
            PipeBarrier<PIPE_V>();
        }
        Gather(beta, bb, betaIndex, 0, M);
        PipeBarrier<PIPE_V>();
    }
    Muls(beta, beta, -1.0f, M);
#ifdef KDA_950_PRE_SOLVE
    Exp<float, SigmoidExp>(beta, beta, M);
#else
    Exp(beta, beta, M);
#endif
    Adds(beta, beta, 1.0f, M);
    Duplicate(red, 1.0f, M);
    PipeBarrier<PIPE_V>();
    Div(beta, red, beta, M);
    PipeBarrier<PIPE_V>();
    Brcb(bb, beta, M / 8, BrcbRepeatParams(1, 8));
    PipeBarrier<PIPE_V>();

    if (pBias != nullptr) {
        if (headChanged) {
            DataCopy(bias, Bias[head * D], DataCopyParams(1, 16, 0, 0));
            SetFlag<HardEvent::MTE2_V>(e2v);
            WaitFlag<HardEvent::MTE2_V>(e2v);
        }
#ifndef KDA_950_PRE_SOLVE
        Add(gf, gf, bias, 64, M, BinaryRepeatParams(1, 1, 1, 16, 16, 0));
        Add(gf[64], gf[64], bias[64], 64, M, BinaryRepeatParams(1, 1, 1, 16, 16, 0));
        PipeBarrier<PIPE_V>();
#endif
    }
    if (headChanged) {
        // Cache bias and its exponential across chunks sharing a head to avoid
        // repeated loads and exponentiation.
        Exp(alog, alog, 8);
        SetFlag<HardEvent::V_S>(evs);
        WaitFlag<HardEvent::V_S>(evs);
        aexp = -alog.GetValue(0);
        cachedHead = head;
    }
    // Split sigmoid work into passes because its temporary operand only
    // fits an MT-row tile; the row-coupled prefix sum must stay chunk-wide.
#ifdef KDA_950_PRE_SOLVE
    auto gate = (__ubuf__ float*)gf.GetPhyAddr();
    auto gateBias = (__ubuf__ float*)bias.GetPhyAddr();
    if (pBias != nullptr) kda950::ActivateGateVF<M, true>(gate, gateBias, aexp, lower_bound);
    else kda950::ActivateGateVF<M, false>(gate, gateBias, aexp, lower_bound);
    PipeBarrier<PIPE_V>();
#else
    Duplicate(t2, 1.0f, NG);
    for (int32_t hp = 0; hp < NP; ++hp) {
    LocalTensor<float> gfs = gf[hp * NG];
    Muls(gfs, gfs, aexp, NG);
    Exp(gfs, gfs, NG);
    Adds(gfs, gfs, 1.0f, NG);
    PipeBarrier<PIPE_V>();
    Div(gfs, t2, gfs, NG);
    Muls(gfs, gfs, lower_bound, NG);
    PipeBarrier<PIPE_V>();
    }
#endif
    // Neutralize padded log-decay after activation so padded tokens preserve
    // state exactly, independent of gate logits, bias and A_log.
    if (validRows < M) {
        Duplicate(gf[validRows * D], 0.0f, (M - validRows) * D);
        PipeBarrier<PIPE_V>();
    }
    // A radix-8 scan separates aliasing reads and writes across instructions.
    // A naive in-place log scan creates repeat-level RAW dependencies that
    // this hardware does not order. Skip block-total rows in the final add
    // because they already contain their prefix and would alias its source.
#ifdef KDA_950_PREFIX_VF
    kda950::GatePrefixVF<M>((__ubuf__ float*)gf.GetPhyAddr());
    PipeBarrier<PIPE_V>();
#else
    {
        constexpr int32_t BS = 8;
        constexpr int32_t NB = M / BS;
        constexpr int32_t ROW8 = 8 * 16;
        for (int32_t j = 1; j < BS; ++j) {
            Add(gf[D * j], gf[D * j], gf[D * (j - 1)], 64, NB,
                BinaryRepeatParams(1, 1, 1, ROW8, ROW8, ROW8));
            Add(gf[D * j + 64], gf[D * j + 64], gf[D * (j - 1) + 64], 64, NB,
                BinaryRepeatParams(1, 1, 1, ROW8, ROW8, ROW8));
            PipeBarrier<PIPE_V>();
        }
        for (int32_t b = 1; b < NB; ++b) {
            Add(gf[D * (BS * b + BS - 1)], gf[D * (BS * b + BS - 1)],
                gf[D * (BS * (b - 1) + BS - 1)], 128);
            PipeBarrier<PIPE_V>();
        }
        for (int32_t b = 1; b < NB; ++b) {
            Add(gf[D * BS * b], gf[D * BS * b], gf[D * (BS * (b - 1) + BS - 1)],
                64, BS - 1, BinaryRepeatParams(1, 1, 1, 16, 16, 0));
            Add(gf[D * BS * b + 64], gf[D * BS * b + 64],
                gf[D * (BS * (b - 1) + BS - 1) + 64], 64, BS - 1,
                BinaryRepeatParams(1, 1, 1, 16, 16, 0));
        }
        PipeBarrier<PIPE_V>();
    }
#endif
    Muls(gf, gf, RCP_LN2, N);
    Muls(t2, gf[(M - 1) * D], LN2, D);
    Exp(t2, t2, D);
    SetFlag<HardEvent::V_MTE3>(ev3);
    WaitFlag<HardEvent::V_MTE3>(ev3);
    DataCopy(Decay[static_cast<uint64_t>(c) * D], t2, DataCopyParams(1, 16, 0, 0));
    // MTE3_V protects t2 reuse without draining all pipes. Wait once before
    // the pass loop: repeating a wait for one publication would block forever.
    SetFlag<HardEvent::MTE3_V>(e3d);
    LocalTensor<bfloat16_t> pga = bPga0.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> pgk = bPgk0.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> pgb = bPgb0.Get<bfloat16_t>();

    WaitFlag<HardEvent::MTE3_V>(e3d);
    for (int32_t hp = 0; hp < NP; ++hp) {
    const int32_t gh = hp * NG;
    const uint64_t xh = x0 + gh;
    const uint64_t xbh = xb + static_cast<uint64_t>(hp) * MT * H * D;
    LocalTensor<float> gfp = gf[gh];
    LocalTensor<float> bbp = bb[hp * MT * 8];
    const int32_t remainingRows = validRows - hp * MT;
    const int32_t rows = remainingRows < 0 ? 0 : (remainingRows < MT ? remainingRows : MT);
#ifdef KDA_950_PRE_SOLVE
    if (hp != 0) {
#endif
    if (rows > 0) {
        DataCopyPad(qnb, Q[xbh], DataCopyExtParams(rows, D * 2, xRowBytes, 0, 0), padNop);
    }
    SetFlag<HardEvent::MTE2_V>(e2vq);
    if (rows > 0) {
        DataCopyPad(knb, K[xbh], DataCopyExtParams(rows, D * 2, xRowBytes, 0, 0), padNop);
    }
    SetFlag<HardEvent::MTE2_V>(e2vk);
    if (rows > 0) {
        DataCopyPad(rvb, V[xbh], DataCopyExtParams(rows, D * 2, xRowBytes, 0, 0), padNop);
    }
    SetFlag<HardEvent::MTE2_V>(e2vv);
#ifdef KDA_950_PRE_SOLVE
    }
#endif
#ifdef KDA_950_PRE_SOLVE
    WaitFlag<HardEvent::MTE2_V>(e2vq);
    WaitFlag<HardEvent::MTE2_V>(e2vk);
    WaitFlag<HardEvent::MTE2_V>(e2vv);
    if (rows < MT) {
        const int off = rows * D, pad = (MT - rows) * D;
        Duplicate(qnb.ReinterpretCast<half>()[off], half(0.0f), pad);
        Duplicate(knb.ReinterpretCast<half>()[off], half(0.0f), pad);
        Duplicate(rvb.ReinterpretCast<half>()[off], half(0.0f), pad);
        PipeBarrier<PIPE_V>();
    }
    kda950::NormSumsVF<MT>((__ubuf__ bfloat16_t*)qnb.GetPhyAddr(),
        (__ubuf__ bfloat16_t*)knb.GetPhyAddr(), (__ubuf__ float*)red.GetPhyAddr());
    PipeBarrier<PIPE_V>();
    Adds(red, red, EPS, 2 * MT);
    Rsqrt(red, red, 2 * MT);
    PipeBarrier<PIPE_V>();
    const int mid = MID0 + (hp * MT / BS) * BS;
    // Each 32-row diagonal band is centered at its midpoint.
    // With |bound| <= 5, centered exponents stay above log(FLT_MIN).
    if (lower_bound >= -5.0f && lower_bound <= 0.0f) {
        kda950::PrepareRowsVF<MT, true>((__ubuf__ bfloat16_t*)qnb.GetPhyAddr(),
            (__ubuf__ bfloat16_t*)knb.GetPhyAddr(), (__ubuf__ bfloat16_t*)rvb.GetPhyAddr(),
            (__ubuf__ float*)red.GetPhyAddr(), (__ubuf__ float*)gfp.GetPhyAddr(),
            (__ubuf__ float*)gf[(M - 1) * D].GetPhyAddr(),
            (__ubuf__ float*)gf[mid * D].GetPhyAddr(), (__ubuf__ float*)bbp.GetPhyAddr(),
            (__ubuf__ float*)kf.GetPhyAddr(), (__ubuf__ bfloat16_t*)qgb.GetPhyAddr(),
            (__ubuf__ bfloat16_t*)rkb.GetPhyAddr(), (__ubuf__ bfloat16_t*)rvbo.GetPhyAddr(),
            (__ubuf__ bfloat16_t*)kgb.GetPhyAddr(), (__ubuf__ bfloat16_t*)pga.GetPhyAddr(),
            (__ubuf__ bfloat16_t*)pgk.GetPhyAddr(), (__ubuf__ bfloat16_t*)pgb.GetPhyAddr());
    } else {
        kda950::PrepareRowsVF<MT, false>((__ubuf__ bfloat16_t*)qnb.GetPhyAddr(),
            (__ubuf__ bfloat16_t*)knb.GetPhyAddr(), (__ubuf__ bfloat16_t*)rvb.GetPhyAddr(),
            (__ubuf__ float*)red.GetPhyAddr(), (__ubuf__ float*)gfp.GetPhyAddr(),
            (__ubuf__ float*)gf[(M - 1) * D].GetPhyAddr(),
            (__ubuf__ float*)gf[mid * D].GetPhyAddr(), (__ubuf__ float*)bbp.GetPhyAddr(),
            (__ubuf__ float*)kf.GetPhyAddr(), (__ubuf__ bfloat16_t*)qgb.GetPhyAddr(),
            (__ubuf__ bfloat16_t*)rkb.GetPhyAddr(), (__ubuf__ bfloat16_t*)rvbo.GetPhyAddr(),
            (__ubuf__ bfloat16_t*)kgb.GetPhyAddr(), (__ubuf__ bfloat16_t*)pga.GetPhyAddr(),
            (__ubuf__ bfloat16_t*)pgk.GetPhyAddr(), (__ubuf__ bfloat16_t*)pgb.GetPhyAddr());
    }
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(em2);
    WaitFlag<HardEvent::V_MTE2>(em2);
#else
    WaitFlag<HardEvent::MTE2_V>(e2vq);
    if (rows < MT) {
        // Zero through half to avoid numeric conversion and out-of-range GM reads.
        Duplicate(qnb.ReinterpretCast<half>()[rows * D], half(0.0f), (MT - rows) * D);
        PipeBarrier<PIPE_V>();
    }
    Cast(qf, qnb, RoundMode::CAST_NONE, NG);
    PipeBarrier<PIPE_V>();

    Mul(t2, qf, qf, NG);
    PipeBarrier<PIPE_V>();
    RowReduce(red, ef, t2);
    Adds(red, red, EPS, MT);
    Rsqrt(red, red, MT);
    PipeBarrier<PIPE_V>();
    Brcb(red[64], red, 2, BrcbRepeatParams(1, 8));
    PipeBarrier<PIPE_V>();
    Mul(qf, qf, red[64], 64, MT, BinaryRepeatParams(1, 1, 0, 16, 16, 1));
    Mul(qf[64], qf[64], red[64], 64, MT, BinaryRepeatParams(1, 1, 0, 16, 16, 1));
    PipeBarrier<PIPE_V>();
    Cast(qnb2, qf, RoundMode::CAST_RINT, NG);
    PipeBarrier<PIPE_V>();
    Cast(qf, qnb2, RoundMode::CAST_NONE, NG);
    PipeBarrier<PIPE_V>();

    WaitFlag<HardEvent::MTE2_V>(e2vk);
    if (rows < MT) {
        Duplicate(knb.ReinterpretCast<half>()[rows * D], half(0.0f), (MT - rows) * D);
        PipeBarrier<PIPE_V>();
    }
    Cast(kf, knb, RoundMode::CAST_NONE, NG);
    PipeBarrier<PIPE_V>();
    Mul(t2, kf, kf, NG);
    PipeBarrier<PIPE_V>();
    RowReduce(red, ef, t2);
    Adds(red, red, EPS, MT);
    Rsqrt(red, red, MT);
    PipeBarrier<PIPE_V>();
    Brcb(red[64], red, 2, BrcbRepeatParams(1, 8));
    PipeBarrier<PIPE_V>();
    Mul(kf, kf, red[64], 64, MT, BinaryRepeatParams(1, 1, 0, 16, 16, 1));
    Mul(kf[64], kf[64], red[64], 64, MT, BinaryRepeatParams(1, 1, 0, 16, 16, 1));
    PipeBarrier<PIPE_V>();
    Cast(knb2, kf, RoundMode::CAST_RINT, NG);
    PipeBarrier<PIPE_V>();
    Cast(kf, knb2, RoundMode::CAST_NONE, NG);
    PipeBarrier<PIPE_V>();

    // Center each gate band to keep both operand exponentials within FP32 range.
    const int32_t mid = MID0 + (hp * MT / BS) * BS;
#ifdef KDA_950_ROW_VF
    WaitFlag<HardEvent::MTE2_V>(e2vv);
    if (rows < MT) {
        Duplicate(rvb.ReinterpretCast<half>()[rows * D], half(0.0f), (MT - rows) * D);
        PipeBarrier<PIPE_V>();
    }
    kda950::PublicRowsVF<MT>(
        (__ubuf__ float*)qf.GetPhyAddr(), (__ubuf__ float*)kf.GetPhyAddr(),
        (__ubuf__ bfloat16_t*)rvb.GetPhyAddr(), (__ubuf__ float*)gfp.GetPhyAddr(),
        (__ubuf__ float*)gf[(M - 1) * D].GetPhyAddr(), (__ubuf__ float*)bbp.GetPhyAddr(),
        (__ubuf__ bfloat16_t*)qgb.GetPhyAddr(), (__ubuf__ bfloat16_t*)rkb.GetPhyAddr(),
        (__ubuf__ bfloat16_t*)rvbo.GetPhyAddr(), (__ubuf__ bfloat16_t*)kgb.GetPhyAddr());
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(em2); WaitFlag<HardEvent::V_MTE2>(em2);
#else
    Sub(zz, gfp, gf[mid * D], 64, MT, BinaryRepeatParams(1, 1, 1, 16, 16, 0));
    Sub(zz[64], gfp[64], gf[mid * D + 64], 64, MT, BinaryRepeatParams(1, 1, 1, 16, 16, 0));
    Muls(ef, gfp, LN2, NG);
    Exp(ef, ef, NG);
    PipeBarrier<PIPE_V>();

    Mul(t2, qf, ef, NG);
    PipeBarrier<PIPE_V>();
    Cast(qgb, t2, RoundMode::CAST_RINT, NG);
    PipeBarrier<PIPE_V>();

    Mul(t2, kf, ef, NG);
    PipeBarrier<PIPE_V>();
    Mul(t2, t2, bbp, 64, MT, BinaryRepeatParams(1, 1, 0, 16, 16, 1));
    Mul(t2[64], t2[64], bbp, 64, MT, BinaryRepeatParams(1, 1, 0, 16, 16, 1));
    PipeBarrier<PIPE_V>();
    Cast(rkb, t2, RoundMode::CAST_RINT, NG);
    PipeBarrier<PIPE_V>();

    WaitFlag<HardEvent::MTE2_V>(e2vv);
    if (rows < MT) {
        Duplicate(rvb.ReinterpretCast<half>()[rows * D], half(0.0f), (MT - rows) * D);
        PipeBarrier<PIPE_V>();
    }
    Cast(t2, rvb, RoundMode::CAST_NONE, NG);
    PipeBarrier<PIPE_V>();
    Mul(t2, t2, bbp, 64, MT, BinaryRepeatParams(1, 1, 0, 16, 16, 1));
    Mul(t2[64], t2[64], bbp, 64, MT, BinaryRepeatParams(1, 1, 0, 16, 16, 1));
    PipeBarrier<PIPE_V>();
    Cast(rvbo, t2, RoundMode::CAST_RINT, NG);
    PipeBarrier<PIPE_V>();
    // Place V_MTE2 after the final landing-buffer read so the next pass's
    // loads cannot overwrite it. The earlier MTE3 drain cannot protect a
    // later reader because its wait does not stall scalar instruction issue.
    SetFlag<HardEvent::V_MTE2>(em2); WaitFlag<HardEvent::V_MTE2>(em2);

    Sub(t2, gf[(M - 1) * D], gfp, 64, MT, BinaryRepeatParams(1, 1, 1, 16, 0, 16));
    Sub(t2[64], gf[(M - 1) * D + 64], gfp[64], 64, MT, BinaryRepeatParams(1, 1, 1, 16, 0, 16));
    PipeBarrier<PIPE_V>();
    Muls(t2, t2, LN2, NG);
    Exp(t2, t2, NG);
    PipeBarrier<PIPE_V>();
    Mul(t2, t2, kf, NG);
    PipeBarrier<PIPE_V>();
    Cast(kgb, t2, RoundMode::CAST_RINT, NG);
    PipeBarrier<PIPE_V>();

#endif

#endif
    // Issue stores early to overlap their transfer with Gram preparation.
    SetFlag<HardEvent::V_MTE3>(ev3);
    WaitFlag<HardEvent::V_MTE3>(ev3);
    DataCopy(Qg[xh], qgb, DataCopyParams(MT, 8, 0, 0));
    DataCopy(Kg[xh], kgb, DataCopyParams(MT, 8, 0, 0));
    DataCopy(Rk[xh], rkb, DataCopyParams(MT, 8, 0, 0));
    DataCopy(Rv[xh], rvbo, DataCopyParams(MT, 8, 0, 0));
    // Store operands per pass to avoid whole-chunk UB staging. Reuse t2
    // and gef after their final readers to keep the same rounding points
    // with fewer temporary tiles.
#ifndef KDA_950_PRE_SOLVE
#ifdef KDA_950_ROW_VF
    kda950::GramRowsVF<MT, true>(
        (__ubuf__ float*)qf.GetPhyAddr(), (__ubuf__ float*)kf.GetPhyAddr(),
        (__ubuf__ float*)gfp.GetPhyAddr(), (__ubuf__ float*)gf[mid * D].GetPhyAddr(),
        (__ubuf__ float*)bbp.GetPhyAddr(), (__ubuf__ bfloat16_t*)pga.GetPhyAddr(),
        (__ubuf__ bfloat16_t*)pgk.GetPhyAddr(), (__ubuf__ bfloat16_t*)pgb.GetPhyAddr());
    PipeBarrier<PIPE_V>();
    if (pSequences != nullptr && hp + 1 == NP) {
        SetFlag<HardEvent::V_MTE2>(em2); WaitFlag<HardEvent::V_MTE2>(em2);
    }
#else
    Muls(gef, zz, LN2, NG);
    Exp(gef, gef, NG);
    PipeBarrier<PIPE_V>();
    Mul(t2, qf, gef, NG);
    PipeBarrier<PIPE_V>();
    Cast(pga, t2, RoundMode::CAST_RINT, NG);
    Mul(t2, kf, gef, NG);
    PipeBarrier<PIPE_V>();
    Mul(t2, t2, bbp, 64, MT, BinaryRepeatParams(1, 1, 0, 16, 16, 1));
    Mul(t2[64], t2[64], bbp, 64, MT, BinaryRepeatParams(1, 1, 0, 16, 16, 1));
    PipeBarrier<PIPE_V>();
    if (pSequences != nullptr && hp + 1 == NP) {
        // Fence beta's final bb read before the next chunk reuses bb for MTE2 loads.
        SetFlag<HardEvent::V_MTE2>(em2);
        WaitFlag<HardEvent::V_MTE2>(em2);
    }
    Cast(pgk, t2, RoundMode::CAST_RINT, NG);
    Muls(gef, zz, -LN2, NG);
    Exp(gef, gef, NG);
    PipeBarrier<PIPE_V>();
    Mul(t2, kf, gef, NG);
    PipeBarrier<PIPE_V>();
    Cast(pgb, t2, RoundMode::CAST_RINT, NG);
    PipeBarrier<PIPE_V>();
#endif
#endif
    SetFlag<HardEvent::V_MTE3>(ev3);
    WaitFlag<HardEvent::V_MTE3>(ev3);
    using Cvl = kda950::PreGramCvLayout<M>;
    const int cvbase = Cvl::Base(u & 1, sub) + hp * MT * 16 * 2;
    LocalTensor<bfloat16_t> cva(TPosition::A1, cvbase + Cvl::A, MT * D);
    LocalTensor<bfloat16_t> cvk(TPosition::A1, cvbase + Cvl::K, MT * D);
    LocalTensor<bfloat16_t> cvb(TPosition::B1, cvbase + Cvl::B, MT * D);
#ifdef KDA_950_ROW_VF
    // Register stores already packed the panel. Publish one strided DMA per operand.
    const DataCopyParams publish(D / 16, MT, 0, M - MT);
    DataCopy(cva, pga, publish);
    DataCopy(cvk, pgk, publish);
    DataCopy(cvb, pgb, publish);
#else
    kda950::UbToL1Nz<MT, D, M>(cva, pga);
    kda950::UbToL1Nz<MT, D, M>(cvk, pgk);
    kda950::UbToL1Nz<MT, D, M>(cvb, pgb);
#endif
    // Drain MTE3 reads before the next pass overwrites their vector sources.
    // The separate V_MTE2 pair protects the opposite load/write dependency.
    SetFlag<HardEvent::MTE3_V>(e3p); WaitFlag<HardEvent::MTE3_V>(e3p);

    // Republish band-0 keys with band 1's reference so cross-band factors
    // cancel without underflow. Reuse rvbo after its Rv store drains to
    // avoid another landing tile.
    if (XBAND && mid == MID0) {
        Sub(t2, gfp, gf[(MID0 + BS) * D], 64, MT, BinaryRepeatParams(1, 1, 1, 16, 16, 0));
        Sub(t2[64], gfp[64], gf[(MID0 + BS) * D + 64], 64, MT,
            BinaryRepeatParams(1, 1, 1, 16, 16, 0));
        PipeBarrier<PIPE_V>();
        Muls(t2, t2, -LN2, NG);
        Exp(t2, t2, NG);
        PipeBarrier<PIPE_V>();
        Mul(t2, t2, kf, NG);
        PipeBarrier<PIPE_V>();
        Cast(rvbo, t2, RoundMode::CAST_RINT, NG);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(ev3);
        WaitFlag<HardEvent::V_MTE3>(ev3);
        LocalTensor<bfloat16_t> cvx(TPosition::B1,
            Cvl::Base(u & 1, sub) + Cvl::X + hp * MT * 16 * 2, MT * D);
        kda950::UbToL1Nz<MT, D, BS>(cvx, rvbo);
        // Fence this late store separately: the pass drain precedes it and
        // cannot protect rvbo from the next pass's cast.
        SetFlag<HardEvent::MTE3_V>(e3x);
        WaitFlag<HardEvent::MTE3_V>(e3x);
    }
    }
    if (!gateBf16) {
        // FP32 gate loads on the next chunk overwrite gf directly. Its
        // final GramRows reader follows the earlier pass-level fence.
        SetFlag<HardEvent::V_MTE2>(em2); WaitFlag<HardEvent::V_MTE2>(em2);
    }
    if (cprev >= 0) {
        post_gram(qgmk, qgout, qgo16, mbitsAll, L, Aqk16,
                  MaskS, MaskL, cprev, scale, !masksBuilt
#ifdef KDA_950_PRE_SOLVE
                  , coefficients, u - 1, sub, ev3, e3p
#endif
                  );
        masksBuilt = true;
    }
    // Wait for DONE before publishing again because flags are levels,
    // not counters; overlapping publications can lose a handshake.
    CrossCoreSetFlag<2, PIPE_MTE3>(FL_READY);
#ifdef KDA_950_PRE_SOLVE
    // Cube can run the next Gram after READY while Vector solves the previous
    // group. Cube consumes that group's L1 bank before accepting another READY.
    // The alternating bank gives the next group room for its lower-left blocks.
    if (u != 0 && u % kda950::PrepareBatch == 0)
        PublishPrepareInverse(coefficients, gf, pairedEye, bGateBf16.Get<bfloat16_t>(), inverseZeros,
                              kda950::PrepareBatch, sub, u / kda950::PrepareBatch - 1, ev3);
#endif
    cprev = c;
    // Landing-tile fences and the FP32 gate fence above protect the next
    // chunk without a full pipeline drain.
    }
    // Finish the final Gram handoff before releasing pipeline resources.
    post_gram(qgmk, qgout, qgo16, mbitsAll, L, Aqk16,
              MaskS, MaskL, cprev, scale, !masksBuilt
#ifdef KDA_950_PRE_SOLVE
              , coefficients, iterations - 1, sub, ev3, e3p
#endif
              );
#ifdef KDA_950_PRE_SOLVE
    PublishPrepareInverse(coefficients, gf, pairedEye, bGateBf16.Get<bfloat16_t>(), inverseZeros,
                          (iterations - 1) % kda950::PrepareBatch + 1, sub,
                          (iterations - 1) / kda950::PrepareBatch, ev3);
#endif
    masksBuilt = true;
    PipeBarrier<PIPE_ALL>();
    }
}
