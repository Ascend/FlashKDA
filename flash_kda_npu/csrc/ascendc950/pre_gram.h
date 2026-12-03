#ifndef FLASH_KDA_950_PRE_GRAM_H
#define FLASH_KDA_950_PRE_GRAM_H

// Pre-Gram arithmetic, gate prefixes and optional direct communication.
#include "kernel_operator.h"
#if defined(KDA_950_ROW_VF) || defined(KDA_950_PREFIX_VF)
#include "reg_compute/kernel_reg_compute_intf.h"
#endif

namespace kda950 {
// Conservative GM baseline: native 2Dv2 loads, single live transaction.
// Recenter and BF16 rounding remain in the existing vector producer.
template<int Chunk>
__aicore__ inline void PreGram(GM_ADDR pa, GM_ADDR pk, GM_ADDR pb, GM_ADDR px,
                              GM_ADDR po, GM_ADDR pl, int count, int unroll) {
    constexpr int Depth=128, Band=Chunk>32?32:Chunk;
    static_assert(Chunk==16 || Chunk==32 || Chunk==64, "950 baseline supports M16/32/64");
    static_assert(2*Chunk*Depth*2<=64*1024, "L0A capacity exceeded");
    static_assert(Chunk*Depth*2<=64*1024, "L0B capacity exceeded");
    static_assert(2*Chunk*Chunk*4<=256*1024, "L0C capacity exceeded");
    TPipe pipe;
    TBuf<TPosition::A1> bufA,bufK;
    TBuf<TPosition::B1> bufB;
    pipe.InitBuffer(bufA,Chunk*Depth*2);
    pipe.InitBuffer(bufK,Chunk*Depth*2);
    pipe.InitBuffer(bufB,Chunk*Depth*2);
    auto a1=bufA.Get<bfloat16_t>(), k1=bufK.Get<bfloat16_t>(), b1=bufB.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> a2(TPosition::A2,0,Chunk*Depth);
    LocalTensor<bfloat16_t> k2(TPosition::A2,Chunk*Depth*2,Chunk*Depth);
    LocalTensor<bfloat16_t> b2(TPosition::B2,0,Chunk*Depth);
    LocalTensor<float> co(TPosition::CO1,0,Chunk*Chunk);
    LocalTensor<float> cl(TPosition::CO1,Chunk*Chunk*4,Chunk*Chunk);
    GlobalTensor<bfloat16_t> a,k,b,x;
    GlobalTensor<float> o,l;
    a.SetGlobalBuffer((__gm__ bfloat16_t*)pa); k.SetGlobalBuffer((__gm__ bfloat16_t*)pk);
    b.SetGlobalBuffer((__gm__ bfloat16_t*)pb); x.SetGlobalBuffer((__gm__ bfloat16_t*)px);
    o.SetGlobalBuffer((__gm__ float*)po); l.SetGlobalBuffer((__gm__ float*)pl);
    for(int u=0;u<unroll;++u) {
        CrossCoreWaitFlag(8);
        for(int s=0;s<2;++s) {
            int c=GetBlockIdx()*2*unroll+2*u+s;
            if(c>=count)c=count-1;
            uint64_t off=uint64_t(c)*Chunk*Depth, out=uint64_t(c)*Chunk*Chunk;
            DataCopy(a1,a[off],Nd2NzParams(1,Chunk,Depth,0,Depth,Chunk,1,0));
            DataCopy(k1,k[off],Nd2NzParams(1,Chunk,Depth,0,Depth,Chunk,1,0));
            DataCopy(b1,b[off],Nd2NzParams(1,Chunk,Depth,0,Depth,Chunk,1,0));
            PipeBarrier<PIPE_ALL>();
            LoadNz<Chunk,Depth>(a2,a1); LoadNz<Chunk,Depth>(k2,k1); LoadNz<Chunk,Depth>(b2,b1);
            PipeBarrier<PIPE_ALL>();
            Mmad(co,a2,b2,MmadParams(Chunk,Chunk,Depth,0,false,true));
            Mmad(cl,k2,b2,MmadParams(Chunk,Chunk,Depth,0,false,true));
            PipeBarrier<PIPE_ALL>();
            StoreNd<Chunk,Chunk>(o[out],co,Chunk); StoreNd<Chunk,Chunk>(l[out],cl,Chunk);
            PipeBarrier<PIPE_ALL>();
            if constexpr(Chunk>32) {
                DataCopy(a1,a[off+Band*Depth],Nd2NzParams(1,Band,Depth,0,Depth,Band,1,0));
                DataCopy(k1,k[off+Band*Depth],Nd2NzParams(1,Band,Depth,0,Depth,Band,1,0));
                DataCopy(b1,x[uint64_t(c)*Band*Depth],Nd2NzParams(1,Band,Depth,0,Depth,Band,1,0));
                PipeBarrier<PIPE_ALL>();
                LoadNz<Band,Depth>(a2,a1); LoadNz<Band,Depth>(k2,k1); LoadNz<Band,Depth>(b2,b1);
                PipeBarrier<PIPE_ALL>();
                Mmad(co,a2,b2,MmadParams(Band,Band,Depth,0,false,true));
                Mmad(cl,k2,b2,MmadParams(Band,Band,Depth,0,false,true));
                PipeBarrier<PIPE_ALL>();
                StoreNd<Band,Band>(o[out+Band*Chunk],co,Chunk);
                StoreNd<Band,Band>(l[out+Band*Chunk],cl,Chunk);
                PipeBarrier<PIPE_ALL>();
            }
        }
        CrossCoreSetFlag<2,PIPE_FIX>(9);
    }
}

#if defined(KDA_950_ROW_VF)
// Match the high-level BF16 Cast: RINT, SAT, packed 32-bit register layout.
__simd_callee__ inline void StoreRounded(__ubuf__ bfloat16_t* dst,
                                        AscendC::Reg::RegTensor<float>& value,
                                        AscendC::Reg::MaskReg& mask) {
    using namespace AscendC;
    using namespace AscendC::Reg;
    static constexpr CastTrait trait = {RegLayout::ZERO, SatMode::SAT,
                                 MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    RegTensor<bfloat16_t> rounded;
    Cast<bfloat16_t, float, trait>(rounded, value, mask);
    StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dst, rounded, mask);
}

// Q/K have already crossed the normalization BF16 rounding boundary.
// Each Mul remains a separate FP32 operation; no FMA or reassociation.
template<int Rows>
__simd_vf__ inline void PublicRowsVF(
    __ubuf__ float* q, __ubuf__ float* k, __ubuf__ bfloat16_t* v,
    __ubuf__ float* gate, __ubuf__ float* last, __ubuf__ float* beta,
    __ubuf__ bfloat16_t* qg, __ubuf__ bfloat16_t* rk,
    __ubuf__ bfloat16_t* rv, __ubuf__ bfloat16_t* kg) {
    using namespace AscendC;
    using namespace AscendC::Reg;
    static constexpr CastTrait up = {RegLayout::ZERO, SatMode::SAT,
                              MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
    uint32_t lanes = 64;
    auto mask = UpdateMask<float>(lanes);
    RegTensor<float> qr, kr, vr, gr, lr, br, e, t;
    RegTensor<bfloat16_t> vb;
    for (uint16_t half = 0; half < 2; ++half) {
        LoadAlign(lr, last + half * 64);
        for (uint16_t row = 0; row < Rows; ++row) {
            uint32_t off = row * 128 + half * 64;
            LoadAlign(qr, q + off); LoadAlign(kr, k + off);
            LoadAlign(gr, gate + off);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(br, beta + row * 8);
            Muls(e, gr, 0.6931471805599453f, mask); Exp(e, e, mask);
            Mul(t, qr, e, mask); StoreRounded(qg + off, t, mask);
            Mul(t, kr, e, mask); Mul(t, t, br, mask); StoreRounded(rk + off, t, mask);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(vb, v + off);
            Cast<float, bfloat16_t, up>(vr, vb, mask);
            Mul(t, vr, br, mask); StoreRounded(rv + off, t, mask);
            Sub(t, lr, gr, mask); Muls(t, t, 0.6931471805599453f, mask);
            Exp(t, t, mask); Mul(t, t, kr, mask); StoreRounded(kg + off, t, mask);
        }
    }
}

template<int Rows, bool Nz>
__simd_callee__ inline void StoreGramOperand(
    __ubuf__ bfloat16_t* dst, AscendC::Reg::RegTensor<float>& value,
    AscendC::Reg::MaskReg& mask, AscendC::Reg::MaskReg& packedMask) {
    if constexpr (Nz) {
        using namespace AscendC;
        using namespace AscendC::Reg;
        static constexpr CastTrait trait = {RegLayout::ZERO, SatMode::SAT,
                                    MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        RegTensor<bfloat16_t> rounded, dense, unused;
        Cast<bfloat16_t, float, trait>(rounded, value, mask);
        DeInterleave(dense, unused, rounded, rounded);
        // Each 32-byte block advances to the same row in the next NZ fractal.
        StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(dst, dense, Rows, packedMask);
    } else {
        StoreRounded(dst, value, mask);
    }
}

#ifdef KDA_950_PRE_SOLVE
template<int Rows>
__simd_vf__ inline void NormSumsVF(
    __ubuf__ bfloat16_t* q, __ubuf__ bfloat16_t* k, __ubuf__ float* norms) {
    using namespace AscendC::Reg;
    static constexpr CastTrait up = {RegLayout::ZERO, SatMode::SAT,
        MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
    uint32_t lanes = 64, scalar = 1;
    auto mask = UpdateMask<float>(lanes);
    auto single = UpdateMask<float>(scalar);
    RegTensor<bfloat16_t> lo, hi;
    RegTensor<float> l, h, sum;
    for (int input = 0; input < 2; ++input) {
        auto src = input == 0 ? q : k;
        for (int row = 0; row < Rows; ++row) {
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(lo, src + row * 128);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(hi, src + row * 128 + 64);
            Cast<float, bfloat16_t, up>(l, lo, mask);
            Cast<float, bfloat16_t, up>(h, hi, mask);
            Mul(l, l, l, mask); Mul(h, h, h, mask);
            Add(l, l, h, mask);
            Reduce(sum, l, mask);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(norms + input * Rows + row, sum, single);
        }
    }
}

template<int Rows, bool HasBias>
__simd_vf__ inline void ActivateGateVF(
    __ubuf__ float* gate, __ubuf__ float* bias, float aexp, float bound) {
    using namespace AscendC::Reg;
    static constexpr ExpSpecificMode native = {
        MaskMergeMode::ZEROING, ExpAlgo::PRECISION_1ULP_FTZ_TRUE};
    uint32_t lanes = 64;
    auto mask = UpdateMask<float>(lanes);
    RegTensor<float> value, b, one;
    Duplicate(one, 1.0f, mask);
    for (int half = 0; half < 2; ++half) {
        if constexpr (HasBias) LoadAlign(b, bias + half * 64);
        for (int row = 0; row < Rows; ++row) {
            auto dst = gate + row * 128 + half * 64;
            LoadAlign(value, dst);
            if constexpr (HasBias) Add(value, value, b, mask);
            Muls(value, value, aexp, mask);
            Exp<float, &native>(value, value, mask);
            Adds(value, value, 1.0f, mask);
            Div(value, one, value, mask);
            Muls(value, value, bound, mask);
            StoreAlign(dst, value, mask);
        }
    }
}

template<int Rows, bool NormalCenteredExp>
__simd_vf__ inline void PrepareRowsVF(
    __ubuf__ bfloat16_t* q, __ubuf__ bfloat16_t* k, __ubuf__ bfloat16_t* v,
    __ubuf__ float* norms, __ubuf__ float* gate, __ubuf__ float* last,
    __ubuf__ float* ref, __ubuf__ float* beta, __ubuf__ float* normalizedK,
    __ubuf__ bfloat16_t* qg, __ubuf__ bfloat16_t* rk,
    __ubuf__ bfloat16_t* rv, __ubuf__ bfloat16_t* kg,
    __ubuf__ bfloat16_t* a, __ubuf__ bfloat16_t* kb, __ubuf__ bfloat16_t* b) {
    using namespace AscendC::Reg;
    static constexpr CastTrait up = {RegLayout::ZERO, SatMode::SAT,
        MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
    static constexpr CastTrait down = {RegLayout::ZERO, SatMode::SAT,
        MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr ExpSpecificMode float_normal = {
        MaskMergeMode::ZEROING, ExpAlgo::PRECISION_1ULP_FTZ_TRUE};
    uint32_t lanes = 64, packed = 64;
    auto mask = UpdateMask<float>(lanes);
    auto packedMask = UpdateMask<bfloat16_t>(packed);
    RegTensor<float> qr, kr, vr, gr, lr, rr, br, e, t, z, nq, nk;
    RegTensor<bfloat16_t> bf;
    for (int half = 0; half < 2; ++half) {
        LoadAlign(lr, last + half * 64);
        LoadAlign(rr, ref + half * 64);
        for (int row = 0; row < Rows; ++row) {
            int off = row * 128 + half * 64;
            int nz = half * 64 * Rows + row * 16;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(nq, norms + row);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(nk, norms + Rows + row);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(bf, q + off);
            Cast<float, bfloat16_t, up>(qr, bf, mask);
            Mul(qr, qr, nq, mask);
            Cast<bfloat16_t, float, down>(bf, qr, mask);
            Cast<float, bfloat16_t, up>(qr, bf, mask);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(bf, k + off);
            Cast<float, bfloat16_t, up>(kr, bf, mask);
            Mul(kr, kr, nk, mask);
            Cast<bfloat16_t, float, down>(bf, kr, mask);
            Cast<float, bfloat16_t, up>(kr, bf, mask);
            StoreAlign(normalizedK + off, kr, mask);
            LoadAlign(gr, gate + off);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(br, beta + row * 8);
            Muls(e, gr, 0.6931471805599453f, mask); Exp(e, e, mask);
            Mul(t, qr, e, mask); StoreRounded(qg + off, t, mask);
            Mul(t, kr, e, mask); Mul(t, t, br, mask); StoreRounded(rk + off, t, mask);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(bf, v + off);
            Cast<float, bfloat16_t, up>(vr, bf, mask);
            Mul(t, vr, br, mask); StoreRounded(rv + off, t, mask);
            Sub(t, lr, gr, mask); Muls(t, t, 0.6931471805599453f, mask);
            Exp(t, t, mask); Mul(t, t, kr, mask); StoreRounded(kg + off, t, mask);
            Sub(z, gr, rr, mask);
            Muls(e, z, 0.6931471805599453f, mask);
            if constexpr (NormalCenteredExp) Exp<float, &float_normal>(e, e, mask);
            else Exp(e, e, mask);
            Mul(t, qr, e, mask); StoreGramOperand<Rows, true>(a + nz, t, mask, packedMask);
            Mul(t, kr, e, mask); Mul(t, t, br, mask);
            StoreGramOperand<Rows, true>(kb + nz, t, mask, packedMask);
            Muls(e, z, -0.6931471805599453f, mask);
            if constexpr (NormalCenteredExp) Exp<float, &float_normal>(e, e, mask);
            else Exp(e, e, mask);
            Mul(t, kr, e, mask); StoreGramOperand<Rows, true>(b + nz, t, mask, packedMask);
        }
    }
}
#endif

template<int Rows, bool Nz = false>
__simd_vf__ inline void GramRowsVF(
    __ubuf__ float* q, __ubuf__ float* k, __ubuf__ float* gate,
    __ubuf__ float* reference, __ubuf__ float* beta,
    __ubuf__ bfloat16_t* a, __ubuf__ bfloat16_t* kb,
    __ubuf__ bfloat16_t* b) {
    using namespace AscendC::Reg;
    uint32_t lanes = 64, packedLanes = 64;
    auto mask = UpdateMask<float>(lanes);
    auto packedMask = UpdateMask<bfloat16_t>(packedLanes);
    RegTensor<float> qr, kr, gr, ref, br, z, e, t;
    for (uint16_t half = 0; half < 2; ++half) {
        LoadAlign(ref, reference + half * 64);
        for (uint16_t row = 0; row < Rows; ++row) {
            uint32_t off = row * 128 + half * 64;
            uint32_t dst = Nz ? half * 64 * Rows + row * 16 : off;
            LoadAlign(qr, q + off); LoadAlign(kr, k + off); LoadAlign(gr, gate + off);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(br, beta + row * 8);
            Sub(z, gr, ref, mask);
            Muls(e, z, 0.6931471805599453f, mask); Exp(e, e, mask);
            Mul(t, qr, e, mask); StoreGramOperand<Rows, Nz>(a + dst, t, mask, packedMask);
            Mul(t, kr, e, mask); Mul(t, t, br, mask);
            StoreGramOperand<Rows, Nz>(kb + dst, t, mask, packedMask);
            Muls(e, z, -0.6931471805599453f, mask); Exp(e, e, mask);
            Mul(t, kr, e, mask); StoreGramOperand<Rows, Nz>(b + dst, t, mask, packedMask);
        }
    }
}
#endif

#if defined(KDA_950_PREFIX_VF)
// Match the existing radix-8 parenthesization exactly. Keep block totals
// in registers, so no VF invocation reads its own earlier UB stores.
template<int Rows>
__simd_vf__ inline void GatePrefixVF(__ubuf__ float* gate) {
    using namespace AscendC::Reg;
    uint32_t lanes = 64;
    auto mask = UpdateMask<float>(lanes);
    RegTensor<float> r0, r1, r2, r3, r4, r5, r6, r7, previous;
    for (uint16_t half = 0; half < 2; ++half) {
        for (uint16_t block = 0; block < Rows / 8; ++block) {
            auto p = gate + block * 8 * 128 + half * 64;
            LoadAlign(r0, p); LoadAlign(r1, p + 128);
            LoadAlign(r2, p + 256); LoadAlign(r3, p + 384);
            LoadAlign(r4, p + 512); LoadAlign(r5, p + 640);
            LoadAlign(r6, p + 768); LoadAlign(r7, p + 896);
            Add(r1, r1, r0, mask); Add(r2, r2, r1, mask);
            Add(r3, r3, r2, mask); Add(r4, r4, r3, mask);
            Add(r5, r5, r4, mask); Add(r6, r6, r5, mask);
            Add(r7, r7, r6, mask);
            if (block != 0) {
                Add(r0, r0, previous, mask); Add(r1, r1, previous, mask);
                Add(r2, r2, previous, mask); Add(r3, r3, previous, mask);
                Add(r4, r4, previous, mask); Add(r5, r5, previous, mask);
                Add(r6, r6, previous, mask); Add(r7, r7, previous, mask);
            }
            Copy(previous, r7, mask);
            StoreAlign(p, r0, mask); StoreAlign(p + 128, r1, mask);
            StoreAlign(p + 256, r2, mask); StoreAlign(p + 384, r3, mask);
            StoreAlign(p + 512, r4, mask); StoreAlign(p + 640, r5, mask);
            StoreAlign(p + 768, r6, mask); StoreAlign(p + 896, r7, mask);
        }
    }
}
#endif

#if defined(KDA_950_PRE_CV)
template<int Rows> struct PreGramCvLayout {
    static constexpr int Depth = 128, Band = Rows > 32 ? 32 : Rows;
    static constexpr int A = 0, K = Rows * Depth * 2, B = 2 * Rows * Depth * 2;
    static constexpr int X = 3 * Rows * Depth * 2;
    static constexpr int PerAiv = X + Band * Depth * 2;
    static constexpr int PerSlot = 2 * PerAiv;
    static constexpr int RxQ = 192 * 1024, RxL = 208 * 1024;
    static_assert(2 * PerSlot <= 512 * 1024, "two Pre-Gram L1 slots");
    static_assert(Rows * Rows * 4 <= RxL - RxQ, "Pre-Gram Q receiver");
    static_assert(RxL + Rows * Rows * 4 <= 224 * 1024, "Pre-Gram L receiver");
    __aicore__ static inline int Base(int slot, int subcore) {
        return slot * PerSlot + subcore * PerAiv;
    }
};

#ifdef KDA_950_PRE_SOLVE
constexpr int PrepareBatch = KDA_PRE_SOLVE_BATCH;
constexpr int PrepareInverseTile = 64 * 64 + 32 * 32;
constexpr int PrepareInverseBase = 2 * PreGramCvLayout<64>::PerSlot;
constexpr int PrepareInverseBank = 2 * PrepareBatch * PrepareInverseTile * 2;
constexpr int PrepareScratch = PrepareInverseBase + 2 * PrepareInverseBank;
constexpr uint16_t PrepareInverseReady = 10;
static_assert(PrepareScratch + KDA_WU_NCHUNK * (32 * 32 + 64 * 128) * 2 <= 512 * 1024,
              "Prepare and W/U L1 workspace");
#endif

#endif
}

#endif
