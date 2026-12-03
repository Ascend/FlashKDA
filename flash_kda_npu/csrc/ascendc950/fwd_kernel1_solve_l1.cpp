// 950-only assembly/WU: preserve both BF16 coupling boundaries in L1.
// W/U consumes the coupled inverse directly in L1.
#include "kernel_operator.h"
using namespace AscendC;
namespace kda950 {
template<bool Transpose>
__aicore__ inline void LoadInverseSub(LocalTensor<bfloat16_t> dst,
                                     LocalTensor<bfloat16_t> src) {
    LoadData2DParamsV2 p{};
    p.mStep=2; p.kStep=2; p.srcStride=4; p.dstStride=2;
    p.ifTranspose=Transpose;
    LoadData(dst,src,p);
}
}
__aicore__ inline void SolveL1(
    GM_ADDR pRk, GM_ADDR pRv, GM_ADDR pW, GM_ADDR pU, int32_t first, int32_t count,
#if defined(KDA_950_MIXED_SOLVE) || defined(KDA_950_PRE_SOLVE)
    int32_t l1Slot) {
#else
    GM_ADDR pX, GM_ADDR pNeg) {
#endif
    static_assert(KDA_CHUNK==64, "L1 assembly/WU requires M64");
    constexpr int M=64, S=32, D=128, Batch=KDA_WU_NCHUNK;
    static_assert(Batch>=1 && Batch*M*D*2<=64*1024, "single-pass L0B capacity");
    static_assert(Batch*M*D*4<=256*1024, "single-pass L0C capacity");
    if(first>=count) return;
    const int nch=count-first<Batch?count-first:Batch;
    TPipe pipe;
    auto e21=pipe.AllocEventID<HardEvent::MTE2_MTE1>();
    auto e1m=pipe.AllocEventID<HardEvent::MTE1_M>();
    auto emf=pipe.AllocEventID<HardEvent::M_FIX>();
#if defined(KDA_950_MIXED_SOLVE) || defined(KDA_950_PRE_SOLVE)
#ifdef KDA_950_PRE_SOLVE
    constexpr int tileStride = kda950::PrepareInverseTile;
    constexpr int inverseBase = kda950::PrepareInverseBase;
    constexpr int scratch = kda950::PrepareScratch;
#else
    constexpr int tileStride = kda950::InverseTile;
    constexpr int inverseBase = 0;
    constexpr int scratch = kda950::InverseBytes;
#endif
    constexpr int negStride = tileStride;
    const int inverseOffset = inverseBase + l1Slot * tileStride * sizeof(bfloat16_t);
    LocalTensor<bfloat16_t> x(TPosition::A1, inverseOffset, nch * tileStride);
    LocalTensor<bfloat16_t> neg(TPosition::B1, inverseOffset + M * M * 2, nch * tileStride - M * M);
    LocalTensor<bfloat16_t> product(TPosition::B1, scratch, Batch * S * S);
    LocalTensor<bfloat16_t> rhs(TPosition::B1, scratch + Batch * S * S * 2, Batch * M * D);
#else
    constexpr int tileStride = M * M, negStride = S * S;
    TBuf<TPosition::A1> bx,bn;
    TBuf<TPosition::B1> bp,br;
    pipe.InitBuffer(bx,Batch*M*M*2); pipe.InitBuffer(bn,Batch*S*S*2);
    pipe.InitBuffer(bp,Batch*S*S*2); pipe.InitBuffer(br,Batch*M*D*2);
    auto x=bx.Get<bfloat16_t>(), neg=bn.Get<bfloat16_t>();
    auto product=bp.Get<bfloat16_t>(), rhs=br.Get<bfloat16_t>();
#endif
    LocalTensor<bfloat16_t> aa(TPosition::A2,0,Batch*M*M), bb(TPosition::B2,0,Batch*M*D);
    LocalTensor<float> cc(TPosition::CO1,0,Batch*M*D);
    GlobalTensor<bfloat16_t> gk,gv,gw; GlobalTensor<float> gu;
    gk.SetGlobalBuffer((__gm__ bfloat16_t*)pRk); gv.SetGlobalBuffer((__gm__ bfloat16_t*)pRv);
    gw.SetGlobalBuffer((__gm__ bfloat16_t*)pW); gu.SetGlobalBuffer((__gm__ float*)pU);
#if !defined(KDA_950_MIXED_SOLVE) && !defined(KDA_950_PRE_SOLVE)
    GlobalTensor<bfloat16_t> gx,gn;
    gx.SetGlobalBuffer((__gm__ bfloat16_t*)pX); gn.SetGlobalBuffer((__gm__ bfloat16_t*)pNeg);
    for(int ch=0;ch<nch;++ch) {
        DataCopy(x[ch*M*M],gx[uint64_t(first+ch)*M*M],Nd2NzParams(1,M,M,0,M,M,1,0));
        DataCopy(neg[ch*S*S],gn[uint64_t(first+ch)*S*S],Nd2NzParams(1,S,S,0,S,S,1,0));
    }
    SetFlag<HardEvent::MTE2_MTE1>(e21); WaitFlag<HardEvent::MTE2_MTE1>(e21);
#endif
    for(int pass=0;pass<2;++pass) {
        for(int ch=0;ch<nch;++ch) {
            auto a=aa[ch*M*M], b=bb[ch*M*D]; auto c=cc[ch*M*D]; auto tile=x[ch*tileStride];
            if(pass==0) {
                kda950::LoadNz<S,S>(a,neg[ch*negStride]);
                kda950::LoadInverseSub<true>(b,tile);
            } else {
                kda950::LoadInverseSub<false>(a,tile[2*M*16+S*16]);
                kda950::LoadTransposeNz<S,S>(b,product[ch*S*S]);
            }
            SetFlag<HardEvent::MTE1_M>(e1m); WaitFlag<HardEvent::MTE1_M>(e1m);
            Mmad(c,a,b,MmadParams(S,S,S,0,false,true));
            SetFlag<HardEvent::M_FIX>(emf); WaitFlag<HardEvent::M_FIX>(emf);
            if(pass==0) kda950::L0cToL1Nz<S,S>(product[ch*S*S],c);
            else kda950::L0cToL1Nz<S,S,M>(tile[S*16],c);
        }
        // Phase boundary drains FIX->L1 before operand slots are reused.
        PipeBarrier<PIPE_ALL>();
    }
    for(int ch=0;ch<nch;++ch) kda950::LoadNz<M,M>(aa[ch*M*M],x[ch*tileStride]);
    for(int pass=0;pass<2;++pass) {
        auto input=pass==0?gk:gv;
        for(int ch=0;ch<nch;++ch)
            DataCopy(rhs[ch*M*D],input[uint64_t(first+ch)*M*D],Nd2NzParams(1,M,D,0,D,M,1,0));
        SetFlag<HardEvent::MTE2_MTE1>(e21); WaitFlag<HardEvent::MTE2_MTE1>(e21);
        for(int ch=0;ch<nch;++ch) {
            auto a=aa[ch*M*M], b=bb[ch*M*D]; auto c=cc[ch*M*D];
            uint64_t ri=uint64_t(first+ch)*M*D;
            kda950::LoadTransposeNz<M,D>(b,rhs[ch*M*D]);
            SetFlag<HardEvent::MTE1_M>(e1m); WaitFlag<HardEvent::MTE1_M>(e1m);
            Mmad(c,a,b,MmadParams(M,D,M,0,false,true));
            SetFlag<HardEvent::M_FIX>(emf); WaitFlag<HardEvent::M_FIX>(emf);
            if(pass==0) kda950::StoreNd<M,D>(gw[ri],c,D);
            else kda950::StoreNd<M,D>(gu[ri],c,D);
        }
        // One L0B/C slot per chunk; reuse between W and U only after drain.
        PipeBarrier<PIPE_ALL>();
    }
}

#if defined(KDA_950_MIXED_SOLVE)
extern "C" __global__ __aicore__ void kda_solve_mixed(
    GM_ADDR pL, GM_ADDR pEye,
    GM_ADDR pRk, GM_ADDR pRv, GM_ADDR pW, GM_ADDR pU,
    int32_t padded_count, int32_t count, int32_t blocks) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    constexpr int group = 2 * NCH;
    constexpr uint16_t ready = 0, credit = 2;
    const int stride = blocks * group;
    if ASCEND_IS_AIV {
        const int block = GetBlockIdx() / GetTaskRation();
        const int lane = GetSubBlockIdx();
        int round = 0;
        for (int first = block * group; first < count; first += stride, ++round) {
            const int slot = round & 1;
            // The two AIVs publish disjoint tiles. Each slot stays live until
            // Cube finishes using that group's coupled inverse for W/U.
            if (round >= 2) CrossCoreWaitFlag(credit + slot);
            SolveWide(pL, pEye, padded_count, first + lane * NCH, slot * group + lane * NCH);
            CrossCoreSetFlag<2, PIPE_MTE3>(ready + slot);
        }
    }
    if ASCEND_IS_AIC {
        int round = 0;
        for (int first = GetBlockIdx() * group; first < count; first += stride, ++round) {
            const int slot = round & 1;
            CrossCoreWaitFlag(ready + slot);
            const int end = first + group < count ? first + group : count;
            for (int tile = first; tile < end; tile += KDA_WU_NCHUNK)
                SolveL1(pRk, pRv, pW, pU, tile, end, slot * group + tile - first);
            if (first + 2 * stride < count) CrossCoreSetFlag<2, PIPE_FIX>(credit + slot);
        }
    }
    PipeBarrier<PIPE_ALL>();
}
#elif !defined(KDA_950_PRE_SOLVE)
extern "C" __global__ __aicore__ void kda_solve_fused(
    GM_ADDR pX, GM_ADDR pNeg, GM_ADDR pRk, GM_ADDR pRv,
    GM_ADDR pW, GM_ADDR pU, int32_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    SolveL1(pRk, pRv, pW, pU, GetBlockIdx() * KDA_WU_NCHUNK, count, pX, pNeg);
}
#endif
