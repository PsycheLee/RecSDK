/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
        limitations under the License.
==============================================================================*/

#ifndef MXREC_LAYERNORM_MUL_H
#define MXREC_LAYERNORM_MUL_H

#include <cstdint>
#include "kernel_operator.h"

using namespace AscendC;

namespace LayerNormMul {

constexpr int USE_QUEUE_NUM = 3;
constexpr int DATA_ALIGN_BYTES = 32;
constexpr int MAX_HIDDEN = 40960;
#ifdef SUPPORT_V200
constexpr int ONEBLOCK_ELEM = 8192;
#else
constexpr int ONEBLOCK_ELEM = 4096;
#endif

/* ---------- 1. 去掉 gamma/beta ---------- */
struct Args {
    GM_ADDR x;
    GM_ADDR u;
    GM_ADDR y;
    GM_ADDR workspace;
    GM_ADDR tiling;
};

template <typename T>
class LayerNormMulKernel {
public:
    __aicore__ inline LayerNormMulKernel(const Args& args)
    {
        GET_TILING_DATA(tilingData, args.tiling);

        x = args.x;
        u = args.u;
        y = args.y;

        A = tilingData.A;
        R = tilingData.R;
        Rp = tilingData.Rp;
        epsilon = tilingData.epsilon;
        rowsPerCore = tilingData.rowsPerCore;
        tmpBufSize = tilingData.tmpBufSize;

        xGt.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), A * Rp);
        uGt.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(u), A * Rp);
        yGt.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), A * Rp);

        pipe.InitBuffer(inQ_x, 1, Rp * sizeof(T));
        pipe.InitBuffer(inQ_u, 1, Rp * sizeof(T));
        pipe.InitBuffer(outQ_z, 1, Rp * sizeof(T));
        pipe.InitBuffer(tmpBuf, tmpBufSize);
    }

    __aicore__ inline void Compute()
    {
        int64_t coreLen = rowsPerCore;
        int64_t coreSplitId = A % GetBlockNum();
        int64_t lenThisCore  = 0;
        int64_t offsetThisCore = 0;

        if (GetBlockIdx() >= coreSplitId) {
            lenThisCore  = coreLen;
            offsetThisCore = coreSplitId * (coreLen + 1) +
                             (GetBlockIdx() - coreSplitId) * coreLen;
        } else {
            lenThisCore  = coreLen + 1;
            offsetThisCore = GetBlockIdx() * (coreLen + 1);
        }

        for (int64_t a = 0; a < lenThisCore; ++a) {
            CopyIn(offsetThisCore + a);
            ComputeRow();
            CopyOut(offsetThisCore + a);
        }
    }

private:
    /* ---------- 2. 保持 GatherForRank1 风格封装 ---------- */
    template <typename DstT, typename SrcT>
    __aicore__ inline void CpPadGm2Local(LocalTensor<DstT>& lt,
                                         const GlobalTensor<SrcT>& gt,
                                         int64_t len)
    {
        uint32_t alignLen = len * sizeof(SrcT) / DATA_ALIGN_BYTES * DATA_ALIGN_BYTES;
        uint32_t unAlignLen = len * sizeof(SrcT) - alignLen;

        if (alignLen != 0)
            DataCopy(lt.ReinterpretCast<SrcT>(), gt, alignLen / sizeof(SrcT));
        if (unAlignLen != 0) {
#ifdef SUPPORT_V200
            const DataCopyExtParams params{1, unAlignLen, 0, 0, 0};
            DataCopyPad(lt.ReinterpretCast<SrcT>()[alignLen / sizeof(SrcT)],
                        gt[alignLen / sizeof(SrcT)], params);
#else
            const DataCopyExtParams params{1, unAlignLen, 0, 0, 0};
            DataCopyPad(lt.ReinterpretCast<SrcT>()[alignLen / sizeof(SrcT)],
                        gt[alignLen / sizeof(SrcT)], params);
#endif
        }
    }

    template <typename DstT, typename SrcT>
    __aicore__ inline void CpLocal2Gm(GlobalTensor<DstT>& gt,
                                      const LocalTensor<SrcT>& lt,
                                      int64_t len)
    {
        uint32_t alignLen = len * sizeof(SrcT) / DATA_ALIGN_BYTES * DATA_ALIGN_BYTES;
        uint32_t unAlignLen = len * sizeof(SrcT) - alignLen;

        if (alignLen != 0)
            DataCopy(gt, lt.ReinterpretCast<DstT>(), alignLen / sizeof(SrcT));
        if (unAlignLen != 0) {
#ifdef SUPPORT_V200
            const DataCopyExtParams params{1, unAlignLen, 0, 0, 0};
            DataCopyPad(gt[alignLen / sizeof(SrcT)],
                        lt.ReinterpretCast<DstT>()[alignLen / sizeof(SrcT)], params);
#else
            const DataCopyExtParams params{1, unAlignLen, 0, 0, 0};
            DataCopyPad(gt[alignLen / sizeof(SrcT)],
                        lt.ReinterpretCast<DstT>()[alignLen / sizeof(SrcT)], params);
#endif
        }
    }

    __aicore__ inline void CopyIn(int64_t row)
    {
        auto xLocal = inQ_x.AllocTensor<T>();
        auto uLocal = inQ_u.AllocTensor<T>();
        CpPadGm2Local<T, T>(xLocal, xGt[row * Rp], Rp);
        CpPadGm2Local<T, T>(uLocal, uGt[row * Rp], Rp);
        inQ_x.EnQue(xLocal);
        inQ_u.EnQue(uLocal);
    }

    __aicore__ inline void ComputeRow()
    {
        auto xLocal = inQ_x.DeQue<T>();
        auto uLocal = inQ_u.DeQue<T>();
        auto zLocal = outQ_z.AllocTensor<T>();

        /* 3. 官方 LN，gamma/beta 传 nullptr + 配置关闭 */
        LocalTensor<float> mean, rstd;
        const LayerNormPara para{1, R, Rp};
        static constexpr LayerNormConfig LN_CONFIG{
            .isNoGamma = true, .isNoBeta = true, .isOnlyOutput = false};
        LayerNorm<float, T, false, LN_CONFIG>(
            zLocal, mean, rstd, xLocal,
            nullptr, nullptr,        // 无 gamma/beta
            epsilon, tmpBuf, para, lnTiling);

        /* 4. Mul(u) */
        LocalTensor<float> zF = tmpBuf.Get<float>(Rp);
        LocalTensor<float> uF = tmpBuf.Get<float>(Rp * 2);
        Cast(zF, zLocal, RoundMode::CAST_NONE, Rp);
        Cast(uF, uLocal,  RoundMode::CAST_NONE, Rp);
        Mul(zF, zF, uF, Rp);
        Cast(zLocal, zF, RoundMode::CAST_NONE, Rp);

        outQ_z.EnQue(zLocal);

        inQ_x.FreeTensor(xLocal);
        inQ_u.FreeTensor(uLocal);
    }

    __aicore__ inline void CopyOut(int64_t row)
    {
        auto zLocal = outQ_z.DeQue<T>();
        CpLocal2Gm<T, T>(yGt[row * Rp], zLocal, Rp);
        outQ_z.FreeTensor(zLocal);
    }

private:
    GM_ADDR x, u, y;
    int64_t A, R, Rp;
    float epsilon;
    int64_t rowsPerCore;
    uint32_t tmpBufSize;

    GlobalTensor<T> xGt, uGt, yGt;
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inQ_x, inQ_u;
    TQue<QuePosition::VECOUT, 1> outQ_z;
    TBuf<QuePosition::VECCALC> tmpBuf;
    LayerNormSeparateTiling lnTiling;
};

}  // namespace LayerNormMul

#endif  // MXREC_LAYERNORM_MUL_H
