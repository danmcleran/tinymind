/**
* Copyright (c) 2026 Dan McLeran
*
* Permission is hereby granted, free of charge, to any person obtaining a copy
* of this software and associated documentation files (the "Software"), to deal
* in the Software without restriction, including without limitation the rights
* to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
* copies of the Software, and to permit persons to whom the Software is
* furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in all
* copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
* AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
* OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
* SOFTWARE.
*/

#pragma once

#include "include/tinymind_platform.hpp"

#include <cstddef>
#include <cstdint>

/**
 * Detection post-processing for an SSD-style int8 detector: box decoding
 * against anchors and non-maximum suppression, the work of TensorFlow Lite's
 * TFLite_Detection_PostProcess custom operator, with TFLite Micro's results.
 *
 * The detector's two heads are int8: box encodings, NumBoxes rows of
 * BoxStride values whose first four are the center-size encoding (y, x, h, w)
 * of a box relative to its anchor, and class scores, NumBoxes rows of
 * NumClassesWithBackground values (a leading background column when there is
 * one more than NumClasses). An int8 model feeds TFLite Micro's kernel through
 * two DEQUANTIZE operators, and the kernel computes in float; this one reads
 * the int8 values and computes what that pipeline computes:
 *
 *  - a box is decoded as TFLite Micro decodes it, in double and rounded to
 *    float: ycenter = y / y_scale * anchor_h + anchor_y, half_h = 0.5 *
 *    exp(h / h_scale) * anchor_h, and the same along x. The quotient
 *    y / y_scale and 0.5 * exp(h / h_scale) each take one of 256 values, one
 *    per int8 encoding, so they are read from tables the host builds
 *    (buildQDetectionCenterTable, buildQDetectionHalfSizeTable) with the
 *    same double arithmetic: a decode is four double multiplies and two
 *    double adds, the target needs no <cmath>, and exp is the host's, which
 *    is what the importer's tests compare against;
 *  - a score is compared, sorted and suppressed as its int8 value, because
 *    dequantizing it is strictly increasing: the score threshold becomes the
 *    smallest int8 score it keeps (qDetectionScoreThreshold), and scores tied
 *    in int8 are tied in float. Only the reported scores are dequantized;
 *  - non-maximum suppression keeps TFLite Micro's order: candidates sorted by
 *    score, ties in anchor order (a stable counting sort over the 256 int8
 *    values), and a candidate is suppressed by an earlier kept one whose
 *    intersection over union exceeds the threshold. The fast form suppresses
 *    over each anchor's best class (the first of equal ones); the regular form
 *    suppresses each class on its own (at most DetectionsPerClass per class)
 *    and keeps the MaxDetections best overall, ties in the order they were
 *    found.
 *
 * Differences from TFLite Micro's kernel, none of which changes a result:
 *
 *  - boxes are decoded on first use, not all at once, and each box's area is
 *    computed once (TFLite Micro recomputes it for every pair, with the same
 *    float result); a pair of boxes that do not overlap has IoU 0 without a
 *    division, which is what TFLite Micro's division gives;
 *  - TFLite Micro fails the operator when any decoded box is empty
 *    (ymin >= ymax or xmin >= xmax). With int8 encodings the set of boxes is
 *    finite, and qDetectionBoxesAlwaysValid checks on the host that no
 *    encoding can produce one for any anchor, so forward() does not check;
 *  - output slots past the count are zero (TFLite Micro leaves the fast form's
 *    untouched);
 *  - only one class per detection in the fast form. TFLite Micro's fast form
 *    writes a second class per detection at the wrong output offset (it
 *    advances the output index per class, not per box), so the importer
 *    refuses max_classes_per_detection above 1.
 *
 * The float arithmetic that must round as TFLite Micro's does keeps each
 * product in a volatile before it is added, so that FMA contraction cannot
 * fuse a product and a sum into one rounding.
 *
 * Memory: forward() works in a caller-provided Scratch of 29 bytes per anchor,
 * 512 bytes of sort counts and 5 bytes per accumulator slot (MaxDetections plus
 * min(NumBoxes, DetectionsPerClass)): 57 KB for SSD MobileNet's 1,917 anchors.
 * TFLite Micro's kernel reads float copies of both heads and keeps another
 * float copy of every class score (4 bytes per anchor and class). No heap.
 */

namespace tinymind {

    /**
     * A decoded box, corners as TensorFlow Lite reports them.
     */
    struct QDetectionBox
    {
        float ymin;
        float xmin;
        float ymax;
        float xmax;
    };

    /**
     * Detections in score order: count valid entries, the rest zero.
     */
    template<std::size_t MaxOutputs_>
    struct QDetections
    {
        QDetectionBox boxes[MaxOutputs_];
        int32_t classes[MaxOutputs_];
        float scores[MaxOutputs_];
        std::size_t count;
    };

    /**
     * The constants a post-processing step reads. All are computed on the
     * host (the code generator emits them as constants).
     */
    struct QDetectionParams
    {
        // Box-encoding tables, 256 entries each, indexed by the int8 value + 128.
        const double* yCenterTable;    // dequantized y / y_scale (TFLite's y_scale)
        const double* xCenterTable;    // dequantized x / x_scale
        const double* hHalfSizeTable;  // 0.5 * exp(dequantized h / h_scale)
        const double* wHalfSizeTable;  // 0.5 * exp(dequantized w / w_scale)
        const float* anchors;        // NumBoxes rows of (y, x, h, w)
        float scoreScale;            // class scores' int8 grid
        int32_t scoreZeroPoint;
        int32_t scoreThreshold;      // smallest int8 score kept; 128 keeps none
        float iouThreshold;          // in (0, 1]
    };

    namespace detail {
        /**
         * A box's area, (ymax - ymin) * (xmax - xmin) in float, as TFLite
         * Micro's ComputeIntersectionOverUnion computes it. The product
         * passes through a volatile, so that no later sum can fuse with it.
         */
        inline float qDetectionArea(const QDetectionBox& b)
        {
            volatile float area = (b.ymax - b.ymin) * (b.xmax - b.xmin);
            return area;
        }

        /**
         * Intersection over union of two boxes with their areas, as TFLite
         * Micro's ComputeIntersectionOverUnion computes it in float. Boxes
         * that do not overlap return 0 without the division (TFLite Micro
         * divides 0 by the positive union, which is 0).
         */
        inline float qDetectionIoU(const QDetectionBox& a, float areaA, const QDetectionBox& b, float areaB)
        {
            if (areaA <= 0.0f || areaB <= 0.0f)
            {
                return 0.0f;
            }
            const float ymin = (a.ymin > b.ymin) ? a.ymin : b.ymin;
            const float ymax = (a.ymax < b.ymax) ? a.ymax : b.ymax;
            const float dy = ymax - ymin;
            if (!(dy > 0.0f))
            {
                return 0.0f;
            }
            const float xmin = (a.xmin > b.xmin) ? a.xmin : b.xmin;
            const float xmax = (a.xmax < b.xmax) ? a.xmax : b.xmax;
            const float dx = xmax - xmin;
            if (!(dx > 0.0f))
            {
                return 0.0f;
            }
            // Stored before the sum that reads it, against FMA contraction.
            volatile float intersection = dy * dx;
            const float intersectionValue = intersection;
            return intersectionValue / (areaA + areaB - intersectionValue);
        }
    } // namespace detail

    /**
     * Post-processing for NumBoxes anchors.
     *
     * NumClassesWithBackground is the class-score row length; NumClasses is
     * the number of classes reported (NumClassesWithBackground or one less,
     * when column 0 is a background class that is never reported).
     * RegularNms selects TFLite's regular form (per-class suppression, at most
     * DetectionsPerClass each); otherwise the fast form. BoxStride is the
     * box-encoding row length (at least 4; values past the fourth are read by
     * nothing here).
     */
    template<std::size_t NumBoxes_,
             std::size_t NumClassesWithBackground_,
             std::size_t NumClasses_,
             std::size_t MaxDetections_,
             bool RegularNms_,
             std::size_t DetectionsPerClass_ = 100,
             std::size_t BoxStride_ = 4>
    struct QDetectionPostProcess
    {
        static constexpr std::size_t NumBoxes = NumBoxes_;
        static constexpr std::size_t NumClassesWithBackground = NumClassesWithBackground_;
        static constexpr std::size_t NumClasses = NumClasses_;
        static constexpr std::size_t MaxDetections = MaxDetections_;
        static constexpr std::size_t LabelOffset = NumClassesWithBackground_ - NumClasses_;
        static constexpr std::size_t SelectedPerClass =
            (DetectionsPerClass_ < NumBoxes_) ? DetectionsPerClass_ : NumBoxes_;
        static constexpr std::size_t AccumulatorSize = MaxDetections_ + SelectedPerClass;

        static_assert(NumBoxes_ > 0 && NumBoxes_ <= 65535u, "anchor indices are 16-bit");
        static_assert(NumClasses_ > 0, "at least one class");
        static_assert(NumClassesWithBackground_ >= NumClasses_ && NumClassesWithBackground_ - NumClasses_ <= 1u,
                      "class scores hold the classes and at most one background column");
        static_assert(MaxDetections_ > 0, "at least one detection");
        static_assert(DetectionsPerClass_ > 0, "at least one detection per class");
        static_assert(BoxStride_ >= 4, "a box encoding holds y, x, h and w");
        // QDetections::classes is int32_t.
        static_assert(NumClasses_ <= 0x80000000u, "QDetectionPostProcess: class indices are 32-bit");
        // Scratch::keptIndex holds up to NumBoxes * NumClassesWithBackground - 1.
        // Divided, because the product itself could wrap.
        static_assert(!RegularNms_ || NumClassesWithBackground_ <= 0x100000000ull / NumBoxes_,
                      "QDetectionPostProcess: the regular form takes at most 2^32 class scores");

        typedef QDetections<MaxDetections_> OutputType;

        struct Scratch
        {
            QDetectionBox decoded[NumBoxes_];
            float area[NumBoxes_];
            uint8_t isDecoded[NumBoxes_];
            uint16_t candidates[NumBoxes_];
            uint16_t order[NumBoxes_];
            uint8_t active[NumBoxes_];
            int8_t bestScore[NumBoxes_];     // fast form: each anchor's best class score
            uint16_t selected[NumBoxes_];
            uint16_t counts[256];
            int8_t keptScore[AccumulatorSize];   // regular form: the best detections so far
            uint32_t keptIndex[AccumulatorSize]; // anchor * NumClassesWithBackground + column
        };

        QDetectionParams params;

        /**
         * Decode, suppress and report. boxEncodings holds NumBoxes rows of
         * BoxStride int8 values, classScores NumBoxes rows of
         * NumClassesWithBackground. out receives at most MaxDetections
         * detections in score order.
         */
        void forward(const int8_t* boxEncodings, const int8_t* classScores, OutputType& out, Scratch& scratch) const
        {
            for (std::size_t i = 0; i < NumBoxes_; ++i)
            {
                scratch.isDecoded[i] = 0;
            }
            // Overload on the form, so that only the form in use is
            // instantiated.
            const std::size_t count = select(NmsForm<RegularNms_>(), boxEncodings, classScores, out, scratch);
            for (std::size_t k = count; k < MaxDetections_; ++k)
            {
                out.boxes[k].ymin = 0.0f;
                out.boxes[k].xmin = 0.0f;
                out.boxes[k].ymax = 0.0f;
                out.boxes[k].xmax = 0.0f;
                out.classes[k] = 0;
                out.scores[k] = 0.0f;
            }
            out.count = count;
        }

        /**
         * The box TFLite Micro decodes for an anchor.
         */
        QDetectionBox decode(const int8_t* boxEncodings, std::size_t anchor) const
        {
            const int8_t* e = boxEncodings + anchor * BoxStride_;
            const float* a = params.anchors + anchor * 4u;
            // ycenter = y / y_scale * anchor_h + anchor_y in double; the
            // product is stored first so that it is not fused with the sum.
            volatile double yOffset = params.yCenterTable[static_cast<int32_t>(e[0]) + 128] *
                                      static_cast<double>(a[2]);
            volatile double xOffset = params.xCenterTable[static_cast<int32_t>(e[1]) + 128] *
                                      static_cast<double>(a[3]);
            const float ycenter = static_cast<float>(yOffset + static_cast<double>(a[0]));
            const float xcenter = static_cast<float>(xOffset + static_cast<double>(a[1]));
            const float halfH = static_cast<float>(params.hHalfSizeTable[static_cast<int32_t>(e[2]) + 128] *
                                                   static_cast<double>(a[2]));
            const float halfW = static_cast<float>(params.wHalfSizeTable[static_cast<int32_t>(e[3]) + 128] *
                                                   static_cast<double>(a[3]));
            QDetectionBox box;
            box.ymin = ycenter - halfH;
            box.xmin = xcenter - halfW;
            box.ymax = ycenter + halfH;
            box.xmax = xcenter + halfW;
            return box;
        }

        float dequantizeScore(int8_t score) const
        {
            return params.scoreScale * static_cast<float>(static_cast<int32_t>(score) - params.scoreZeroPoint);
        }

    private:
        template<bool Regular>
        struct NmsForm
        {
        };

        const QDetectionBox& decoded(const int8_t* boxEncodings, std::size_t anchor, Scratch& scratch) const
        {
            if (scratch.isDecoded[anchor] == 0)
            {
                scratch.decoded[anchor] = decode(boxEncodings, anchor);
                scratch.area[anchor] = detail::qDetectionArea(scratch.decoded[anchor]);
                scratch.isDecoded[anchor] = 1;
            }
            return scratch.decoded[anchor];
        }

        /**
         * TFLite Micro's NonMaxSuppressionSingleClassHelper over the scores
         * scores[i * stride], at most maxDetections kept, into
         * scratch.selected. Returns how many were kept.
         */
        std::size_t suppress(const int8_t* boxEncodings, const int8_t* scores, std::size_t stride,
                             std::size_t maxDetections, Scratch& scratch) const
        {
            const int32_t threshold = params.scoreThreshold;
            std::size_t numCandidates = 0;
            for (std::size_t i = 0; i < NumBoxes_; ++i)
            {
                if (static_cast<int32_t>(scores[i * stride]) >= threshold)
                {
                    scratch.candidates[numCandidates++] = static_cast<uint16_t>(i);
                }
            }
            // Stable counting sort, highest score first.
            for (std::size_t v = 0; v < 256u; ++v)
            {
                scratch.counts[v] = 0;
            }
            for (std::size_t k = 0; k < numCandidates; ++k)
            {
                ++scratch.counts[static_cast<int32_t>(scores[scratch.candidates[k] * stride]) + 128];
            }
            uint16_t start = 0;
            for (std::size_t v = 256u; v-- > 0;)
            {
                const uint16_t n = scratch.counts[v];
                scratch.counts[v] = start;
                start = static_cast<uint16_t>(start + n);
            }
            for (std::size_t k = 0; k < numCandidates; ++k)
            {
                const uint16_t anchor = scratch.candidates[k];
                const std::size_t slot = static_cast<std::size_t>(static_cast<int32_t>(scores[anchor * stride]) + 128);
                scratch.order[scratch.counts[slot]++] = anchor;
            }

            const std::size_t outputSize = (numCandidates < maxDetections) ? numCandidates : maxDetections;
            std::size_t numSelected = 0;
            std::size_t numActive = numCandidates;
            for (std::size_t k = 0; k < numCandidates; ++k)
            {
                scratch.active[k] = 1;
            }
            const float iouThreshold = params.iouThreshold;
            for (std::size_t i = 0; i < numCandidates; ++i)
            {
                if (numActive == 0 || numSelected >= outputSize)
                {
                    break;
                }
                if (scratch.active[i] == 0)
                {
                    continue;
                }
                const uint16_t kept = scratch.order[i];
                scratch.selected[numSelected++] = kept;
                scratch.active[i] = 0;
                --numActive;
                const QDetectionBox keptBox = decoded(boxEncodings, kept, scratch);
                const float keptArea = scratch.area[kept];
                for (std::size_t j = i + 1; j < numCandidates; ++j)
                {
                    if (scratch.active[j] != 0)
                    {
                        const uint16_t candidate = scratch.order[j];
                        const QDetectionBox& other = decoded(boxEncodings, candidate, scratch);
                        if (detail::qDetectionIoU(keptBox, keptArea, other, scratch.area[candidate]) > iouThreshold)
                        {
                            scratch.active[j] = 0;
                            --numActive;
                        }
                    }
                }
            }
            return numSelected;
        }

        std::size_t select(NmsForm<false>, const int8_t* boxEncodings, const int8_t* classScores, OutputType& out,
                           Scratch& scratch) const
        {
            for (std::size_t row = 0; row < NumBoxes_; ++row)
            {
                // The largest score, over four running maxima so that the
                // comparisons do not wait on each other.
                const int8_t* s = classScores + row * NumClassesWithBackground_ + LabelOffset;
                int32_t m0 = s[0];
                int32_t m1 = m0;
                int32_t m2 = m0;
                int32_t m3 = m0;
                std::size_t c = 0;
                for (; c + 4u <= NumClasses_; c += 4u)
                {
                    m0 = (s[c] > m0) ? s[c] : m0;
                    m1 = (s[c + 1u] > m1) ? s[c + 1u] : m1;
                    m2 = (s[c + 2u] > m2) ? s[c + 2u] : m2;
                    m3 = (s[c + 3u] > m3) ? s[c + 3u] : m3;
                }
                for (; c < NumClasses_; ++c)
                {
                    m0 = (s[c] > m0) ? s[c] : m0;
                }
                m0 = (m1 > m0) ? m1 : m0;
                m2 = (m3 > m2) ? m3 : m2;
                scratch.bestScore[row] = static_cast<int8_t>((m2 > m0) ? m2 : m0);
            }
            const std::size_t numSelected = suppress(boxEncodings, scratch.bestScore, 1u, MaxDetections_, scratch);
            for (std::size_t k = 0; k < numSelected; ++k)
            {
                const std::size_t anchor = scratch.selected[k];
                const int8_t* s = classScores + anchor * NumClassesWithBackground_ + LabelOffset;
                std::size_t bestClass = 0;
                for (std::size_t c = 1; c < NumClasses_; ++c)
                {
                    bestClass = (s[c] > s[bestClass]) ? c : bestClass;
                }
                out.boxes[k] = decoded(boxEncodings, anchor, scratch);
                out.classes[k] = static_cast<int32_t>(bestClass);
                out.scores[k] = dequantizeScore(s[bestClass]);
            }
            return numSelected;
        }

        std::size_t select(NmsForm<true>, const int8_t* boxEncodings, const int8_t* classScores, OutputType& out,
                           Scratch& scratch) const
        {
            std::size_t numKept = 0;
            for (std::size_t c = 0; c < NumClasses_; ++c)
            {
                const std::size_t column = c + LabelOffset;
                const int8_t* scores = classScores + column;
                const std::size_t numSelected = suppress(boxEncodings, scores, NumClassesWithBackground_,
                                                         SelectedPerClass, scratch);
                // Append this class's detections, then insert each into the
                // sorted list after any equal score: TFLite Micro's partial
                // sort ranks ties by position, earlier classes first.
                std::size_t end = numKept;
                for (std::size_t k = 0; k < numSelected; ++k)
                {
                    const std::size_t anchor = scratch.selected[k];
                    const int8_t score = scores[anchor * NumClassesWithBackground_];
                    const uint32_t index = static_cast<uint32_t>(anchor * NumClassesWithBackground_ + column);
                    std::size_t pos = end;
                    while (pos > 0 && scratch.keptScore[pos - 1] < score)
                    {
                        scratch.keptScore[pos] = scratch.keptScore[pos - 1];
                        scratch.keptIndex[pos] = scratch.keptIndex[pos - 1];
                        --pos;
                    }
                    scratch.keptScore[pos] = score;
                    scratch.keptIndex[pos] = index;
                    ++end;
                }
                numKept = (end < MaxDetections_) ? end : MaxDetections_;
            }
            for (std::size_t k = 0; k < numKept; ++k)
            {
                const std::size_t anchor = scratch.keptIndex[k] / NumClassesWithBackground_;
                const std::size_t column = scratch.keptIndex[k] - anchor * NumClassesWithBackground_;
                out.boxes[k] = decoded(boxEncodings, anchor, scratch);
                out.classes[k] = static_cast<int32_t>(column - LabelOffset);
                out.scores[k] = dequantizeScore(scratch.keptScore[k]);
            }
            return numKept;
        }
    };

#if TINYMIND_CPLUSPLUS < 201703L
    template<std::size_t A, std::size_t B, std::size_t C, std::size_t D, bool E, std::size_t F, std::size_t G>
    constexpr std::size_t QDetectionPostProcess<A, B, C, D, E, F, G>::NumBoxes;
    template<std::size_t A, std::size_t B, std::size_t C, std::size_t D, bool E, std::size_t F, std::size_t G>
    constexpr std::size_t QDetectionPostProcess<A, B, C, D, E, F, G>::NumClassesWithBackground;
    template<std::size_t A, std::size_t B, std::size_t C, std::size_t D, bool E, std::size_t F, std::size_t G>
    constexpr std::size_t QDetectionPostProcess<A, B, C, D, E, F, G>::NumClasses;
    template<std::size_t A, std::size_t B, std::size_t C, std::size_t D, bool E, std::size_t F, std::size_t G>
    constexpr std::size_t QDetectionPostProcess<A, B, C, D, E, F, G>::MaxDetections;
    template<std::size_t A, std::size_t B, std::size_t C, std::size_t D, bool E, std::size_t F, std::size_t G>
    constexpr std::size_t QDetectionPostProcess<A, B, C, D, E, F, G>::LabelOffset;
    template<std::size_t A, std::size_t B, std::size_t C, std::size_t D, bool E, std::size_t F, std::size_t G>
    constexpr std::size_t QDetectionPostProcess<A, B, C, D, E, F, G>::SelectedPerClass;
    template<std::size_t A, std::size_t B, std::size_t C, std::size_t D, bool E, std::size_t F, std::size_t G>
    constexpr std::size_t QDetectionPostProcess<A, B, C, D, E, F, G>::AccumulatorSize;
#endif

} // namespace tinymind

#if TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD
#include "qaffine.hpp"

#include <cmath>
#include <limits>

namespace tinymind {

    /**
     * Host-only: the 256-entry half-size table for one box dimension, entry
     * k = 0.5 * exp(dequantized(k - 128) / sizeScale), each value computed
     * as TFLite Micro computes it (the int8 value dequantized to float, the
     * quotient and exp in double). sizeScale is TFLite's h_scale or w_scale.
     *
     * Returns false for a scale that isUsableScale() refuses.
     */
    inline bool buildQDetectionHalfSizeTable(float boxScale, int32_t boxZeroPoint, float sizeScale, double* table)
    {
        for (int32_t k = 0; k < 256; ++k)
        {
            const float value = boxScale * static_cast<float>(k - 128 - boxZeroPoint);
            table[k] = 0.5 * std::exp(static_cast<double>(value) / static_cast<double>(sizeScale));
        }
        return isUsableScale(boxScale) && isUsableScale(sizeScale);
    }

    /**
     * Host-only: the 256-entry center table for one box coordinate, entry
     * k = dequantized(k - 128) / centerScale, the int8 value dequantized to
     * float and the quotient taken in double, as TFLite Micro decodes.
     * centerScale is TFLite's y_scale or x_scale.
     *
     * Returns false for a scale that isUsableScale() refuses.
     */
    inline bool buildQDetectionCenterTable(float boxScale, int32_t boxZeroPoint, float centerScale, double* table)
    {
        for (int32_t k = 0; k < 256; ++k)
        {
            const float value = boxScale * static_cast<float>(k - 128 - boxZeroPoint);
            table[k] = static_cast<double>(value) / static_cast<double>(centerScale);
        }
        return isUsableScale(boxScale) && isUsableScale(centerScale);
    }

    /**
     * Host-only: the smallest int8 score whose dequantized value is at least
     * threshold (TFLite compares scores >= threshold), or 128 when none is.
     */
    inline int32_t qDetectionScoreThreshold(float scoreScale, int32_t scoreZeroPoint, float threshold)
    {
        for (int32_t v = -128; v <= 127; ++v)
        {
            if (scoreScale * static_cast<float>(v - scoreZeroPoint) >= threshold)
            {
                return v;
            }
        }
        return 128;
    }

    /**
     * Host-only: true when no int8 box encoding decodes to an empty or
     * non-finite box for any anchor, so that TFLite Micro's ValidateBoxes
     * never fails the operator and forward() need not check. Decoding is
     * monotonic in each encoding (decreasing where a scale is negative), so
     * the extremes are at encodings -128 and 127. The narrowest half size is
     * checked against the float spacing at the largest center magnitude: a
     * half size at least that spacing keeps min below center below max after
     * rounding. An anchor or a table that holds a NaN or an infinity there
     * gives false. A false result may be conservative.
     */
    template<typename PostProcess>
    bool qDetectionBoxesAlwaysValid(const PostProcess& post)
    {
        const QDetectionParams& p = post.params;
        if (!(p.iouThreshold > 0.0f && p.iouThreshold <= 1.0f))
        {
            return false;
        }
        for (std::size_t i = 0; i < PostProcess::NumBoxes; ++i)
        {
            const float* a = p.anchors + i * 4u;
            for (std::size_t axis = 0; axis < 2u; ++axis)
            {
                const double* table = (axis == 0) ? p.hHalfSizeTable : p.wHalfSizeTable;
                const double* centers = (axis == 0) ? p.yCenterTable : p.xCenterTable;
                const float size = a[2 + axis];
                const float center = a[axis];
                const float first = static_cast<float>(table[0] * static_cast<double>(size));
                const float last = static_cast<float>(table[255] * static_cast<double>(size));
                if (!std::isfinite(first) || !std::isfinite(last))
                {
                    return false;
                }
                const float narrowest = (first < last) ? first : last;
                const float widest = (first < last) ? last : first;
                float largest = 0.0f;
                for (int32_t k = 0; k <= 255; k += 255)
                {
                    volatile double offset = centers[k] * static_cast<double>(size);
                    const float c = static_cast<float>(offset + static_cast<double>(center));
                    // Tested here, since a NaN fails the comparison below
                    // and would leave largest at 0.
                    if (!std::isfinite(c))
                    {
                        return false;
                    }
                    largest = (std::fabs(c) > largest) ? std::fabs(c) : largest;
                }
                const float spacing = std::nextafter(largest, std::numeric_limits<float>::infinity()) - largest;
                if (!(narrowest > 0.0f) || !(narrowest >= spacing) || !std::isfinite(largest + widest))
                {
                    return false;
                }
            }
        }
        return true;
    }

} // namespace tinymind
#endif // TINYMIND_ENABLE_FLOAT && TINYMIND_ENABLE_STD
