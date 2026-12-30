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

// QDetectionPostProcess against TFLite Micro's TFLite_Detection_PostProcess
// kernel (gen_qdetection_golden.py): the fast and regular forms, with and
// without a background column, on random int8 heads. Every count, box,
// class and score must match bit for bit. Included from
// quantization_unit_test.cpp, which supplies Boost.Test, <cstring> and
// <vector>.

#include "qdetection.hpp"
#include "qdetection_golden.hpp"

namespace qdetection_test
{
    float floatOf(uint32_t bits)
    {
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

    uint32_t bitsOf(float value)
    {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    }

    struct Golden
    {
        std::size_t sets;
        std::size_t stride;
        uint32_t boxScaleBits;
        int32_t boxZeroPoint;
        uint32_t scoreScaleBits;
        int32_t scoreZeroPoint;
        uint32_t scoreThresholdBits;
        uint32_t iouThresholdBits;
        uint32_t yScaleBits;
        uint32_t xScaleBits;
        uint32_t hScaleBits;
        uint32_t wScaleBits;
        const uint32_t* anchorBits;
        const int8_t* boxEncodings;
        const int8_t* classScores;
        const uint32_t* boxBits;
        const int32_t* classes;
        const uint32_t* scoreBits;
        const uint32_t* counts;
    };

    // Builds the post-processing step from the golden case's options with
    // the host builders, then runs every input set; returns the number of
    // values that differ from TFLite Micro's.
    template<typename Post>
    std::size_t run(const Golden& g, std::size_t& detections)
    {
        static double yTable[256];
        static double xTable[256];
        static double hTable[256];
        static double wTable[256];
        static std::vector<float> anchors;
        anchors.assign(Post::NumBoxes * 4u, 0.0f);
        for (std::size_t i = 0; i < anchors.size(); ++i)
        {
            anchors[i] = floatOf(g.anchorBits[i]);
        }
        const float boxScale = floatOf(g.boxScaleBits);
        const float scoreScale = floatOf(g.scoreScaleBits);
        tinymind::buildQDetectionHalfSizeTable(boxScale, g.boxZeroPoint, floatOf(g.hScaleBits), hTable);
        tinymind::buildQDetectionHalfSizeTable(boxScale, g.boxZeroPoint, floatOf(g.wScaleBits), wTable);
        tinymind::buildQDetectionCenterTable(boxScale, g.boxZeroPoint, floatOf(g.yScaleBits), yTable);
        tinymind::buildQDetectionCenterTable(boxScale, g.boxZeroPoint, floatOf(g.xScaleBits), xTable);
        Post post;
        post.params.yCenterTable = yTable;
        post.params.xCenterTable = xTable;
        post.params.hHalfSizeTable = hTable;
        post.params.wHalfSizeTable = wTable;
        post.params.anchors = anchors.data();
        post.params.scoreScale = scoreScale;
        post.params.scoreZeroPoint = g.scoreZeroPoint;
        post.params.scoreThreshold = tinymind::qDetectionScoreThreshold(scoreScale, g.scoreZeroPoint,
                                                                         floatOf(g.scoreThresholdBits));
        post.params.iouThreshold = floatOf(g.iouThresholdBits);
        BOOST_TEST(tinymind::qDetectionBoxesAlwaysValid(post));

        static typename Post::Scratch scratch;
        typename Post::OutputType out;
        std::size_t mismatches = 0;
        const std::size_t m = Post::MaxDetections;
        for (std::size_t s = 0; s < g.sets; ++s)
        {
            post.forward(g.boxEncodings + s * Post::NumBoxes * g.stride,
                         g.classScores + s * Post::NumBoxes * Post::NumClassesWithBackground, out, scratch);
            mismatches += (out.count != g.counts[s]) ? 1u : 0u;
            detections += out.count;
            for (std::size_t k = 0; k < m; ++k)
            {
                const float box[4] = {out.boxes[k].ymin, out.boxes[k].xmin, out.boxes[k].ymax, out.boxes[k].xmax};
                for (std::size_t c = 0; c < 4u; ++c)
                {
                    mismatches += (bitsOf(box[c]) != g.boxBits[(s * m + k) * 4u + c]) ? 1u : 0u;
                }
                mismatches += (out.classes[k] != g.classes[s * m + k]) ? 1u : 0u;
                mismatches += (bitsOf(out.scores[k]) != g.scoreBits[s * m + k]) ? 1u : 0u;
            }
        }
        return mismatches;
    }
}

#define QDETECTION_GOLDEN(NAME, STRIDE) \
    qdetection_test::Golden{qdetection_golden::k##NAME##Sets, STRIDE, qdetection_golden::k##NAME##BoxScaleBits, \
        qdetection_golden::k##NAME##BoxZeroPoint, qdetection_golden::k##NAME##ScoreScaleBits, \
        qdetection_golden::k##NAME##ScoreZeroPoint, qdetection_golden::k##NAME##ScoreThresholdBits, \
        qdetection_golden::k##NAME##IouThresholdBits, qdetection_golden::k##NAME##YScaleBits, \
        qdetection_golden::k##NAME##XScaleBits, qdetection_golden::k##NAME##HScaleBits, \
        qdetection_golden::k##NAME##WScaleBits, qdetection_golden::k##NAME##AnchorBits, \
        qdetection_golden::k##NAME##BoxEncodings, qdetection_golden::k##NAME##ClassScores, \
        qdetection_golden::k##NAME##BoxBits, qdetection_golden::k##NAME##Classes, \
        qdetection_golden::k##NAME##ScoreBits, qdetection_golden::k##NAME##Counts}

BOOST_AUTO_TEST_CASE(qdetection_postprocess_matches_tflm_golden)
{
    using tinymind::QDetectionPostProcess;
    std::size_t detections = 0;
    // NumBoxes, NumClassesWithBackground, NumClasses, MaxDetections, RegularNms, DetectionsPerClass, BoxStride
    BOOST_TEST((qdetection_test::run<QDetectionPostProcess<64, 4, 3, 64, false, 100, 4> >(
                    QDETECTION_GOLDEN(FastBackground, 4), detections)) == 0u);
    BOOST_TEST((qdetection_test::run<QDetectionPostProcess<40, 5, 5, 6, false, 100, 6> >(
                    QDETECTION_GOLDEN(FastNoBackground, 6), detections)) == 0u);
    BOOST_TEST((qdetection_test::run<QDetectionPostProcess<48, 3, 2, 48, false, 100, 4> >(
                    QDETECTION_GOLDEN(FastTies, 4), detections)) == 0u);
    BOOST_TEST((qdetection_test::run<QDetectionPostProcess<64, 5, 4, 24, true, 5, 4> >(
                    QDETECTION_GOLDEN(RegularBackground, 4), detections)) == 0u);
    BOOST_TEST((qdetection_test::run<QDetectionPostProcess<50, 2, 2, 20, true, 100, 4> >(
                    QDETECTION_GOLDEN(RegularNoBackground, 4), detections)) == 0u);
    BOOST_TEST((qdetection_test::run<QDetectionPostProcess<36, 4, 3, 8, true, 3, 4> >(
                    QDETECTION_GOLDEN(RegularTies, 4), detections)) == 0u);
    // Pairs of identical boxes (IoU exactly 1 against a threshold of 1: kept).
    BOOST_TEST((qdetection_test::run<QDetectionPostProcess<32, 3, 2, 32, false, 100, 4> >(
                    QDETECTION_GOLDEN(FastDuplicates, 4), detections)) == 0u);
    BOOST_TEST((qdetection_test::run<QDetectionPostProcess<32, 2, 2, 32, true, 100, 4> >(
                    QDETECTION_GOLDEN(RegularDuplicates, 4), detections)) == 0u);
    // Scores from -3 to 3 on a 0.25 grid against a threshold of 0.5 (int8 0).
    BOOST_TEST((qdetection_test::run<QDetectionPostProcess<64, 1, 1, 64, false, 100, 4> >(
                    QDETECTION_GOLDEN(FastNearThreshold, 4), detections)) == 0u);
    BOOST_TEST((qdetection_test::run<QDetectionPostProcess<64, 3, 2, 64, true, 100, 4> >(
                    QDETECTION_GOLDEN(RegularNearThreshold, 4), detections)) == 0u);
    // y_scale, x_scale, h_scale and w_scale all different.
    BOOST_TEST((qdetection_test::run<QDetectionPostProcess<48, 4, 3, 20, true, 8, 4> >(
                    QDETECTION_GOLDEN(RegularAsymmetric, 4), detections)) == 0u);
    // 44 input sets holding 1,287 detections in all.
    BOOST_TEST(detections == 1287u);
}

BOOST_AUTO_TEST_CASE(qdetection_score_threshold_and_validity)
{
    // Scores on the logistic grid (1/256, -128): 0.3 keeps -51 and up.
    const int32_t t = tinymind::qDetectionScoreThreshold(1.0f / 256.0f, -128, 0.3f);
    BOOST_TEST(t == -51);
    BOOST_TEST(tinymind::qDetectionScoreThreshold(1.0f / 256.0f, -128, 0.0f) == -128);
    BOOST_TEST(tinymind::qDetectionScoreThreshold(1.0f / 256.0f, -128, 1.0f) == 128);

    typedef tinymind::QDetectionPostProcess<2, 2, 1, 2, false> Post;
    static double table[256];
    static double centers[256];
    tinymind::buildQDetectionHalfSizeTable(0.05f, 0, 5.0f, table);
    tinymind::buildQDetectionCenterTable(0.05f, 0, 10.0f, centers);
    BOOST_TEST(centers[128 + 20] == static_cast<double>(0.05f * 20.0f) / 10.0);
    float anchors[8] = {0.5f, 0.5f, 0.2f, 0.2f, 0.3f, 0.3f, 0.1f, 0.1f};
    Post post;
    post.params = tinymind::QDetectionParams{centers, centers, table, table, anchors, 1.0f / 256.0f, -128, t, 0.5f};
    BOOST_TEST(tinymind::qDetectionBoxesAlwaysValid(post));
    // A zero-height anchor gives an empty box, which TFLite Micro rejects.
    anchors[6] = 0.0f;
    BOOST_TEST(!tinymind::qDetectionBoxesAlwaysValid(post));
    anchors[6] = 0.1f;
    // An IoU threshold outside (0, 1] is rejected too.
    post.params.iouThreshold = 0.0f;
    BOOST_TEST(!tinymind::qDetectionBoxesAlwaysValid(post));
    post.params.iouThreshold = 1.0f;
    BOOST_TEST(tinymind::qDetectionBoxesAlwaysValid(post));
    post.params.iouThreshold = std::numeric_limits<float>::quiet_NaN();
    BOOST_TEST(!tinymind::qDetectionBoxesAlwaysValid(post));
}

BOOST_AUTO_TEST_CASE(qdetection_validity_of_no_number)
{
    // Every field of an anchor, in either anchor: a NaN center once passed,
    // since no comparison with it is true (found by the proof of the Rust
    // port, issue #466).
    typedef tinymind::QDetectionPostProcess<2, 2, 1, 2, false> Post;
    static double table[256];
    static double centers[256];
    tinymind::buildQDetectionHalfSizeTable(0.05f, 0, 5.0f, table);
    tinymind::buildQDetectionCenterTable(0.05f, 0, 10.0f, centers);
    const float good[8] = {0.5f, 0.5f, 0.2f, 0.2f, 0.3f, 0.3f, 0.1f, 0.1f};
    const float infinity = std::numeric_limits<float>::infinity();
    const float bad[4] = {std::numeric_limits<float>::quiet_NaN(), infinity, -infinity, std::numeric_limits<float>::max()};
    float anchors[8];
    std::copy(good, good + 8, anchors);
    Post post;
    post.params = tinymind::QDetectionParams{centers, centers, table, table, anchors, 1.0f / 256.0f, -128, 0, 0.5f};
    BOOST_TEST(tinymind::qDetectionBoxesAlwaysValid(post));
    for (std::size_t field = 0; field < 8; ++field)
    {
        for (std::size_t b = 0; b < 4; ++b)
        {
            anchors[field] = bad[b];
            BOOST_TEST(!tinymind::qDetectionBoxesAlwaysValid(post), "field " << field << " value " << bad[b]);
        }
        anchors[field] = good[field];
    }

    // A box scale and a center scale of 0 make every center a NaN.
    static double noCenters[256];
    tinymind::buildQDetectionCenterTable(0.0f, 0, 0.0f, noCenters);
    post.params.xCenterTable = noCenters;
    BOOST_TEST(!tinymind::qDetectionBoxesAlwaysValid(post));
    post.params.xCenterTable = centers;
    BOOST_TEST(tinymind::qDetectionBoxesAlwaysValid(post));
}

BOOST_AUTO_TEST_CASE(qdetection_validity_with_a_negative_scale)
{
    // A negative size scale turns the table around, so the narrowest box is
    // at encoding 127, not at -128.
    typedef tinymind::QDetectionPostProcess<1, 2, 1, 2, false> Post;
    static double table[256];
    static double centers[256];
    tinymind::buildQDetectionCenterTable(0.05f, 0, -10.0f, centers);
    const float anchors[4] = {0.5f, 0.5f, 0.2f, 0.2f};
    Post post;
    post.params = tinymind::QDetectionParams{centers, centers, table, table, anchors, 1.0f / 256.0f, -128, 0, 0.5f};
    tinymind::buildQDetectionHalfSizeTable(0.05f, 0, -5.0f, table);
    BOOST_TEST(table[0] > table[255]);
    BOOST_TEST(tinymind::qDetectionBoxesAlwaysValid(post));
    // exp(-0.05 * 127 / 0.25) = 9e-12: the box is empty after rounding.
    tinymind::buildQDetectionHalfSizeTable(0.05f, 0, -0.25f, table);
    BOOST_TEST(static_cast<float>(0.5 - table[255] * 0.2) == static_cast<float>(0.5 + table[255] * 0.2));
    BOOST_TEST(!tinymind::qDetectionBoxesAlwaysValid(post));
}

#undef QDETECTION_GOLDEN
