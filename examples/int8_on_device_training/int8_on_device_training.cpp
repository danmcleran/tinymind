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

// On-device training of an int8 CNN after its input domain shifts. The
// model is examples/onnx_digits_int8's (UCI optical digits, ONNX Runtime
// int8), generated with trainable= once per method (generate.py). A
// "new sensor" blurs each digit, lifts its black level and cuts its gain
// (scenario "photometric"), and in scenario "moved" also moves it by one
// pixel; the device then gets a few labelled digits per class in the new
// domain and adapts on them, and the adapted model is scored on the whole
// shifted test set and on the original one.
//
// Methods (the residual trunk stays frozen in all of them):
//   none       no adaptation
//   head       the dense layer's weights and biases
//   bias       the depthwise, pointwise and dense biases
//   bias_head  those biases and the dense weights
//   sparse     the depthwise and pointwise biases, 4 of 16 pointwise
//              channels, and the dense layer
//   last_two   every pointwise and dense weight and bias
//
// For each scenario, method and number of shots (1, 2, 5 and 10 per class)
// the learning rate is chosen from a grid on a validation split of the
// training set (shifted digits never used as shots): the rate whose worst
// of 10 draws of shots scores best, before the test set is touched; then each method adapts on shots drawn
// with data seeds 1 to 10 for kEpochs epochs of SGD (batch 1, softmax
// cross-entropy on the dequantized logits).
//
// Each run is repeated with the same model generated with q12.20 deltas
// (train_value_type="q12.20", no floating point on the target), at the rate
// chosen for float.
//
//   ./int8_on_device_training          the experiment, CSVs in output/

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "model_head.hpp"
#include "model_bias.hpp"
#include "model_bias_head.hpp"
#include "model_sparse.hpp"
#include "model_last_two.hpp"
#include "model_head_q.hpp"
#include "model_bias_q.hpp"
#include "model_bias_head_q.hpp"
#include "model_sparse_q.hpp"
#include "model_last_two_q.hpp"
#include "model_all_bias_head.hpp"
#include "model_all_bias_head_q.hpp"
#include "qbridge.hpp"

namespace
{
    const char* const kTrainSet = "../../optical_digits/optdigits.tra";
    const char* const kTestSet = "../../optical_digits/optdigits.tes";
    const char* const kResultsCsv = "int8_on_device_training.csv";
    const char* const kSummaryCsv = "int8_on_device_training_summary.csv";
    const char* const kMemoryCsv = "int8_on_device_training_memory.csv";

    const std::size_t kPixels = 64;
    const std::size_t kClasses = 10;
    // The training file's first kPoolSize digits are where shots come from;
    // the rest are the validation split the learning rates are chosen on.
    const std::size_t kPoolSize = 3000;
    const int kEpochs = 20;
    const int kShots[] = {1, 2, 5, 10};
    const int kSeeds = 10;
    const int kValidationSeeds = 10;
    const float kRates[] = {0.003f, 0.01f, 0.03f, 0.1f, 0.3f};

    // The new sensor: a [1 2 1] x [1 2 1] / 16 blur, a move of one pixel
    // down and right, and the black level lifted to kBlack of full scale.
    // The new sensor: a [1 2 1] x [1 2 1] / 16 blur, the black level lifted
    // to kBlack of full scale and the gain cut to kGain, and in the second
    // scenario the image moved one pixel down and right as well.
    const float kBlack = 0.15f;
    const float kGain = 0.7f;
    const int kScenarios = 2;
    const char* const kScenarioNames[kScenarios] = {"photometric", "moved"};

    struct Digit
    {
        int8_t original[kPixels];
        int8_t shifted[kScenarios][kPixels];
        int label;
    };

    std::vector<Digit> trainSet;
    std::vector<Digit> testSet;

    int8_t quantize(const float x)
    {
        const float q = std::round(x / adapt::head::kModelInputScale) + static_cast<float>(adapt::head::kModelInputZeroPoint);
        return static_cast<int8_t>(q < -128.0f ? -128.0f : (q > 127.0f ? 127.0f : q));
    }

    void shift(const float* in, float* out, const int move)
    {
        static const float kTap[3] = {0.25f, 0.5f, 0.25f};
        float blurred[kPixels];
        for (int r = 0; r < 8; ++r)
        {
            for (int c = 0; c < 8; ++c)
            {
                float sum = 0.0f;
                for (int dr = -1; dr <= 1; ++dr)
                {
                    for (int dc = -1; dc <= 1; ++dc)
                    {
                        const int rr = r + dr;
                        const int cc = c + dc;
                        if (rr >= 0 && rr < 8 && cc >= 0 && cc < 8)
                        {
                            sum += kTap[dr + 1] * kTap[dc + 1] * in[rr * 8 + cc];
                        }
                    }
                }
                blurred[r * 8 + c] = sum;
            }
        }
        for (int r = 0; r < 8; ++r)
        {
            for (int c = 0; c < 8; ++c)
            {
                const float moved = (r >= move && c >= move) ? blurred[(r - move) * 8 + (c - move)] : 0.0f;
                out[r * 8 + c] = kBlack + kGain * moved;
            }
        }
    }

    bool load(const char* path, std::vector<Digit>& digitsOut)
    {
        std::FILE* f = std::fopen(path, "r");
        if (f == nullptr)
        {
            std::fprintf(stderr, "cannot open %s\n", path);
            return false;
        }
        for (;;)
        {
            Digit d;
            float x[kPixels];
            float y[kPixels];
            int v = 0;
            if (std::fscanf(f, "%d,", &v) != 1)
            {
                break;
            }
            for (std::size_t p = 0; p < kPixels; ++p)
            {
                if (p > 0 && std::fscanf(f, "%d,", &v) != 1)
                {
                    std::fclose(f);
                    return false;
                }
                x[p] = static_cast<float>(v) / 16.0f;
            }
            if (std::fscanf(f, "%d", &d.label) != 1)
            {
                std::fclose(f);
                return false;
            }
            for (std::size_t p = 0; p < kPixels; ++p)
            {
                d.original[p] = quantize(x[p]);
            }
            for (int scenario = 0; scenario < kScenarios; ++scenario)
            {
                shift(x, y, scenario);
                for (std::size_t p = 0; p < kPixels; ++p)
                {
                    d.shifted[scenario][p] = quantize(y[p]);
                }
            }
            digitsOut.push_back(d);
        }
        std::fclose(f);
        return !digitsOut.empty();
    }

    // One arena for every model: the largest (training through the residual
    // Add keeps more activations live for backward()).
    constexpr std::size_t kArenaSize = (adapt::all_bias_head::kModelArenaSize > adapt::head::kModelArenaSize)
        ? adapt::all_bias_head::kModelArenaSize
        : adapt::head::kModelArenaSize;
    alignas(adapt::head::kModelArenaAlignment) int8_t arena[kArenaSize];

    // One method's generated model behind one interface, with float deltas
    // (Method_<method>) or q12.20 ones (Method_<method>_q).
    template<typename V>
    struct DeltaValue
    {
        static V from(const float v)
        {
            return static_cast<V>(v);
        }
    };

    template<unsigned I, unsigned F, bool S, template<typename, unsigned> class R, template<typename> class W>
    struct DeltaValue<tinymind::QValue<I, F, S, R, W> >
    {
        static tinymind::QValue<I, F, S, R, W> from(const float v)
        {
            return tinymind::floatToQValue<tinymind::QValue<I, F, S, R, W> >(v);
        }
    };

#define TINYMIND_EXAMPLE_METHOD(NS, LABEL)                                                                       \
    struct Method_##NS                                                                                           \
    {                                                                                                            \
        typedef adapt::NS::ModelTrainable Params;                                                               \
        typedef adapt::NS::ModelTrainValue Value;                                                               \
        static const char* name() { return LABEL; }                                                             \
        static std::size_t deltaSize() { return adapt::NS::kModelDeltaSize; }                                  \
        static std::size_t trainableBytes() { return adapt::NS::kModelTrainableBytes; }                         \
        static std::size_t arenaSize() { return adapt::NS::kModelArenaSize; }                                  \
        static void init(Params& p) { adapt::NS::initTrainable(p); }                                            \
        static void forward(const Params& p, const int8_t* in, int8_t* out) { adapt::NS::forward(p, in, out, arena); } \
        static void backward(Params& p, const int8_t* in, const int8_t* out, Value* d, float rate)               \
        {                                                                                                        \
            adapt::NS::backward(p, in, out, arena, d, DeltaValue<Value>::from(rate));                           \
        }                                                                                                        \
    };
    TINYMIND_EXAMPLE_METHOD(head, "head")
    TINYMIND_EXAMPLE_METHOD(bias, "bias")
    TINYMIND_EXAMPLE_METHOD(bias_head, "bias_head")
    TINYMIND_EXAMPLE_METHOD(sparse, "sparse")
    TINYMIND_EXAMPLE_METHOD(last_two, "last_two")
    TINYMIND_EXAMPLE_METHOD(head_q, "head")
    TINYMIND_EXAMPLE_METHOD(bias_q, "bias")
    TINYMIND_EXAMPLE_METHOD(bias_head_q, "bias_head")
    TINYMIND_EXAMPLE_METHOD(sparse_q, "sparse")
    TINYMIND_EXAMPLE_METHOD(last_two_q, "last_two")
    TINYMIND_EXAMPLE_METHOD(all_bias_head, "all_bias_head")
    TINYMIND_EXAMPLE_METHOD(all_bias_head_q, "all_bias_head")
#undef TINYMIND_EXAMPLE_METHOD

    const std::size_t kDeltaCapacity = 2048;
    float floatDeltas[kClasses];

    int argmax(const int8_t* logits)
    {
        int best = 0;
        for (std::size_t c = 1; c < kClasses; ++c)
        {
            if (logits[c] > logits[best])
            {
                best = static_cast<int>(c);
            }
        }
        return best;
    }

    // -dL/dz of softmax cross-entropy on the dequantized logits.
    void crossEntropyDeltas(const int8_t* logits, const int label, float* d)
    {
        float z[kClasses];
        float largest = -1e30f;
        for (std::size_t c = 0; c < kClasses; ++c)
        {
            z[c] = adapt::head::kModelOutputScale * static_cast<float>(logits[c] - adapt::head::kModelOutputZeroPoint);
            largest = (z[c] > largest) ? z[c] : largest;
        }
        float sum = 0.0f;
        for (std::size_t c = 0; c < kClasses; ++c)
        {
            z[c] = std::exp(z[c] - largest);
            sum += z[c];
        }
        for (std::size_t c = 0; c < kClasses; ++c)
        {
            d[c] = ((static_cast<int>(c) == label) ? 1.0f : 0.0f) - z[c] / sum;
        }
    }

    // A portable draw: std::mt19937's raw output is fixed by the standard,
    // its distributions are not.
    std::size_t draw(std::mt19937& rng, const std::size_t n)
    {
        return static_cast<std::size_t>(rng() % static_cast<uint32_t>(n));
    }

    std::vector<std::size_t> pickShots(const int shots, const int seed)
    {
        std::mt19937 rng(static_cast<uint32_t>(1000 * seed + shots));
        std::vector<std::size_t> byClass[kClasses];
        for (std::size_t i = 0; i < kPoolSize; ++i)
        {
            byClass[trainSet[i].label].push_back(i);
        }
        std::vector<std::size_t> picked;
        for (std::size_t c = 0; c < kClasses; ++c)
        {
            std::vector<std::size_t>& pool = byClass[c];
            for (int k = 0; k < shots; ++k)
            {
                const std::size_t j = k + draw(rng, pool.size() - static_cast<std::size_t>(k));
                const std::size_t t = pool[k];
                pool[k] = pool[j];
                pool[j] = t;
                picked.push_back(pool[k]);
            }
        }
        return picked;
    }

    template<typename M>
    double accuracy(const typename M::Params& params, const std::vector<Digit>& set, const std::size_t first,
                    const std::size_t end, const int scenario)
    {
        int8_t logits[kClasses];
        std::size_t correct = 0;
        for (std::size_t i = first; i < end; ++i)
        {
            M::forward(params, (scenario >= 0) ? set[i].shifted[scenario] : set[i].original, logits);
            correct += (argmax(logits) == set[i].label) ? 1u : 0u;
        }
        return static_cast<double>(correct) / static_cast<double>(end - first);
    }

    template<typename M>
    void adapt(typename M::Params& params, const std::vector<std::size_t>& shots, const float rate, const int seed,
               const int scenario)
    {
        std::mt19937 rng(static_cast<uint32_t>(77 + seed));
        std::vector<std::size_t> order(shots);
        int8_t logits[kClasses];
        static typename M::Value deltas[kDeltaCapacity];
        for (int epoch = 0; epoch < kEpochs; ++epoch)
        {
            for (std::size_t k = order.size(); k > 1; --k)
            {
                const std::size_t j = draw(rng, k);
                const std::size_t t = order[k - 1];
                order[k - 1] = order[j];
                order[j] = t;
            }
            for (std::size_t s : order)
            {
                const Digit& d = trainSet[s];
                M::forward(params, d.shifted[scenario], logits);
                crossEntropyDeltas(logits, d.label, floatDeltas);
                for (std::size_t c = 0; c < kClasses; ++c)
                {
                    deltas[c] = DeltaValue<typename M::Value>::from(floatDeltas[c]);
                }
                M::backward(params, d.shifted[scenario], logits, deltas, rate);
            }
        }
    }

    template<typename M>
    float chooseRate(const int shots, const int scenario)
    {
        // The rate whose worst validation draw is best: a device has no one to
        // restart a run whose ReLUs all died, so a rate that usually wins but
        // sometimes diverges loses to one that never does.
        float best = kRates[0];
        double bestWorst = -1.0;
        for (float rate : kRates)
        {
            double worst = 1.0;
            for (int seed = 1; seed <= kValidationSeeds; ++seed)
            {
                static typename M::Params params;
                M::init(params);
                adapt<M>(params, pickShots(shots, 100 + seed), rate, 100 + seed, scenario);
                const double a = accuracy<M>(params, trainSet, kPoolSize, trainSet.size(), scenario);
                worst = (a < worst) ? a : worst;
            }
            if (worst > bestWorst)
            {
                bestWorst = worst;
                best = rate;
            }
        }
        return best;
    }

    struct Stats
    {
        double sum = 0.0;
        double squares = 0.0;
        int count = 0;

        void add(const double v)
        {
            sum += v;
            squares += v * v;
            ++count;
        }

        double mean() const
        {
            return sum / count;
        }

        double sd() const
        {
            const double m = mean();
            const double var = squares / count - m * m;
            return std::sqrt(var > 0.0 ? var * count / (count - 1) : 0.0);
        }
    };

    // MQ, the same method with q12.20 deltas, adapts on the same shots at
    // the rate chosen for M.
    template<typename M, typename MQ>
    void run(std::FILE* results, std::FILE* summary, std::FILE* memory)
    {
        if (M::deltaSize() > kDeltaCapacity)
        {
            std::fprintf(stderr, "%s: delta scratch too small\n", M::name());
            return;
        }
        std::fprintf(memory, "%s,%zu,%zu,%zu,%zu\n", M::name(), M::trainableBytes(), M::deltaSize() * sizeof(float),
                     MQ::deltaSize() * sizeof(typename MQ::Value), M::arenaSize());
        for (int scenario = 0; scenario < kScenarios; ++scenario)
        {
            for (int shots : kShots)
            {
                const float rate = chooseRate<M>(shots, scenario);
                Stats shifted;
                Stats original;
                Stats fixedShifted;
                Stats fixedOriginal;
                for (int seed = 1; seed <= kSeeds; ++seed)
                {
                    static typename M::Params params;
                    M::init(params);
                    adapt<M>(params, pickShots(shots, seed), rate, seed, scenario);
                    const double a = accuracy<M>(params, testSet, 0, testSet.size(), scenario);
                    const double b = accuracy<M>(params, testSet, 0, testSet.size(), -1);
                    static typename MQ::Params fixedParams;
                    MQ::init(fixedParams);
                    adapt<MQ>(fixedParams, pickShots(shots, seed), rate, seed, scenario);
                    const double fa = accuracy<MQ>(fixedParams, testSet, 0, testSet.size(), scenario);
                    const double fb = accuracy<MQ>(fixedParams, testSet, 0, testSet.size(), -1);
                    shifted.add(a);
                    original.add(b);
                    fixedShifted.add(fa);
                    fixedOriginal.add(fb);
                    std::fprintf(results, "%s,%s,%d,%d,%g,%.6f,%.6f,%.6f,%.6f\n", kScenarioNames[scenario], M::name(),
                                 shots, seed, rate, a, b, fa, fb);
                }
                std::fprintf(summary, "%s,%s,%d,%g,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", kScenarioNames[scenario],
                             M::name(), shots, rate, shifted.mean(), shifted.sd(), original.mean(), original.sd(),
                             fixedShifted.mean(), fixedShifted.sd(), fixedOriginal.mean(), fixedOriginal.sd());
                std::printf("%-11s %-10s %2d shots  rate %-6g shifted %.4f +- %.4f   original %.4f +- %.4f   "
                            "q12.20: %.4f / %.4f\n",
                            kScenarioNames[scenario], M::name(), shots, rate, shifted.mean(), shifted.sd(),
                            original.mean(), original.sd(), fixedShifted.mean(), fixedOriginal.mean());
            }
        }
    }
}

int main()
{
    if (!load(kTrainSet, trainSet) || !load(kTestSet, testSet) || trainSet.size() <= kPoolSize)
    {
        return 1;
    }
    std::FILE* results = std::fopen(kResultsCsv, "w");
    std::FILE* summary = std::fopen(kSummaryCsv, "w");
    std::FILE* memory = std::fopen(kMemoryCsv, "w");
    if (results == nullptr || summary == nullptr || memory == nullptr)
    {
        std::fprintf(stderr, "cannot write the CSVs\n");
        return 1;
    }
    std::fprintf(results, "scenario,method,shots,seed,rate,shifted_accuracy,original_accuracy,"
                          "fixed_shifted_accuracy,fixed_original_accuracy\n");
    std::fprintf(summary, "scenario,method,shots,rate,shifted_mean,shifted_sd,original_mean,original_sd,"
                          "fixed_shifted_mean,fixed_shifted_sd,fixed_original_mean,fixed_original_sd\n");
    std::fprintf(memory, "method,trainable_bytes,delta_bytes,fixed_delta_bytes,arena_bytes\n");

    static Method_head::Params shipped;
    Method_head::init(shipped);
    const double originalBefore = accuracy<Method_head>(shipped, testSet, 0, testSet.size(), -1);
    std::printf("%zu test digits; shipped model: original %.4f", testSet.size(), originalBefore);
    for (int scenario = 0; scenario < kScenarios; ++scenario)
    {
        const double before = accuracy<Method_head>(shipped, testSet, 0, testSet.size(), scenario);
        std::printf(", %s %.4f", kScenarioNames[scenario], before);
        for (int shots : kShots)
        {
            std::fprintf(summary, "%s,none,%d,0,%.6f,0,%.6f,0,%.6f,0,%.6f,0\n", kScenarioNames[scenario], shots, before,
                         originalBefore, before, originalBefore);
        }
    }
    std::printf("\n");

    run<Method_head, Method_head_q>(results, summary, memory);
    run<Method_bias, Method_bias_q>(results, summary, memory);
    run<Method_bias_head, Method_bias_head_q>(results, summary, memory);
    run<Method_sparse, Method_sparse_q>(results, summary, memory);
    run<Method_last_two, Method_last_two_q>(results, summary, memory);
    run<Method_all_bias_head, Method_all_bias_head_q>(results, summary, memory);

    std::fclose(results);
    std::fclose(summary);
    std::fclose(memory);
    return 0;
}
