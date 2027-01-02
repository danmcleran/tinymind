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

// Text weight files that do not match the network: raw values outside the
// format, files that are too short or too long, lines that are not numbers,
// and every layer of a KAN. The same weights from an array in memory. Included
// by nn_unit_test.cpp inside its test suite.

namespace weight_file_test
{
    typedef tinymind::QValue<8, 8, true> Q8_8;

    template<typename V>
    struct Zero
    {
        static V generateRandomWeight()
        {
            return V(0);
        }
    };

    // tinymind's own policies, but for the weights: 0 to begin with.
    template<typename V, unsigned Outputs>
    struct KanFunctions : public tinymind::KanTransferFunctions<V, Zero<V>, Outputs>
    {
    };

    template<typename Source>
    void checkParser(char const* const text, const typename tinymind::ValueParser<Source>::ParsedValueType expected)
    {
        typename tinymind::ValueParser<Source>::ParsedValueType parsed;
        BOOST_TEST(tinymind::ValueParser<Source>::parse(text, parsed));
        BOOST_TEST(parsed == expected);
    }

    inline void write(char const* const path, const std::vector<std::string>& lines)
    {
        std::ofstream out(path);
        for (std::size_t i = 0; i < lines.size(); ++i)
        {
            out << lines[i] << "\n";
        }
    }

    // The network's weights as the text file holds them.
    template<typename Manager, typename Net>
    std::vector<std::string> stored(Net& net, char const* const path)
    {
        {
            std::ofstream out(path);
            Manager::storeNetworkWeights(net, out);
        }
        std::ifstream in(path);
        std::vector<std::string> lines;
        std::string line;
        while (std::getline(in, line))
        {
            lines.push_back(line);
        }
        return lines;
    }

    // `lines` (source values) must load as `expected`; one line fewer must be
    // reported, with the value that is missing 0.
    template<typename Manager, typename Source, typename Destination, typename Net>
    void check(const std::vector<std::string>& lines, std::vector<std::string> expected)
    {
        char const* const path = "output/weight_file_limits.txt";
        std::unique_ptr<Net> net(new Net);
        write(path, lines);
        {
            std::ifstream in(path);
            BOOST_TEST((Manager::template loadNetworkWeights<Source, Destination>(*net, in)));
        }
        BOOST_TEST(stored<Manager>(*net, path) == expected);

        write(path, std::vector<std::string>(lines.begin(), lines.end() - 1));
        {
            std::ifstream in(path);
            BOOST_TEST(!(Manager::template loadNetworkWeights<Source, Destination>(*net, in)));
        }
        expected.back() = "0";
        BOOST_TEST(stored<Manager>(*net, path) == expected);

        // One value more than the network has.
        std::vector<std::string> longer(lines);
        longer.push_back("1");
        write(path, longer);
        {
            std::ifstream in(path);
            BOOST_TEST(!(Manager::template loadNetworkWeights<Source, Destination>(*net, in)));
        }

        // Blank lines at the end and Windows line ends are not values.
        std::vector<std::string> windows;
        for (std::size_t i = 0; i < lines.size(); ++i)
        {
            windows.push_back(lines[i] + "\r");
        }
        windows.push_back("");
        windows.push_back(" \r");
        write(path, windows);
        {
            std::ifstream in(path);
            BOOST_TEST((Manager::template loadNetworkWeights<Source, Destination>(*net, in)));
        }

        // A line that is not a number, first and last.
        char const* const bad[5] = {"", "weight", "12 13", "12x", "nan"};
        for (std::size_t i = 0; i < 10; ++i)
        {
            std::vector<std::string> broken(lines);
            broken[(i < 5) ? 0 : (broken.size() - 1)] = bad[i % 5];
            write(path, broken);
            std::ifstream in(path);
            BOOST_TEST(!(Manager::template loadNetworkWeights<Source, Destination>(*net, in)));
        }

        std::ifstream missing("output/no_such_weight_file.txt");
        BOOST_TEST(!(Manager::template loadNetworkWeights<Source, Destination>(*net, missing)));
    }

    // Raw and real values, inside Q8.8 and past its ends.
    template<typename Manager, typename Net>
    void checkQ8_8()
    {
        std::unique_ptr<Net> net(new Net);
        const std::size_t count = stored<Manager>(*net, "output/weight_file_limits.txt").size();
        char const* const raw[6] = {"32767", "32768", "-32768", "-32769", "99999999999999999999", "-70000"};
        char const* const limited[6] = {"32767", "32767", "-32768", "-32768", "32767", "-32768"};
        std::vector<std::string> in, out, realIn, realOut;
        for (std::size_t i = 0; i < count; ++i)
        {
            in.push_back((i % 7 < 6) ? raw[i % 7] : std::to_string(i + 1));
            out.push_back((i % 7 < 6) ? limited[i % 7] : std::to_string(i + 1));
            realIn.push_back((i % 5 == 0) ? "200.25" : std::to_string(i) + ".5");
            realOut.push_back((i % 5 == 0) ? "32767" : std::to_string((i < 128) ? i * 256 + 128 : 32767));
        }
        check<Manager, Q8_8, Q8_8, Net>(in, out);

        // Real values in a file that is read as raw ones: each would be 0.
        write("output/weight_file_limits.txt", std::vector<std::string>(count, "0.5"));
        std::ifstream reals("output/weight_file_limits.txt");
        BOOST_TEST(!(Manager::template loadNetworkWeights<Q8_8, Q8_8>(*net, reals)));
        check<Manager, double, Q8_8, Net>(realIn, realOut);
        check<Manager, float, Q8_8, Net>(realIn, realOut);
    }
}

BOOST_AUTO_TEST_CASE(weight_file_values_are_limited_to_the_format)
{
    using namespace weight_file_test;
    checkParser<Q8_8>("32767", 32767);
    checkParser<Q8_8>("32768", 32767);
    checkParser<Q8_8>("-32768", -32768);
    checkParser<Q8_8>("-32769", -32768);
    checkParser<Q8_8>(" +7 \t\r", 7);
    typedef tinymind::QValue<8, 8, false> UQ8_8;
    checkParser<UQ8_8>("65536", 65535);
    checkParser<UQ8_8>("-1", 0);
    typedef tinymind::QValue<32, 32, true> Q32_32;
    checkParser<Q32_32>("9223372036854775807", INT64_MAX);
    checkParser<Q32_32>("-9223372036854775809", INT64_MIN);
    typedef tinymind::QValue<8, 24, true> Q8_24;
    checkParser<Q8_24>("2147483648", 2147483647);
    checkParser<double>("-1.5e2\r", -150.0);
    checkParser<float>("0.25", 0.25f);

    char const* const notRaw[6] = {"", " ", "0.5", "1e3", "-", "0x10"};
    char const* const notReal[8] = {"", "-", "1,5", "1.5 2.5", "nan", "inf", "-inf", "1e999"};
    for (std::size_t i = 0; i < 6; ++i)
    {
        int64_t raw = 1;
        BOOST_TEST(!tinymind::ValueParser<Q8_8>::parse(notRaw[i], raw));
        BOOST_TEST(raw == 0);
    }
    for (std::size_t i = 0; i < 8; ++i)
    {
        double real = 1.0;
        float single = 1.0f;
        BOOST_TEST(!tinymind::ValueParser<double>::parse(notReal[i], real));
        BOOST_TEST(!tinymind::ValueParser<float>::parse(notReal[i], single));
        BOOST_TEST(real == 0.0);
        BOOST_TEST(single == 0.0f);
    }
}

BOOST_AUTO_TEST_CASE(weight_file_too_short_is_reported)
{
    using namespace weight_file_test;
    typedef tinymind::FixedPointTransferFunctions<Q8_8, Zero<Q8_8>, tinymind::SigmoidActivationPolicy<Q8_8>,
                                                  tinymind::SigmoidActivationPolicy<Q8_8> > Functions;
    typedef tinymind::NeuralNetwork<Q8_8, 2, tinymind::HiddenLayers<3, 2>, 1, Functions, false> Perceptron;
    typedef tinymind::GruNeuralNetwork<Q8_8, 2, tinymind::HiddenLayers<3>, 1, Functions, false> Gru;
    checkQ8_8<tinymind::NetworkPropertiesFileManager<Perceptron>, Perceptron>();
    checkQ8_8<tinymind::RecurrentNetworkPropertiesFileManager<Gru>, Gru>();
}

BOOST_AUTO_TEST_CASE(weight_file_loads_every_kan_layer)
{
    using namespace weight_file_test;
    typedef tinymind::KolmogorovArnoldNetwork<Q8_8, 2, 1, 2, 1, KanFunctions<Q8_8, 1>, false, 1, 5, 1> OneLayer;
    typedef tinymind::KolmogorovArnoldNetwork<Q8_8, 2, 3, 2, 1, KanFunctions<Q8_8, 1>, false, 1, 5, 1> ThreeLayers;
    checkQ8_8<tinymind::KanNetworkPropertiesFileManager<OneLayer>, OneLayer>();
    checkQ8_8<tinymind::KanNetworkPropertiesFileManager<ThreeLayers>, ThreeLayers>();

    // Two layers of 2 x 2 connections and the input's 2 x 2, then 2 x 1.
    ThreeLayers net;
    BOOST_TEST(stored<tinymind::KanNetworkPropertiesFileManager<ThreeLayers> >(net, "output/weight_file_limits.txt").size() ==
               static_cast<std::size_t>((4 + 2 * 4 + 2) * (2 + 5 + 1)));
}

BOOST_AUTO_TEST_CASE(weight_file_keeps_every_digit_of_a_kan)
{
    using namespace weight_file_test;
    typedef tinymind::KolmogorovArnoldNetwork<double, 1, 2, 2, 1, KanFunctions<double, 1>, false, 1, 5, 1> Net;
    typedef tinymind::KanNetworkPropertiesFileManager<Net> Manager;
    char const* const path = "output/weight_file_limits.txt";
    Net a, b;
    const std::size_t count = stored<Manager>(a, path).size();
    std::vector<std::string> lines;
    for (std::size_t i = 0; i < count; ++i)
    {
        std::ostringstream line;
        line.precision(17);
        line << 1.0 / static_cast<double>(i + 3);
        lines.push_back(line.str());
    }
    write(path, lines);
    std::ifstream in(path);
    BOOST_TEST((Manager::loadNetworkWeights<double, double>(b, in)));
    BOOST_TEST(stored<Manager>(b, path) == lines);
}

namespace weight_file_test
{
    template<typename Element>
    Element arrayElement(const std::size_t i);

    template<>
    inline int32_t arrayElement<int32_t>(const std::size_t i)
    {
        return (0 == i) ? 40000 : ((1 == i) ? -40000 : static_cast<int32_t>(i * 37) - 500);
    }

    template<>
    inline int16_t arrayElement<int16_t>(const std::size_t i)
    {
        return static_cast<int16_t>(static_cast<int32_t>(i * 37) - 500);
    }

    template<>
    inline double arrayElement<double>(const std::size_t i)
    {
        return (0 == i) ? 200.0 : (static_cast<double>(i) * 0.25 - 3.0);
    }

    template<>
    inline float arrayElement<float>(const std::size_t i)
    {
        return static_cast<float>(arrayElement<double>(i));
    }

    template<>
    inline Q8_8 arrayElement<Q8_8>(const std::size_t i)
    {
        return Q8_8(static_cast<Q8_8::FullWidthValueType>(i * 3 + 1));
    }

    template<typename Element>
    std::string rawText(const Element value)
    {
        const int64_t raw = static_cast<int64_t>(value);
        return std::to_string((raw > 32767) ? 32767 : ((raw < -32768) ? -32768 : raw));
    }

    inline std::string rawText(const double value)
    {
        return rawText<int64_t>(static_cast<int64_t>(value * 256.0));
    }

    inline std::string rawText(const float value)
    {
        return rawText(static_cast<double>(value));
    }

    inline std::string rawText(const Q8_8& value)
    {
        return std::to_string(value.getValue());
    }

    // The array must give the network that a file with the same values gives.
    template<typename Manager, typename Net, typename Element>
    void checkArray()
    {
        const std::size_t count = Manager::NumberOfWeights;
        static Element weights[Manager::NumberOfWeights];
        std::vector<std::string> expected;
        for (std::size_t i = 0; i < count; ++i)
        {
            weights[i] = arrayElement<Element>(i);
            expected.push_back(rawText(weights[i]));
        }

        std::unique_ptr<Net> net(new Net);
        BOOST_TEST(stored<Manager>(*net, "output/weight_array.txt").size() == count);
        Manager::setNetworkWeights(*net, weights);
        BOOST_TEST(stored<Manager>(*net, "output/weight_array.txt") == expected);
    }

    template<typename Manager, typename Net>
    void checkArrays()
    {
        checkArray<Manager, Net, int32_t>();
        checkArray<Manager, Net, int16_t>();
        checkArray<Manager, Net, double>();
        checkArray<Manager, Net, float>();
        checkArray<Manager, Net, Q8_8>();
    }
}

BOOST_AUTO_TEST_CASE(weights_from_an_array)
{
    using namespace weight_file_test;
    typedef tinymind::FixedPointTransferFunctions<Q8_8, Zero<Q8_8>, tinymind::SigmoidActivationPolicy<Q8_8>,
                                                  tinymind::SigmoidActivationPolicy<Q8_8> > Functions;
    typedef tinymind::FixedPointTransferFunctions<Q8_8, Zero<Q8_8>, tinymind::SigmoidActivationPolicy<Q8_8>,
                                                  tinymind::SigmoidActivationPolicy<Q8_8>, 2> TwoOutputs;
    typedef tinymind::NeuralNetwork<Q8_8, 2, tinymind::HiddenLayers<3, 2>, 1, Functions, false> Perceptron;
    typedef tinymind::ElmanNeuralNetwork<Q8_8, 2, 3, 2, TwoOutputs, false> Elman;
    typedef tinymind::GruNeuralNetwork<Q8_8, 2, tinymind::HiddenLayers<4, 3>, 1, Functions, false> Gru;
    typedef tinymind::LstmNeuralNetwork<Q8_8, 3, tinymind::HiddenLayers<2>, 2, TwoOutputs, false> Lstm;
    typedef tinymind::KolmogorovArnoldNetwork<Q8_8, 2, 3, 2, 1, KanFunctions<Q8_8, 1>, false, 1, 5, 1> Kan;
    checkArrays<tinymind::NetworkPropertiesFileManager<Perceptron>, Perceptron>();
    checkArrays<tinymind::NetworkPropertiesFileManager<Gru>, Gru>();
    checkArrays<tinymind::RecurrentNetworkPropertiesFileManager<Elman>, Elman>();
    checkArrays<tinymind::RecurrentNetworkPropertiesFileManager<Gru>, Gru>();
    checkArrays<tinymind::RecurrentNetworkPropertiesFileManager<Lstm>, Lstm>();
    checkArrays<tinymind::KanNetworkPropertiesFileManager<Kan>, Kan>();
}
