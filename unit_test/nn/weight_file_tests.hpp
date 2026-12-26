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
// format, files that are too short, and every layer of a KAN. Included by
// nn_unit_test.cpp inside its test suite.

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
        check<Manager, double, Q8_8, Net>(realIn, realOut);
        check<Manager, float, Q8_8, Net>(realIn, realOut);
    }
}

BOOST_AUTO_TEST_CASE(weight_file_values_are_limited_to_the_format)
{
    using namespace weight_file_test;
    typedef tinymind::ValueParser<Q8_8> Parser;
    BOOST_TEST(Parser::parseValue("32767") == 32767);
    BOOST_TEST(Parser::parseValue("32768") == 32767);
    BOOST_TEST(Parser::parseValue("-32768") == -32768);
    BOOST_TEST(Parser::parseValue("-32769") == -32768);
    BOOST_TEST(Parser::parseValue("") == 0);
    typedef tinymind::QValue<8, 8, false> UQ8_8;
    BOOST_TEST(tinymind::ValueParser<UQ8_8>::parseValue("65536") == 65535);
    BOOST_TEST(tinymind::ValueParser<UQ8_8>::parseValue("-1") == 0);
    typedef tinymind::QValue<32, 32, true> Q32_32;
    BOOST_TEST(tinymind::ValueParser<Q32_32>::parseValue("9223372036854775807") == INT64_MAX);
    BOOST_TEST(tinymind::ValueParser<Q32_32>::parseValue("-9223372036854775809") == INT64_MIN);
    typedef tinymind::QValue<8, 24, true> Q8_24;
    BOOST_TEST(tinymind::ValueParser<Q8_24>::parseValue("2147483648") == 2147483647);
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
