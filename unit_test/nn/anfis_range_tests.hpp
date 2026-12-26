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

// Included by nn_unit_test.cpp. ANFIS in fixed point over the whole range of its format: the Gaussian
// membership function for any sigma, and sums over the rules that do not fit
// the format although the output does.

namespace anfis_range_tests
{
    template<typename QType>
    QType fromRaw(const long long raw)
    {
        QType value;
        value.setValue(static_cast<typename QType::FullWidthValueType>(raw));

        return value;
    }

    template<typename QType>
    double one()
    {
        return static_cast<double>(1ULL << QType::NumberOfFractionalBits);
    }

    template<typename QType>
    QType fromReal(const double value)
    {
        const double raw = floor((value * one<QType>()) + 0.5);
        const double largest = static_cast<double>(QType::QFormatMaxValue());

        return fromRaw<QType>(static_cast<long long>((raw > largest) ? largest : raw));
    }

    template<typename QType>
    double toReal(const QType& value)
    {
        return static_cast<double>(value.getValue()) / one<QType>();
    }

    // The largest difference from the exact grade, over sigmas from one step
    // to the format's largest value and centers and inputs in all of it.
    template<typename QType>
    double worstGaussianError()
    {
        const double smallestInput = static_cast<double>(QType::QFormatMinValue()) / one<QType>();
        const double largest = static_cast<double>(QType::QFormatMaxValue()) / one<QType>();
        double worst = 0.0;

        for (double sigma = 1.0 / one<QType>(); sigma <= largest; sigma *= 1.23)
        {
            const double s = toReal(fromReal<QType>(sigma));

            for (int ic = 0; ic <= 8; ++ic)
            {
                const QType center = fromReal<QType>(smallestInput + ((largest - smallestInput) * ic / 8.0));
                const QType parameters[3] = {center, fromReal<QType>(sigma), fromReal<QType>(1.0 / s)};

                for (int ix = -45; ix <= 45; ++ix)
                {
                    const double wanted = toReal(center) + (s * ix / 9.0);
                    if ((wanted < smallestInput) || (wanted > largest))
                    {
                        continue;
                    }

                    const QType x = fromReal<QType>(wanted);
                    const double z = fabs(toReal(x) - toReal(center)) / s;
                    const double exact = (z < 4.0) ? exp(-0.5 * z * z) : 0.0;
                    const double error = fabs(toReal(tinymind::GaussianMembershipFunction<QType>::evaluate(parameters, x)) - exact);

                    worst = (error > worst) ? error : worst;
                }
            }
        }

        return worst;
    }

    // Two rules, each with a bell of width 2, that both answer the same.
    template<typename QType>
    double twoRulesThatAgree(const double answer)
    {
        typedef tinymind::GeneralizedBellMembershipFunction<QType> MfType;
        const QType premise[] = {fromReal<QType>(2.0), fromReal<QType>(0.0), fromReal<QType>(2.0), fromReal<QType>(0.5)};
        const uint8_t rules[] = {0, 1};
        const QType consequent[] = {fromReal<QType>(answer), fromReal<QType>(answer)};
        const QType input[] = {fromReal<QType>(0.25)};
        QType output[1];

        tinymind::Anfis<QType, 1, 2, 2, MfType, false> anfis(premise, rules, consequent);
        anfis.forward(input, output);

        return toReal(output[0]);
    }
}

BOOST_AUTO_TEST_CASE(test_case_anfis_gaussian_every_sigma)
{
    // What is left is the rounding of a reciprocal of few bits.
    BOOST_TEST((anfis_range_tests::worstGaussianError<tinymind::QValue<8, 8, true> >()) < 0.04);
    BOOST_TEST((anfis_range_tests::worstGaussianError<tinymind::QValue<8, 8, true, tinymind::RoundUpPolicy, tinymind::MinMaxSaturatePolicy> >()) < 0.04);
    BOOST_TEST((anfis_range_tests::worstGaussianError<tinymind::QValue<16, 16, true, tinymind::RoundUpPolicy> >()) < 0.04);

    // Q4.12 has neither the reciprocal of 0.125, 8, nor the square of 3.
    BOOST_TEST((anfis_range_tests::worstGaussianError<tinymind::QValue<4, 12, true> >()) < 0.04);

    // A sigma of 40 in Q8.8, whose 4 * sigma does not fit, was always 0.
    typedef tinymind::QValue<8, 8, true> ValueType;
    const ValueType wide[3] = {ValueType(0, 0), ValueType(40, 0), ValueType(0, 6)};
    BOOST_TEST(tinymind::GaussianMembershipFunction<ValueType>::evaluate(wide, ValueType(0, 0)).getValue() == 256);
    BOOST_TEST(fabs(anfis_range_tests::toReal(tinymind::GaussianMembershipFunction<ValueType>::evaluate(wide, ValueType(40, 0))) - exp(-0.5)) < 0.01);

    // A reciprocal that is not that of sigma cannot leave the format either:
    // at one sigma from the center, 100 for 1 is as far out as the table goes.
    const ValueType wrong[3] = {ValueType(0, 0), ValueType(1, 0), ValueType(100, 0)};
    BOOST_TEST(tinymind::GaussianMembershipFunction<ValueType>::evaluate(wrong, ValueType(2, 0)).getValue() <= 1);

    // No width: 0 everywhere, the center included.
    const ValueType none[3] = {ValueType(0, 0), ValueType(0, 0), ValueType(1, 0)};
    const ValueType negative[3] = {ValueType(0, 0), ValueType(-3, 0), ValueType(1, 0)};
    BOOST_TEST(tinymind::GaussianMembershipFunction<ValueType>::evaluate(none, ValueType(0, 0)).getValue() == 0);
    BOOST_TEST(tinymind::GaussianMembershipFunction<ValueType>::evaluate(negative, ValueType(1, 0)).getValue() == 0);
}

BOOST_AUTO_TEST_CASE(test_case_anfis_rule_sums_beyond_the_format)
{
    using namespace anfis_range_tests;
    typedef tinymind::QValue<8, 8, true> ValueType;
    typedef tinymind::QValue<8, 8, true, tinymind::TruncatePolicy, tinymind::MinMaxSaturatePolicy> SaturatingType;
    typedef tinymind::QValue<16, 16, true, tinymind::RoundUpPolicy> WideType;

    // The weighted sum is close to 200, which Q8.8 does not have. It wrapped
    // to an output of -30.
    BOOST_TEST(fabs(twoRulesThatAgree<ValueType>(100.0) - 100.0) < 0.5);
    BOOST_TEST(fabs(twoRulesThatAgree<ValueType>(-100.0) + 100.0) < 0.5);
    BOOST_TEST(fabs(twoRulesThatAgree<SaturatingType>(100.0) - 100.0) < 0.5);
    BOOST_TEST(fabs(twoRulesThatAgree<WideType>(30000.0) - 30000.0) < 0.5);
    BOOST_TEST(fabs(twoRulesThatAgree<ValueType>(127.996) - 127.996) < 0.5);

    // 300 rules at full strength: the total does not fit either, and is
    // reported as the format's largest value.
    typedef tinymind::GeneralizedBellMembershipFunction<ValueType> MfType;
    static const size_t NumberOfRules = 300;
    static uint8_t rules[NumberOfRules];
    static ValueType consequent[NumberOfRules];
    const ValueType premise[] = {ValueType(2, 0), ValueType(0, 0)};
    const ValueType input[] = {ValueType(0, 0)};
    ValueType output[1];

    for (size_t rule = 0; rule < NumberOfRules; ++rule)
    {
        rules[rule] = 0;
        consequent[rule] = ValueType((rule & 1) ? 90 : 120, 0);
    }

    static tinymind::Anfis<ValueType, 1, 1, NumberOfRules, MfType, false> anfis(premise, rules, consequent);
    anfis.forward(input, output);
    BOOST_TEST(toReal(output[0]) == 105.0);
    BOOST_TEST(anfis.getTotalFiringStrength().getValue() == ValueType::QFormatMaxValue());
    BOOST_TEST(anfis.getNormalizedFiringStrength(0).getValue() == 0); // 1/300

    // A first-order answer beyond the format stops at its end: 2 * 100.
    const uint8_t one[] = {0};
    const ValueType linear[] = {ValueType(2, 0), ValueType(0, 0)};
    const ValueType everywhere[] = {ValueType(127, 0), ValueType(100, 0)};
    const ValueType far[] = {ValueType(100, 0)};
    tinymind::Anfis<ValueType, 1, 1, 1, MfType, true> firstOrder(everywhere, one, linear);
    firstOrder.forward(far, output);
    BOOST_TEST(output[0].getValue() == ValueType::QFormatMaxValue()); // -56.0
}

BOOST_AUTO_TEST_CASE(test_case_limited_dot_divided_by)
{
    using namespace anfis_range_tests;
    typedef tinymind::QValue<16, 16, true> WideType;
    typedef tinymind::QValue<8, 8, false> UnsignedType;

    // Sums too large to be scaled up by 2^16 in 64 bits: a mean of -30000
    // with weights of 32000.
    typedef tinymind::detail::LimitedDot<WideType, 40> WideDot;
    WideDot sum(fromReal<WideType>(0.0));
    WideDot weights(fromReal<WideType>(0.0));
    for (int i = 0; i < 40; ++i)
    {
        sum.add(fromReal<WideType>(32000.0), fromReal<WideType>(-30000.0));
        weights.add(fromReal<WideType>(32000.0));
    }
    BOOST_TEST(fabs(toReal(sum.dividedBy(weights)) + 30000.0) < 0.01);
    BOOST_TEST(!sum.isZero());

    // A quotient beyond the format is limited to it, also for a divisor that
    // the halving takes to 0.
    WideDot small(fromRaw<WideType>(1));
    BOOST_TEST(sum.dividedBy(small).getValue() == WideType::QFormatMinValue());

    typedef tinymind::detail::LimitedDot<UnsignedType, 4> UnsignedDot;
    UnsignedDot unsignedSum(fromReal<UnsignedType>(0.0));
    UnsignedDot unsignedWeights(fromReal<UnsignedType>(0.0));
    BOOST_TEST(unsignedSum.isZero());
    for (int i = 0; i < 4; ++i)
    {
        unsignedSum.add(fromReal<UnsignedType>(200.0), fromReal<UnsignedType>(250.0));
        unsignedWeights.add(fromReal<UnsignedType>(200.0));
    }
    BOOST_TEST(toReal(unsignedSum.dividedBy(unsignedWeights)) == 250.0);
}
