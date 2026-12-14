## MLPerf(R) Tiny reference keyword spotting model (DS-CNN, 49x10x1 -> 12), 8 random int8 inputs

| Framework | O2 cycles | O3 cycles | O3 us @400MHz | flash O2 / O3 (B) | RAM (B) | int8 bit-exact |
|---|---:|---:|---:|---:|---:|---|
| tinymind int8 (scalar) | 7,235,969 | 6,454,845 | 16,137 | 40,720 / 53,748 | 17,252 | yes |
| tinymind int8 (+SMLAD) | 5,370,316 | 4,567,546 | 11,419 | 40,644 / 54,356 | 17,300 | yes |
| TFLM int8 (CMSIS-NN) | 5,349,524 | 5,506,628 | 13,767 | 136,528 / 143,956 | 24,416 | yes |
| TFLM int8 (reference) | 39,267,017 | 37,921,766 | 94,804 | 93,160 / 99,372 | 23,844 | yes |

### Per-layer cycles (mlperf_kws, each layer timed separately)

| Layer | tinymind scalar O2 | tinymind scalar O3 | tinymind +SMLAD O2 | tinymind +SMLAD O3 | TFLM CMSIS-NN O2 | TFLM CMSIS-NN O3 |
|---|---:|---:|---:|---:|---:|---:|
| conv0 / CONV_2D | 1,238,812 | 1,252,486 | 666,070 | 659,100 | 833,607 | 810,238 |
| dw1 / DEPTHWISE_CONV_2D | 465,047 | 293,756 | 465,127 | 294,588 | 409,301 | 443,433 |
| pw2 / CONV_2D | 1,031,045 | 1,031,173 | 707,223 | 712,941 | 711,324 | 723,531 |
| dw3 / DEPTHWISE_CONV_2D | 465,065 | 294,525 | 464,996 | 293,696 | 409,217 | 442,876 |
| pw4 / CONV_2D | 1,031,015 | 1,031,128 | 707,236 | 712,883 | 711,151 | 723,050 |
| dw5 / DEPTHWISE_CONV_2D | 465,090 | 293,781 | 465,097 | 293,639 | 409,091 | 442,845 |
| pw6 / CONV_2D | 1,030,874 | 1,030,973 | 707,142 | 712,564 | 711,097 | 723,316 |
| dw7 / DEPTHWISE_CONV_2D | 464,991 | 294,567 | 465,072 | 294,575 | 409,189 | 442,881 |
| pw8 / CONV_2D | 1,030,878 | 1,030,971 | 707,268 | 712,467 | 711,004 | 723,136 |
| avgpool9 / AVERAGE_POOL_2D | 10,301 | 10,252 | 10,305 | 10,222 | 27,823 | 27,772 |
| fc10 / FULLY_CONNECTED | 2,489 | 2,427 | 1,712 | 1,532 | 2,707 | 2,657 |
| softmax11 / SOFTMAX | 2,781 | 2,747 | 2,748 | 2,754 | 4,222 | 4,471 |

## MLPerf(R) Tiny reference image classification model (ResNet-8, 32x32x3 -> 10), 8 random int8 inputs

| Framework | O2 cycles | O3 cycles | O3 us @400MHz | flash O2 / O3 (B) | RAM (B) | int8 bit-exact |
|---|---:|---:|---:|---:|---:|---|
| tinymind int8 (scalar) | 27,379,683 | 26,941,647 | 67,354 | 106,712 / 112,052 | 54,388 | yes |
| tinymind int8 (+SMLAD) | 17,370,616 | 17,140,872 | 42,852 | 103,392 / 117,160 | 54,440 | yes |
| TFLM int8 (CMSIS-NN) | 22,009,230 | 21,285,012 | 53,213 | 175,496 / 186,692 | 56,592 | yes |
| TFLM int8 (reference) | 90,743,518 | 109,333,156 | 273,333 | 142,688 / 152,780 | 55,412 | yes |

### Per-layer cycles (mlperf_ic, each layer timed separately)

| Layer | tinymind scalar O2 | tinymind scalar O3 | tinymind +SMLAD O2 | tinymind +SMLAD O3 | TFLM CMSIS-NN O2 | TFLM CMSIS-NN O3 |
|---|---:|---:|---:|---:|---:|---:|
| conv0 / CONV_2D | 1,702,432 | 1,715,366 | 1,224,484 | 1,036,003 | 1,734,398 | 1,737,387 |
| conv1 / CONV_2D | 4,950,103 | 4,882,540 | 3,073,807 | 3,133,016 | 4,009,824 | 3,872,752 |
| conv2 / CONV_2D | 4,949,767 | 4,881,899 | 3,073,622 | 3,132,424 | 4,009,817 | 3,859,864 |
| add3 / ADD | 399,624 | 278,636 | 399,604 | 278,607 | 808,417 | 799,788 |
| conv4 / CONV_2D | 2,504,671 | 2,474,565 | 1,611,519 | 1,593,632 | 1,839,434 | 1,764,160 |
| conv5 / CONV_2D | 4,707,434 | 4,668,553 | 2,885,995 | 2,874,095 | 3,314,613 | 3,164,995 |
| pw6 / CONV_2D | 494,055 | 478,591 | 277,110 | 285,651 | 376,094 | 384,117 |
| add7 / ADD | 199,916 | 153,731 | 199,884 | 153,686 | 404,746 | 400,568 |
| conv8 / CONV_2D | 2,400,948 | 2,379,518 | 1,450,055 | 1,476,063 | 1,652,360 | 1,581,339 |
| conv9 / CONV_2D | 4,672,169 | 4,651,463 | 2,760,259 | 2,829,731 | 3,353,153 | 3,233,303 |
| pw10 / CONV_2D | 521,209 | 516,647 | 241,845 | 253,692 | 298,520 | 303,805 |
| add11 / ADD | 103,128 | 73,810 | 103,170 | 69,729 | 203,035 | 200,780 |
| avgpool12 / AVERAGE_POOL_2D | 5,233 | 5,239 | 5,236 | 5,178 | 15,001 | 15,105 |
| fc13 / FULLY_CONNECTED | 2,402 | 2,365 | 1,667 | 1,689 | 2,310 | 2,289 |
| softmax14 / SOFTMAX | 2,947 | 2,779 | 3,019 | 3,023 | 4,127 | 3,999 |

## MLPerf(R) Tiny reference streaming wake word model (1D DS-CNN, 30 frames x 40 -> 3), 8 consecutive windows of random int8 frames; a step() row is one new 32 ms frame, the other rows one whole window

| Framework | O2 cycles | O3 cycles | O3 us @400MHz | flash O2 / O3 (B) | RAM (B) | int8 bit-exact |
|---|---:|---:|---:|---:|---:|---|
| tinymind int8 (scalar) | 1,602,773 | 1,613,956 | 4,035 | 74,116 / 80,252 | 8,172 | yes |
| tinymind int8 (+SMLAD) | 1,286,672 | 1,280,122 | 3,200 | 73,020 / 79,464 | 8,240 | yes |
| tinymind int8 step(), one frame (scalar) | 151,066 | 147,976 | 370 | 66,836 / 72,536 | 4,276 | yes |
| tinymind int8 step(), one frame (+SMLAD) | 109,594 | 105,810 | 265 | 65,616 / 72,236 | 4,304 | yes |
| TFLM int8 (CMSIS-NN) | 1,608,373 | 1,631,439 | 4,079 | 153,904 / 161,044 | 18,008 | yes |
| TFLM int8 (reference) | 6,826,690 | 8,342,160 | 20,855 | 111,112 / 116,972 | 16,308 | yes |

### Per-layer cycles (mlperf_sww, each layer timed separately)

| Layer | tinymind +SMLAD O2 | tinymind +SMLAD O3 | tinymind step() +SMLAD O2 | tinymind step() +SMLAD O3 | TFLM CMSIS-NN O2 | TFLM CMSIS-NN O3 |
|---|---:|---:|---:|---:|---:|---:|
| dwconv0 / DEPTHWISE_CONV_2D | 22,950 | 19,875 | 1,734 | 1,731 | 60,869 | 62,040 |
| conv1 / CONV_2D | 248,170 | 243,746 | 12,993 | 12,483 | 274,660 | 278,082 |
| dwconv2 / DEPTHWISE_CONV_2D | 80,958 | 80,593 | 6,179 | 6,398 | 192,996 | 196,736 |
| conv3 / CONV_2D | 491,823 | 489,443 | 31,027 | 30,282 | 505,554 | 513,815 |
| dwconv4 / DEPTHWISE_CONV_2D | 84,975 | 89,023 | 8,088 | 8,600 | 181,730 | 184,052 |
| conv5 / CONV_2D | 317,281 | 323,567 | 31,307 | 30,534 | 349,692 | 353,851 |
| dwconv6 / DEPTHWISE_CONV_2D | 10,100 | 10,617 | 10,113 | 10,655 | 17,767 | 17,876 |
| conv7 / CONV_2D | 7,681 | 7,538 | 7,709 | 7,670 | 22,044 | 21,910 |
| fc9 / FULLY_CONNECTED | 393 | 437 | 385 | 447 | 1,360 | 1,378 |
| softmax10 / SOFTMAX | 1,156 | 1,117 | 1,149 | 1,122 | 2,102 | 2,205 |

