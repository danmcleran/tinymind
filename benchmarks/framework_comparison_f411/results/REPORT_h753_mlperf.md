## MLPerf(R) Tiny reference keyword spotting model (DS-CNN, 49x10x1 -> 12), 8 random int8 inputs

| Framework | O2 cycles | O3 cycles | O3 us @400MHz | flash O2 / O3 (B) | RAM (B) | int8 bit-exact |
|---|---:|---:|---:|---:|---:|---|
| tinymind int8 (scalar) | 10,227,771 | 9,484,303 | 23,711 | 37,984 / 53,552 | 17,284 | yes |
| tinymind int8 (+SMLAD) | 5,367,677 | 4,567,546 | 11,419 | 40,644 / 54,356 | 17,300 | yes |
| TFLM int8 (CMSIS-NN) | 5,349,352 | 5,506,615 | 13,767 | 136,528 / 143,956 | 24,416 | yes |
| TFLM int8 (reference) | 39,061,586 | 37,921,750 | 94,804 | 93,160 / 99,372 | 23,844 | yes |

### Per-layer cycles (mlperf_kws, each layer timed separately)

| Layer | tinymind scalar O2 | tinymind scalar O3 | tinymind +SMLAD O2 | tinymind +SMLAD O3 | TFLM CMSIS-NN O2 | TFLM CMSIS-NN O3 |
|---|---:|---:|---:|---:|---:|---:|
| conv0 / CONV_2D | 1,238,746 | 1,252,420 | 666,070 | 659,158 | 833,705 | 810,184 |
| dw1 / DEPTHWISE_CONV_2D | 465,155 | 293,728 | 465,127 | 293,710 | 409,336 | 443,436 |
| pw2 / CONV_2D | 1,778,713 | 1,794,717 | 707,223 | 712,802 | 711,304 | 723,477 |
| dw3 / DEPTHWISE_CONV_2D | 465,051 | 293,686 | 464,996 | 294,544 | 409,119 | 442,845 |
| pw4 / CONV_2D | 1,778,598 | 1,794,471 | 707,236 | 712,571 | 711,174 | 723,324 |
| dw5 / DEPTHWISE_CONV_2D | 465,096 | 294,571 | 465,097 | 293,676 | 409,096 | 442,949 |
| pw6 / CONV_2D | 1,778,603 | 1,794,668 | 707,142 | 712,821 | 711,067 | 723,111 |
| dw7 / DEPTHWISE_CONV_2D | 465,086 | 294,518 | 465,072 | 294,523 | 409,069 | 442,863 |
| pw8 / CONV_2D | 1,778,589 | 1,794,426 | 707,268 | 712,597 | 711,028 | 723,212 |
| avgpool9 / AVERAGE_POOL_2D | 10,307 | 10,251 | 10,305 | 10,221 | 27,834 | 27,764 |
| fc10 / FULLY_CONNECTED | 3,047 | 3,163 | 1,712 | 1,584 | 2,763 | 2,697 |
| softmax11 / SOFTMAX | 2,753 | 2,604 | 2,748 | 2,692 | 4,246 | 4,311 |

## MLPerf(R) Tiny reference image classification model (ResNet-8, 32x32x3 -> 10), 8 random int8 inputs

| Framework | O2 cycles | O3 cycles | O3 us @400MHz | flash O2 / O3 (B) | RAM (B) | int8 bit-exact |
|---|---:|---:|---:|---:|---:|---|
| tinymind int8 (scalar) | 43,197,676 | 42,876,930 | 107,192 | 125,484 / 130,252 | 54,372 | yes |
| tinymind int8 (+SMLAD) | 17,370,602 | 17,140,261 | 42,851 | 103,392 / 117,160 | 54,440 | yes |
| TFLM int8 (CMSIS-NN) | 22,008,944 | 21,284,652 | 53,212 | 175,496 / 186,692 | 56,592 | yes |
| TFLM int8 (reference) | 90,743,518 | 109,333,156 | 273,333 | 142,688 / 152,780 | 55,412 | yes |

### Per-layer cycles (mlperf_ic, each layer timed separately)

| Layer | tinymind scalar O2 | tinymind scalar O3 | tinymind +SMLAD O2 | tinymind +SMLAD O3 | TFLM CMSIS-NN O2 | TFLM CMSIS-NN O3 |
|---|---:|---:|---:|---:|---:|---:|
| conv0 / CONV_2D | 1,702,587 | 1,715,390 | 1,224,484 | 1,035,978 | 1,734,404 | 1,737,387 |
| conv1 / CONV_2D | 8,183,384 | 8,141,498 | 3,073,807 | 3,133,016 | 4,009,931 | 3,872,752 |
| conv2 / CONV_2D | 8,182,724 | 8,140,416 | 3,073,622 | 3,132,424 | 4,009,822 | 3,859,864 |
| add3 / ADD | 399,621 | 278,633 | 399,604 | 278,607 | 808,399 | 799,788 |
| conv4 / CONV_2D | 4,124,992 | 4,076,621 | 1,611,519 | 1,593,508 | 1,839,408 | 1,764,160 |
| conv5 / CONV_2D | 7,798,431 | 7,778,134 | 2,885,995 | 2,873,815 | 3,313,734 | 3,164,995 |
| pw6 / CONV_2D | 530,337 | 514,065 | 277,110 | 285,653 | 376,063 | 384,117 |
| add7 / ADD | 199,989 | 153,699 | 199,884 | 153,689 | 404,737 | 400,568 |
| conv8 / CONV_2D | 3,941,249 | 3,919,688 | 1,450,055 | 1,475,299 | 1,652,424 | 1,581,339 |
| conv9 / CONV_2D | 7,688,401 | 7,676,629 | 2,760,259 | 2,825,557 | 3,353,247 | 3,233,303 |
| pw10 / CONV_2D | 521,273 | 516,345 | 241,845 | 253,681 | 298,494 | 303,805 |
| add11 / ADD | 103,172 | 73,804 | 103,170 | 69,729 | 203,084 | 200,780 |
| avgpool12 / AVERAGE_POOL_2D | 5,238 | 5,241 | 5,236 | 5,189 | 14,985 | 15,105 |
| fc13 / FULLY_CONNECTED | 2,629 | 2,682 | 1,667 | 1,702 | 2,286 | 2,289 |
| softmax14 / SOFTMAX | 2,973 | 2,692 | 3,019 | 3,075 | 4,140 | 3,999 |

## MLPerf(R) Tiny reference streaming wake word model (1D DS-CNN, 30 frames x 40 -> 3), 8 consecutive windows of random int8 frames; a step() row is one new 32 ms frame, the other rows one whole window

| Framework | O2 cycles | O3 cycles | O3 us @400MHz | flash O2 / O3 (B) | RAM (B) | int8 bit-exact |
|---|---:|---:|---:|---:|---:|---|
| tinymind int8 (scalar) | 2,879,254 | 2,861,075 | 7,153 | 69,960 / 72,512 | 8,092 | yes |
| tinymind int8 (+SMLAD) | 1,286,672 | 1,276,402 | 3,191 | 73,020 / 79,464 | 8,240 | yes |
| tinymind int8 step(), one frame (scalar) | 186,668 | 186,258 | 466 | 66,812 / 68,084 | 4,232 | yes |
| tinymind int8 step(), one frame (+SMLAD) | 109,594 | 105,810 | 265 | 65,616 / 72,236 | 4,304 | yes |
| TFLM int8 (CMSIS-NN) | 1,608,373 | 1,631,439 | 4,079 | 153,904 / 161,044 | 18,008 | yes |
| TFLM int8 (reference) | 6,826,904 | 8,344,464 | 20,861 | 111,112 / 116,972 | 16,308 | yes |

### Per-layer cycles (mlperf_sww, each layer timed separately)

| Layer | tinymind +SMLAD O2 | tinymind +SMLAD O3 | tinymind step() +SMLAD O2 | tinymind step() +SMLAD O3 | TFLM CMSIS-NN O2 | TFLM CMSIS-NN O3 |
|---|---:|---:|---:|---:|---:|---:|
| dwconv0 / DEPTHWISE_CONV_2D | 22,950 | 19,875 | 1,734 | 1,731 | 60,871 | 62,114 |
| conv1 / CONV_2D | 248,170 | 243,746 | 12,993 | 12,483 | 274,721 | 278,084 |
| dwconv2 / DEPTHWISE_CONV_2D | 80,958 | 80,593 | 6,179 | 6,398 | 194,167 | 196,789 |
| conv3 / CONV_2D | 491,823 | 489,443 | 31,027 | 30,282 | 505,594 | 513,856 |
| dwconv4 / DEPTHWISE_CONV_2D | 84,975 | 89,023 | 8,088 | 8,600 | 183,302 | 183,915 |
| conv5 / CONV_2D | 317,317 | 323,567 | 31,307 | 30,534 | 349,586 | 353,881 |
| dwconv6 / DEPTHWISE_CONV_2D | 10,098 | 10,617 | 10,113 | 10,655 | 17,771 | 17,856 |
| conv7 / CONV_2D | 7,681 | 7,538 | 7,709 | 7,670 | 22,163 | 21,865 |
| fc9 / FULLY_CONNECTED | 393 | 437 | 385 | 447 | 1,357 | 1,258 |
| softmax10 / SOFTMAX | 1,142 | 1,113 | 1,149 | 1,122 | 2,182 | 2,216 |

