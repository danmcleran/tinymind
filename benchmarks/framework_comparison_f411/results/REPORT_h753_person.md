## TFLite Micro person detection model (MobileNet v1, 96x96x1 -> 2), 4 random int8 inputs

| Framework | O2 cycles | O3 cycles | O3 us @400MHz | flash O2 / O3 (B) | RAM (B) | int8 bit-exact |
|---|---:|---:|---:|---:|---:|---|
| tinymind int8, default arena plan (scalar) | 18,318,532 | 16,678,296 | 41,696 | 291,660 / 292,288 | 65,512 | yes |
| tinymind int8, default arena plan (+SMLAD) | 14,964,590 | 13,710,880 | 34,277 | 287,448 / 293,316 | 65,512 | yes |
| tinymind int8, overlap=all (scalar) | 18,256,020 | 16,887,099 | 42,218 | 291,840 / 292,464 | 56,296 | yes |
| tinymind int8, overlap=all (+SMLAD) | 14,793,904 | 13,471,580 | 33,679 | 287,448 / 291,296 | 56,296 | yes |
| tinymind int8, row-streamed (scalar) | 18,332,713 | 17,598,152 | 43,995 | 300,740 / 319,616 | 27,912 | yes |
| tinymind int8, row-streamed (+SMLAD) | 15,181,635 | 14,841,214 | 37,103 | 296,424 / 314,268 | 27,848 | yes |
| TFLM int8 (CMSIS-NN) | 15,949,914 | 16,486,785 | 41,217 | 369,704 / 376,604 | 83,924 | yes |
| TFLM int8 (reference) | 87,933,769 | 92,177,708 | 230,444 | 335,232 / 340,788 | 83,332 | yes |

### Per-layer cycles (person, each layer timed separately)

| Layer | tinymind +SMLAD O2 | tinymind +SMLAD O3 | tinymind row-streamed +SMLAD O2 | tinymind row-streamed +SMLAD O3 | TFLM CMSIS-NN O2 | TFLM CMSIS-NN O3 |
|---|---:|---:|---:|---:|---:|---:|
| dwconv0 / DEPTHWISE_CONV_2D | 609,158 | 398,383 | 8,400,660 | 7,457,018 | 1,274,508 | 1,256,242 |
| dwconv1 / DEPTHWISE_CONV_2D | 738,959 | 693,028 | 12 | 12 | 1,054,638 | 1,156,886 |
| conv2 / CONV_2D | 867,309 | 1,051,603 | 13 | 12 | 1,393,592 | 1,397,661 |
| dwconv3 / DEPTHWISE_CONV_2D | 542,423 | 376,888 | 12 | 11 | 509,061 | 556,310 |
| conv4 / CONV_2D | 638,184 | 582,800 | 11 | 11 | 757,116 | 773,240 |
| dwconv5 / DEPTHWISE_CONV_2D | 737,371 | 643,083 | 11 | 11 | 987,146 | 1,075,568 |
| conv6 / CONV_2D | 1,048,487 | 1,094,234 | 12 | 12 | 1,053,684 | 1,073,964 |
| dwconv7 / DEPTHWISE_CONV_2D | 308,146 | 194,250 | 13 | 11 | 247,447 | 269,117 |
| conv8 / CONV_2D | 527,798 | 547,656 | 12 | 12 | 533,725 | 544,334 |
| dwconv9 / DEPTHWISE_CONV_2D | 465,171 | 414,218 | 12 | 12 | 478,495 | 519,060 |
| conv10 / CONV_2D | 809,620 | 834,156 | 11 | 12 | 812,368 | 827,450 |
| dwconv11 / DEPTHWISE_CONV_2D | 196,295 | 116,956 | 12 | 12 | 120,099 | 129,684 |
| conv12 / CONV_2D | 413,141 | 420,914 | 413,050 | 420,982 | 429,775 | 437,526 |
| dwconv13 / DEPTHWISE_CONV_2D | 279,676 | 247,717 | 279,399 | 218,421 | 227,309 | 244,769 |
| conv14 / CONV_2D | 730,093 | 737,015 | 731,538 | 737,540 | 729,144 | 741,340 |
| dwconv15 / DEPTHWISE_CONV_2D | 279,461 | 218,499 | 279,166 | 220,268 | 227,930 | 245,301 |
| conv16 / CONV_2D | 729,934 | 736,868 | 731,335 | 737,117 | 729,155 | 741,534 |
| dwconv17 / DEPTHWISE_CONV_2D | 279,142 | 218,497 | 279,086 | 220,289 | 227,890 | 245,254 |
| conv18 / CONV_2D | 729,873 | 736,965 | 731,313 | 755,343 | 729,118 | 741,361 |
| dwconv19 / DEPTHWISE_CONV_2D | 279,104 | 220,270 | 279,130 | 218,494 | 227,353 | 244,888 |
| conv20 / CONV_2D | 729,939 | 736,954 | 731,301 | 737,122 | 729,178 | 741,499 |
| dwconv21 / DEPTHWISE_CONV_2D | 279,150 | 250,626 | 279,060 | 220,309 | 227,870 | 245,230 |
| conv22 / CONV_2D | 729,879 | 736,893 | 731,319 | 737,291 | 729,091 | 741,314 |
| dwconv23 / DEPTHWISE_CONV_2D | 143,472 | 67,086 | 143,438 | 69,689 | 57,753 | 61,536 |
| conv24 / CONV_2D | 397,415 | 410,415 | 398,373 | 402,839 | 470,845 | 476,240 |
| dwconv25 / DEPTHWISE_CONV_2D | 224,242 | 116,169 | 224,506 | 116,075 | 104,317 | 110,492 |
| conv26 / CONV_2D | 728,001 | 736,575 | 730,798 | 736,987 | 867,171 | 876,596 |
| avgpool27 / AVERAGE_POOL_2D | 4,942 | 4,938 | 4,935 | 4,687 | 12,233 | 12,296 |
| conv28 / CONV_2D | 1,264 | 1,259 | 1,278 | 1,317 | 3,358 | 3,332 |
| softmax30 / SOFTMAX | 953 | 1,476 | 1,237 | 1,608 | 1,709 | 1,536 |

