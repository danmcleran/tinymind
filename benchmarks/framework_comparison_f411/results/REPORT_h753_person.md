## TFLite Micro person detection model (MobileNet v1, 96x96x1 -> 2), 4 random int8 inputs

| Framework | O2 cycles | O3 cycles | O3 us @400MHz | flash O2 / O3 (B) | RAM (B) | int8 bit-exact |
|---|---:|---:|---:|---:|---:|---|
| tinymind int8, default arena plan (scalar) | 18,341,211 | 16,895,560 | 42,239 | 290,224 / 290,928 | 65,684 | yes |
| tinymind int8, default arena plan (+SMLAD) | 14,956,426 | 13,869,474 | 34,674 | 285,832 / 291,796 | 65,664 | yes |
| tinymind int8, overlap=all (scalar) | 18,276,894 | 17,145,722 | 42,864 | 290,404 / 291,052 | 56,468 | yes |
| tinymind int8, overlap=all (+SMLAD) | 14,791,374 | 13,744,576 | 34,361 | 285,832 / 290,896 | 56,448 | yes |
| tinymind int8, row-streamed (scalar) | 18,580,435 | 17,986,604 | 44,967 | 300,148 / 316,732 | 28,080 | yes |
| tinymind int8, row-streamed (+SMLAD) | 15,185,482 | 15,009,238 | 37,523 | 295,568 / 311,144 | 28,000 | yes |
| TFLM int8 (CMSIS-NN) | 15,949,914 | 16,486,785 | 41,217 | 369,704 / 376,604 | 83,924 | yes |
| TFLM int8 (reference) | 87,933,769 | 92,177,708 | 230,444 | 335,232 / 340,788 | 83,332 | yes |

### Per-layer cycles (person, each layer timed separately)

| Layer | tinymind +SMLAD O2 | tinymind +SMLAD O3 | tinymind row-streamed +SMLAD O2 | tinymind row-streamed +SMLAD O3 | TFLM CMSIS-NN O2 | TFLM CMSIS-NN O3 |
|---|---:|---:|---:|---:|---:|---:|
| dwconv0 / DEPTHWISE_CONV_2D | 602,779 | 564,296 | 8,401,514 | 7,625,038 | 1,274,508 | 1,256,242 |
| dwconv1 / DEPTHWISE_CONV_2D | 738,608 | 693,058 | 11 | 13 | 1,054,638 | 1,156,886 |
| conv2 / CONV_2D | 867,357 | 959,546 | 39 | 13 | 1,393,592 | 1,397,661 |
| dwconv3 / DEPTHWISE_CONV_2D | 542,513 | 349,550 | 12 | 15 | 509,061 | 556,310 |
| conv4 / CONV_2D | 638,177 | 638,175 | 11 | 13 | 757,116 | 773,240 |
| dwconv5 / DEPTHWISE_CONV_2D | 737,234 | 776,758 | 12 | 13 | 987,146 | 1,075,568 |
| conv6 / CONV_2D | 1,048,497 | 1,089,604 | 12 | 13 | 1,053,684 | 1,073,964 |
| dwconv7 / DEPTHWISE_CONV_2D | 308,109 | 190,196 | 12 | 13 | 247,447 | 269,117 |
| conv8 / CONV_2D | 527,855 | 547,715 | 11 | 13 | 533,725 | 544,334 |
| dwconv9 / DEPTHWISE_CONV_2D | 466,082 | 372,946 | 11 | 13 | 478,495 | 519,060 |
| conv10 / CONV_2D | 809,551 | 834,437 | 12 | 13 | 812,368 | 827,450 |
| dwconv11 / DEPTHWISE_CONV_2D | 196,517 | 109,017 | 12 | 12 | 120,099 | 129,684 |
| conv12 / CONV_2D | 413,230 | 422,167 | 413,383 | 420,987 | 429,775 | 437,526 |
| dwconv13 / DEPTHWISE_CONV_2D | 279,544 | 218,516 | 279,389 | 220,247 | 227,309 | 244,769 |
| conv14 / CONV_2D | 730,169 | 737,192 | 730,301 | 737,166 | 729,144 | 741,340 |
| dwconv15 / DEPTHWISE_CONV_2D | 279,478 | 218,493 | 279,118 | 220,303 | 227,930 | 245,301 |
| conv16 / CONV_2D | 729,922 | 736,974 | 729,953 | 737,327 | 729,155 | 741,534 |
| dwconv17 / DEPTHWISE_CONV_2D | 279,474 | 220,273 | 279,120 | 218,480 | 227,890 | 245,254 |
| conv18 / CONV_2D | 729,907 | 737,070 | 729,924 | 737,144 | 729,118 | 741,361 |
| dwconv19 / DEPTHWISE_CONV_2D | 279,475 | 249,920 | 279,104 | 218,483 | 227,353 | 244,888 |
| conv20 / CONV_2D | 730,024 | 737,039 | 729,881 | 737,330 | 729,178 | 741,499 |
| dwconv21 / DEPTHWISE_CONV_2D | 279,491 | 249,395 | 279,144 | 220,337 | 227,870 | 245,230 |
| conv22 / CONV_2D | 729,947 | 737,031 | 729,915 | 755,433 | 729,091 | 741,314 |
| dwconv23 / DEPTHWISE_CONV_2D | 143,456 | 63,927 | 143,449 | 66,039 | 57,753 | 61,536 |
| conv24 / CONV_2D | 397,565 | 402,668 | 397,676 | 403,237 | 470,845 | 476,240 |
| dwconv25 / DEPTHWISE_CONV_2D | 225,191 | 116,257 | 223,953 | 116,138 | 104,317 | 110,492 |
| conv26 / CONV_2D | 728,233 | 737,251 | 728,968 | 737,131 | 867,171 | 876,596 |
| avgpool27 / AVERAGE_POOL_2D | 4,941 | 4,672 | 4,952 | 4,721 | 12,233 | 12,296 |
| conv28 / CONV_2D | 1,271 | 1,226 | 1,303 | 1,316 | 3,358 | 3,332 |
| softmax30 / SOFTMAX | 1,066 | 1,419 | 1,190 | 1,547 | 1,709 | 1,536 |

