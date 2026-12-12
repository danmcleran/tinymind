## TFLite Micro person detection model (MobileNet v1, 96x96x1 -> 2), 4 random int8 inputs

| Framework | O2 cycles | O3 cycles | O3 us @400MHz | flash O2 / O3 (B) | RAM (B) | int8 bit-exact |
|---|---:|---:|---:|---:|---:|---|
| tinymind int8, default arena plan (scalar) | 27,456,181 | 26,745,747 | 66,864 | 277,916 / 280,608 | 65,664 | yes |
| tinymind int8, default arena plan (+SMLAD) | 14,850,936 | 14,318,208 | 35,796 | 285,900 / 293,816 | 65,664 | yes |
| tinymind int8, overlap=all (scalar) | 27,527,365 | 26,845,236 | 67,113 | 277,864 / 280,748 | 56,448 | yes |
| tinymind int8, overlap=all (+SMLAD) | 14,690,669 | 14,006,499 | 35,016 | 285,928 / 291,968 | 56,448 | yes |
| tinymind int8, row-streamed (scalar) | 29,204,448 | 29,285,568 | 73,214 | 287,008 / 305,328 | 28,032 | yes |
| tinymind int8, row-streamed (+SMLAD) | 15,107,960 | 15,215,845 | 38,040 | 296,016 / 313,368 | 28,040 | yes |
| TFLM int8 (CMSIS-NN) | 15,949,954 | 16,486,785 | 41,217 | 369,704 / 376,604 | 83,924 | yes |
| TFLM int8 (reference) | 87,419,927 | 92,178,762 | 230,447 | 335,232 / 340,788 | 83,332 | yes |

### Per-layer cycles (person, each layer timed separately)

| Layer | tinymind +SMLAD O2 | tinymind +SMLAD O3 | tinymind row-streamed +SMLAD O2 | tinymind row-streamed +SMLAD O3 | TFLM CMSIS-NN O2 | TFLM CMSIS-NN O3 |
|---|---:|---:|---:|---:|---:|---:|
| dwconv0 / DEPTHWISE_CONV_2D | 604,239 | 564,391 | 8,427,798 | 7,972,464 | 1,274,531 | 1,256,242 |
| dwconv1 / DEPTHWISE_CONV_2D | 738,590 | 815,808 | 12 | 11 | 1,054,637 | 1,156,886 |
| conv2 / CONV_2D | 867,319 | 848,970 | 13 | 34 | 1,393,508 | 1,397,661 |
| dwconv3 / DEPTHWISE_CONV_2D | 503,862 | 479,981 | 13 | 11 | 509,140 | 556,310 |
| conv4 / CONV_2D | 638,207 | 647,549 | 11 | 13 | 757,186 | 773,240 |
| dwconv5 / DEPTHWISE_CONV_2D | 737,401 | 643,013 | 12 | 11 | 987,223 | 1,075,568 |
| conv6 / CONV_2D | 1,048,534 | 1,089,542 | 13 | 12 | 1,053,736 | 1,073,964 |
| dwconv7 / DEPTHWISE_CONV_2D | 276,112 | 265,097 | 12 | 11 | 247,485 | 269,117 |
| conv8 / CONV_2D | 527,838 | 547,581 | 10 | 12 | 533,698 | 544,334 |
| dwconv9 / DEPTHWISE_CONV_2D | 470,662 | 372,953 | 10 | 22 | 478,486 | 519,060 |
| conv10 / CONV_2D | 809,640 | 834,050 | 12 | 12 | 812,384 | 827,450 |
| dwconv11 / DEPTHWISE_CONV_2D | 166,434 | 144,511 | 11 | 11 | 120,092 | 129,684 |
| conv12 / CONV_2D | 413,223 | 421,226 | 413,189 | 420,895 | 429,814 | 437,526 |
| dwconv13 / DEPTHWISE_CONV_2D | 278,226 | 218,545 | 277,905 | 220,358 | 227,339 | 244,769 |
| conv14 / CONV_2D | 731,619 | 737,229 | 730,256 | 736,905 | 729,110 | 741,340 |
| dwconv15 / DEPTHWISE_CONV_2D | 278,142 | 220,272 | 277,632 | 218,431 | 227,918 | 245,301 |
| conv16 / CONV_2D | 731,416 | 736,933 | 729,937 | 736,839 | 729,153 | 741,534 |
| dwconv17 / DEPTHWISE_CONV_2D | 278,093 | 246,786 | 277,590 | 220,273 | 227,959 | 245,254 |
| conv18 / CONV_2D | 731,325 | 736,894 | 730,047 | 736,905 | 729,155 | 741,361 |
| dwconv19 / DEPTHWISE_CONV_2D | 278,122 | 248,669 | 277,590 | 218,516 | 227,301 | 244,888 |
| conv20 / CONV_2D | 731,417 | 736,950 | 729,987 | 736,901 | 729,276 | 741,499 |
| dwconv21 / DEPTHWISE_CONV_2D | 278,131 | 218,416 | 277,583 | 220,264 | 227,911 | 245,230 |
| conv22 / CONV_2D | 731,304 | 736,826 | 729,964 | 736,984 | 729,097 | 741,314 |
| dwconv23 / DEPTHWISE_CONV_2D | 124,010 | 80,455 | 123,796 | 83,847 | 57,670 | 61,536 |
| conv24 / CONV_2D | 398,497 | 410,543 | 397,699 | 410,587 | 470,908 | 476,240 |
| dwconv25 / DEPTHWISE_CONV_2D | 224,888 | 116,123 | 223,941 | 116,176 | 104,266 | 110,492 |
| conv26 / CONV_2D | 729,130 | 737,397 | 729,139 | 736,913 | 867,150 | 876,596 |
| avgpool27 / AVERAGE_POOL_2D | 4,954 | 5,209 | 4,928 | 4,955 | 12,234 | 12,296 |
| conv28 / CONV_2D | 1,291 | 1,306 | 1,290 | 1,302 | 3,363 | 3,332 |
| softmax30 / SOFTMAX | 1,035 | 1,395 | 1,203 | 1,561 | 1,663 | 1,536 |

