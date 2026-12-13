## TFLite Micro person detection model (MobileNet v1, 96x96x1 -> 2), 4 random int8 inputs

| Framework | O2 cycles | O3 cycles | O3 us @400MHz | flash O2 / O3 (B) | RAM (B) | int8 bit-exact |
|---|---:|---:|---:|---:|---:|---|
| tinymind int8, default arena plan (scalar) | 19,865,364 | 18,770,127 | 46,925 | 292,472 / 298,792 | 65,684 | yes |
| tinymind int8, default arena plan (+SMLAD) | 14,850,946 | 14,343,310 | 35,858 | 285,900 / 293,816 | 65,664 | yes |
| tinymind int8, overlap=all (scalar) | 19,963,922 | 18,764,256 | 46,911 | 292,672 / 299,300 | 56,468 | yes |
| tinymind int8, overlap=all (+SMLAD) | 14,690,767 | 14,006,371 | 35,016 | 285,928 / 291,968 | 56,448 | yes |
| tinymind int8, row-streamed (scalar) | 20,061,822 | 19,981,279 | 49,953 | 302,748 / 332,624 | 28,080 | yes |
| tinymind int8, row-streamed (+SMLAD) | 15,108,100 | 15,215,951 | 38,040 | 296,016 / 313,368 | 28,040 | yes |
| TFLM int8 (CMSIS-NN) | 15,949,914 | 16,486,785 | 41,217 | 369,704 / 376,604 | 83,924 | yes |
| TFLM int8 (reference) | 87,933,769 | 92,177,708 | 230,444 | 335,232 / 340,788 | 83,332 | yes |

### Per-layer cycles (person, each layer timed separately)

| Layer | tinymind +SMLAD O2 | tinymind +SMLAD O3 | tinymind row-streamed +SMLAD O2 | tinymind row-streamed +SMLAD O3 | TFLM CMSIS-NN O2 | TFLM CMSIS-NN O3 |
|---|---:|---:|---:|---:|---:|---:|
| dwconv0 / DEPTHWISE_CONV_2D | 604,230 | 564,431 | 8,427,388 | 7,971,884 | 1,274,508 | 1,256,242 |
| dwconv1 / DEPTHWISE_CONV_2D | 738,570 | 815,792 | 12 | 11 | 1,054,638 | 1,156,886 |
| conv2 / CONV_2D | 867,352 | 848,970 | 13 | 34 | 1,393,592 | 1,397,661 |
| dwconv3 / DEPTHWISE_CONV_2D | 503,818 | 479,913 | 13 | 10 | 509,061 | 556,310 |
| conv4 / CONV_2D | 638,215 | 647,549 | 11 | 13 | 757,116 | 773,240 |
| dwconv5 / DEPTHWISE_CONV_2D | 737,446 | 643,085 | 12 | 11 | 987,146 | 1,075,568 |
| conv6 / CONV_2D | 1,048,531 | 1,089,534 | 13 | 13 | 1,053,684 | 1,073,964 |
| dwconv7 / DEPTHWISE_CONV_2D | 276,153 | 265,084 | 13 | 12 | 247,447 | 269,117 |
| conv8 / CONV_2D | 527,828 | 547,642 | 11 | 13 | 533,725 | 544,334 |
| dwconv9 / DEPTHWISE_CONV_2D | 470,690 | 372,953 | 22 | 21 | 478,495 | 519,060 |
| conv10 / CONV_2D | 809,572 | 834,076 | 12 | 12 | 812,368 | 827,450 |
| dwconv11 / DEPTHWISE_CONV_2D | 166,447 | 144,515 | 11 | 11 | 120,099 | 129,684 |
| conv12 / CONV_2D | 413,165 | 421,176 | 413,625 | 420,885 | 429,775 | 437,526 |
| dwconv13 / DEPTHWISE_CONV_2D | 278,226 | 218,545 | 277,918 | 220,341 | 227,309 | 244,769 |
| conv14 / CONV_2D | 731,553 | 737,104 | 730,237 | 736,933 | 729,144 | 741,340 |
| dwconv15 / DEPTHWISE_CONV_2D | 278,136 | 220,272 | 277,606 | 218,417 | 227,930 | 245,301 |
| conv16 / CONV_2D | 731,417 | 736,933 | 729,887 | 736,853 | 729,155 | 741,534 |
| dwconv17 / DEPTHWISE_CONV_2D | 278,094 | 246,786 | 277,606 | 220,305 | 227,890 | 245,254 |
| conv18 / CONV_2D | 731,291 | 736,874 | 729,987 | 736,922 | 729,118 | 741,361 |
| dwconv19 / DEPTHWISE_CONV_2D | 278,118 | 248,683 | 277,626 | 218,430 | 227,353 | 244,888 |
| conv20 / CONV_2D | 731,423 | 737,018 | 730,001 | 742,017 | 729,178 | 741,499 |
| dwconv21 / DEPTHWISE_CONV_2D | 278,136 | 218,442 | 277,604 | 220,277 | 227,870 | 245,230 |
| conv22 / CONV_2D | 731,319 | 736,828 | 729,965 | 736,926 | 729,091 | 741,314 |
| dwconv23 / DEPTHWISE_CONV_2D | 123,982 | 80,455 | 123,794 | 83,862 | 57,753 | 61,536 |
| conv24 / CONV_2D | 398,511 | 410,519 | 397,665 | 410,584 | 470,845 | 476,240 |
| dwconv25 / DEPTHWISE_CONV_2D | 224,874 | 116,105 | 223,899 | 116,165 | 104,317 | 110,492 |
| conv26 / CONV_2D | 729,270 | 737,351 | 729,882 | 736,938 | 867,171 | 876,596 |
| avgpool27 / AVERAGE_POOL_2D | 4,954 | 5,209 | 4,928 | 4,955 | 12,233 | 12,296 |
| conv28 / CONV_2D | 1,249 | 1,306 | 1,290 | 1,302 | 3,358 | 3,332 |
| softmax30 / SOFTMAX | 984 | 1,515 | 1,244 | 1,603 | 1,709 | 1,536 |

