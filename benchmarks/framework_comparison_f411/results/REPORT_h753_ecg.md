## Heartbeat classifier (80 samples x 2 and 5 spacing values -> 3), 60 test beats

| Framework | O2 cycles | O3 cycles | O3 us @400MHz | flash O2 / O3 (B) | RAM (B) | int8 bit-exact |
|---|---:|---:|---:|---:|---:|---|
| tinymind int8 (scalar) | 85,740 | 63,997 | 160 | 14,664 / 18,964 | 1,072 | yes |
| tinymind int8 (+SMLAD) | 63,405 | 53,962 | 135 | 14,012 / 18,888 | 1,024 | yes |
| TFLM int8 (CMSIS-NN) | 107,357 | 106,867 | 267 | 112,816 / 125,780 | 8,512 | yes |
| TFLM int8 (reference) | 342,028 | 322,480 | 806 | 70,056 / 81,740 | 7,476 | yes |

### Per-layer cycles (ecg, each layer timed separately)

| Layer | tinymind scalar O2 | tinymind scalar O3 | tinymind +SMLAD O2 | tinymind +SMLAD O3 | TFLM CMSIS-NN O2 | TFLM CMSIS-NN O3 |
|---|---:|---:|---:|---:|---:|---:|
| slice0 / STRIDED_SLICE | 104 | 105 | 102 | 100 | 1,387 | 1,423 |
| conv5 / CONV_2D | 55,002 | 39,279 | 36,014 | 32,675 | 39,557 | 38,867 |
| dwconv6 / DEPTHWISE_CONV_2D | 7,580 | 7,511 | 7,541 | 7,264 | 21,882 | 22,141 |
| conv7 / CONV_2D | 5,777 | 5,539 | 3,906 | 3,825 | 7,663 | 7,508 |
| dwconv8 / DEPTHWISE_CONV_2D | 3,883 | 3,595 | 3,853 | 3,549 | 9,486 | 9,395 |
| conv9 / CONV_2D | 3,237 | 3,241 | 2,287 | 1,981 | 4,377 | 4,252 |
| dwconv10 / DEPTHWISE_CONV_2D | 2,611 | 2,208 | 2,618 | 2,036 | 5,256 | 5,369 |
| conv11 / CONV_2D | 2,072 | 2,041 | 1,378 | 1,461 | 3,063 | 2,971 |
| dwconv12 / DEPTHWISE_CONV_2D | 471 | 456 | 454 | 506 | 1,952 | 2,036 |
| slice17 / STRIDED_SLICE | 16 | 18 | 16 | 18 | 1,488 | 1,503 |
| fc18 / FULLY_CONNECTED | 512 | 480 | 433 | 424 | 1,531 | 1,469 |
| fc19 / FULLY_CONNECTED | 945 | 975 | 734 | 714 | 1,657 | 1,476 |
| concat20 / CONCATENATION | 32 | 19 | 21 | 20 | 1,055 | 1,071 |
| fc21 / FULLY_CONNECTED | 586 | 558 | 362 | 355 | 1,191 | 1,163 |
| softmax22 / SOFTMAX | 1,097 | 1,110 | 1,075 | 1,022 | 2,091 | 2,095 |

