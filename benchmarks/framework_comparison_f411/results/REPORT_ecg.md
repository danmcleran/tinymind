## Heartbeat classifier (80 samples x 2 and 5 spacing values -> 3), 60 test beats

| Framework | O2 cycles | O3 cycles | O3 us @100MHz | flash O2 / O3 (B) | RAM (B) | int8 bit-exact |
|---|---:|---:|---:|---:|---:|---|
| tinymind int8 (scalar) | 141,782 | 110,107 | 1,101 | 15,016 / 18,628 | 1,076 | yes |
| tinymind int8 (+SMLAD) | 99,315 | 86,588 | 866 | 14,312 / 18,520 | 1,028 | yes |
| TFLM int8 (CMSIS-NN) | 163,442 | 165,777 | 1,658 | 115,376 / 130,784 | 8,528 | yes |
| TFLM int8 (reference) | 479,552 | 506,390 | 5,064 | 72,648 / 84,440 | 7,464 | yes |

### Per-layer cycles (ecg, each layer timed separately)

| Layer | tinymind scalar O2 | tinymind scalar O3 | tinymind +SMLAD O2 | tinymind +SMLAD O3 | TFLM CMSIS-NN O2 | TFLM CMSIS-NN O3 |
|---|---:|---:|---:|---:|---:|---:|
| slice0 / STRIDED_SLICE | 166 | 169 | 172 | 169 | 1,537 | 1,578 |
| conv5 / CONV_2D | 94,769 | 73,607 | 58,703 | 56,456 | 62,092 | 65,329 |
| dwconv6 / DEPTHWISE_CONV_2D | 12,852 | 8,733 | 12,857 | 8,829 | 35,622 | 35,009 |
| conv7 / CONV_2D | 8,640 | 8,315 | 6,355 | 6,275 | 12,019 | 12,132 |
| dwconv8 / DEPTHWISE_CONV_2D | 6,210 | 4,179 | 6,214 | 4,168 | 15,202 | 14,926 |
| conv9 / CONV_2D | 5,363 | 4,877 | 3,617 | 2,848 | 6,877 | 6,931 |
| dwconv10 / DEPTHWISE_CONV_2D | 4,363 | 2,735 | 4,370 | 2,760 | 8,148 | 7,994 |
| conv11 / CONV_2D | 3,446 | 2,663 | 2,291 | 2,056 | 4,513 | 4,547 |
| dwconv12 / DEPTHWISE_CONV_2D | 745 | 705 | 799 | 754 | 2,692 | 2,634 |
| slice17 / STRIDED_SLICE | 16 | 21 | 18 | 21 | 1,412 | 1,441 |
| fc18 / FULLY_CONNECTED | 738 | 711 | 639 | 625 | 1,718 | 1,666 |
| fc19 / FULLY_CONNECTED | 1,716 | 1,659 | 1,294 | 1,251 | 2,364 | 2,345 |
| concat20 / CONCATENATION | 26 | 30 | 29 | 30 | 1,111 | 1,022 |
| fc21 / FULLY_CONNECTED | 721 | 685 | 442 | 407 | 1,409 | 1,365 |
| softmax22 / SOFTMAX | 1,479 | 1,118 | 1,479 | 1,126 | 2,277 | 2,255 |

