## EEGNet (107 samples x 38 electrodes -> 4), published layer order, 20 test trials

| Framework | O2 cycles | O3 cycles | O3 us @100MHz | flash O2 / O3 (B) | RAM (B) | int8 bit-exact |
|---|---:|---:|---:|---:|---:|---|
| tinymind int8 (scalar) | 12,338,537 | 11,802,804 | 118,028 | 10,516 / 10,628 | 40,756 | yes |
| tinymind int8 (+SMLAD) | 8,898,951 | 8,348,152 | 83,482 | 10,208 / 10,944 | 40,856 | yes |
| TFLM int8 (CMSIS-NN) | 22,093,952 | 23,690,328 | 236,903 | 113,184 / 128,624 | 41,856 | yes |
| TFLM int8 (reference) | 115,361,715 | 124,686,694 | 1,246,867 | 69,848 / 81,640 | 41,048 | yes |

### Per-layer cycles (eeg, each layer timed separately)

| Layer | tinymind +SMLAD O2 | tinymind +SMLAD O3 | TFLM CMSIS-NN O2 | TFLM CMSIS-NN O3 |
|---|---:|---:|---:|---:|
| conv0 / CONV_2D | 7,742,650 | 7,326,563 | 19,710,467 | 21,311,541 |
| dwconv1 / DEPTHWISE_CONV_2D | 822,521 | 821,910 | 1,566,821 | 1,567,004 |
| elu3 / DEQUANTIZE+ELU+QUANTIZE | 9,657 | 10,088 | 393,463 | 393,894 |
| avgpool5 / AVERAGE_POOL_2D | 9,534 | 12,635 | 32,204 | 30,625 |
| dwconv6 / DEPTHWISE_CONV_2D | 206,617 | 126,936 | 172,213 | 169,024 |
| conv7 / CONV_2D | 30,532 | 32,556 | 45,108 | 44,838 |
| elu9 / DEQUANTIZE+ELU+QUANTIZE | 3,184 | 3,324 | 150,607 | 150,649 |
| avgpool11 / AVERAGE_POOL_2D | 4,612 | 5,535 | 8,066 | 7,469 |
| fc16 / FULLY_CONNECTED | 948 | 826 | 1,919 | 1,882 |
| softmax17 / SOFTMAX | 1,813 | 1,501 | 2,793 | 2,784 |

## The same EEGNet with the electrodes combined first, 20 test trials

| Framework | O2 cycles | O3 cycles | O3 us @100MHz | flash O2 / O3 (B) | RAM (B) | int8 bit-exact |
|---|---:|---:|---:|---:|---:|---|
| tinymind int8 (scalar) | 1,849,170 | 1,726,049 | 17,260 | 14,896 / 14,428 | 8,332 | yes |
| tinymind int8 (+SMLAD) | 1,771,835 | 1,626,778 | 16,268 | 13,668 / 13,944 | 8,300 | yes |
| TFLM int8 (CMSIS-NN) | 2,279,978 | 2,253,851 | 22,539 | 113,248 / 128,688 | 18,640 | yes |
| TFLM int8 (reference) | 6,506,335 | 6,802,672 | 68,027 | 69,912 / 81,704 | 18,200 | yes |

### Per-layer cycles (eeg_swapped, each layer timed separately)

| Layer | tinymind +SMLAD O2 | tinymind +SMLAD O3 | TFLM CMSIS-NN O2 | TFLM CMSIS-NN O3 |
|---|---:|---:|---:|---:|
| conv0 / CONV_2D | 190,827 | 187,169 | 235,270 | 237,332 |
| dwconv1 / DEPTHWISE_CONV_2D | 1,337,082 | 1,305,262 | 1,225,873 | 1,202,461 |
| elu3 / DEQUANTIZE+ELU+QUANTIZE | 9,437 | 9,868 | 393,426 | 393,806 |
| avgpool5 / AVERAGE_POOL_2D | 10,870 | 13,404 | 32,207 | 30,628 |
| dwconv6 / DEPTHWISE_CONV_2D | 206,615 | 135,682 | 173,193 | 170,005 |
| conv7 / CONV_2D | 31,775 | 30,975 | 45,111 | 44,842 |
| elu9 / DEQUANTIZE+ELU+QUANTIZE | 3,033 | 3,671 | 152,162 | 152,209 |
| avgpool11 / AVERAGE_POOL_2D | 4,936 | 5,604 | 8,066 | 7,469 |
| fc16 / FULLY_CONNECTED | 950 | 814 | 1,919 | 1,882 |
| softmax17 / SOFTMAX | 1,817 | 1,492 | 2,771 | 2,765 |

