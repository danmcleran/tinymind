## EEGNet (107 samples x 38 electrodes -> 4), published layer order, 20 test trials

| Framework | O2 cycles | O3 cycles | O3 us @100MHz | flash O2 / O3 (B) | RAM (B) | int8 bit-exact |
|---|---:|---:|---:|---:|---:|---|
| tinymind int8 (scalar) | 12,196,759 | 11,717,875 | 117,179 | 10,680 / 11,124 | 40,812 | yes |
| tinymind int8 (+SMLAD) | 8,744,854 | 8,281,624 | 82,816 | 10,736 / 11,440 | 40,872 | yes |
| TFLM int8 (CMSIS-NN) | 22,093,952 | 23,690,328 | 236,903 | 113,184 / 128,624 | 41,856 | yes |
| TFLM int8 (reference) | 115,361,715 | 124,686,694 | 1,246,867 | 69,848 / 81,640 | 41,048 | yes |

### Per-layer cycles (eeg, each layer timed separately)

| Layer | tinymind +SMLAD O2 | tinymind +SMLAD O3 | TFLM CMSIS-NN O2 | TFLM CMSIS-NN O3 |
|---|---:|---:|---:|---:|
| conv0 / CONV_2D | 7,752,804 | 7,355,540 | 19,710,467 | 21,311,541 |
| dwconv1 / DEPTHWISE_CONV_2D | 823,161 | 820,306 | 1,566,821 | 1,567,004 |
| elu3 / DEQUANTIZE+ELU+QUANTIZE | 9,663 | 10,299 | 393,463 | 393,894 |
| avgpool5 / AVERAGE_POOL_2D | 9,553 | 12,114 | 32,204 | 30,625 |
| dwconv6 / DEPTHWISE_CONV_2D | 43,035 | 34,807 | 172,213 | 169,024 |
| conv7 / CONV_2D | 30,545 | 32,677 | 45,108 | 44,838 |
| elu9 / DEQUANTIZE+ELU+QUANTIZE | 3,188 | 3,325 | 150,607 | 150,649 |
| avgpool11 / AVERAGE_POOL_2D | 4,611 | 5,524 | 8,066 | 7,469 |
| fc16 / FULLY_CONNECTED | 965 | 827 | 1,919 | 1,882 |
| softmax17 / SOFTMAX | 1,801 | 1,498 | 2,793 | 2,784 |

## The same EEGNet with the electrodes combined first, 20 test trials

| Framework | O2 cycles | O3 cycles | O3 us @100MHz | flash O2 / O3 (B) | RAM (B) | int8 bit-exact |
|---|---:|---:|---:|---:|---:|---|
| tinymind int8 (scalar) | 624,974 | 712,455 | 7,125 | 15,240 / 15,644 | 8,368 | yes |
| tinymind int8 (+SMLAD) | 502,025 | 465,345 | 4,653 | 13,892 / 14,928 | 8,364 | yes |
| TFLM int8 (CMSIS-NN) | 2,279,978 | 2,253,851 | 22,539 | 113,248 / 128,688 | 18,640 | yes |
| TFLM int8 (reference) | 6,506,335 | 6,802,672 | 68,027 | 69,912 / 81,704 | 18,200 | yes |

### Per-layer cycles (eeg_swapped, each layer timed separately)

| Layer | tinymind +SMLAD O2 | tinymind +SMLAD O3 | TFLM CMSIS-NN O2 | TFLM CMSIS-NN O3 |
|---|---:|---:|---:|---:|
| conv0 / CONV_2D | 190,830 | 187,199 | 235,270 | 237,332 |
| dwconv1 / DEPTHWISE_CONV_2D | 205,872 | 184,849 | 1,225,873 | 1,202,461 |
| elu3 / DEQUANTIZE+ELU+QUANTIZE | 9,443 | 9,024 | 393,426 | 393,806 |
| avgpool5 / AVERAGE_POOL_2D | 10,877 | 11,515 | 32,207 | 30,628 |
| dwconv6 / DEPTHWISE_CONV_2D | 43,009 | 34,800 | 173,193 | 170,005 |
| conv7 / CONV_2D | 31,794 | 31,040 | 45,111 | 44,842 |
| elu9 / DEQUANTIZE+ELU+QUANTIZE | 3,040 | 3,258 | 152,162 | 152,209 |
| avgpool11 / AVERAGE_POOL_2D | 4,938 | 5,587 | 8,066 | 7,469 |
| fc16 / FULLY_CONNECTED | 960 | 821 | 1,919 | 1,882 |
| softmax17 / SOFTMAX | 1,817 | 1,480 | 2,771 | 2,765 |

