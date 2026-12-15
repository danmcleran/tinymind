## MLP 64-32-16-10, sklearn digits (360 test samples)

| Framework | O2 cycles | O3 cycles | O3 us @100MHz | flash O2 / O3 (B) | RAM (B) | acc | int8 bit-exact |
|---|---:|---:|---:|---:|---:|---:|---|
| tinymind int8 (scalar) | 14,347 | 13,464 | 135 | 6,948 / 9,352 | 164 | 96.11% | yes |
| tinymind int8 (+SMLAD) | 10,037 | 9,664 | 97 | 5,780 / 7,676 | 188 | 96.11% | yes |
| TFLM int8 (CMSIS-NN) | 14,075 | 14,030 | 140 | 36,736 / 40,624 | 2,600 | 96.11% | yes |
| TFLM int8 (reference) | 32,084 | 31,411 | 314 | 25,664 / 29,552 | 2,152 | 96.11% | yes |
| TFLM float32 | 27,902 | 28,059 | 281 | 43,228 / 47,276 | 1,824 | 96.11% | n/a (float) |
| emlearn float32 | 40,527 | 40,529 | 405 | 14,392 / 14,736 | 892 | 96.11% | n/a (float) |

### Per-layer cycles (mlp, each layer timed separately)

| Layer | tinymind scalar O2 | tinymind scalar O3 | tinymind +SMLAD O2 | tinymind +SMLAD O3 | TFLM CMSIS-NN O2 | TFLM CMSIS-NN O3 |
|---|---:|---:|---:|---:|---:|---:|
| fc0 | 10,610 | 9,946 | 7,288 | 6,846 | 8,592 | 8,556 |
| fc1 | 3,153 | 2,824 | 2,237 | 1,985 | 3,421 | 3,384 |
| fc2 | 1,518 | 1,060 | 958 | 965 | 2,076 | 2,039 |

## KWS CNN 20x20x1 -> conv3x3x8 -> maxpool -> dw3x3 -> pw16 -> avgpool -> fc10

| Framework | O2 cycles | O3 cycles | O3 us @100MHz | flash O2 / O3 (B) | RAM (B) | int8 bit-exact |
|---|---:|---:|---:|---:|---:|---|
| tinymind int8 (scalar) | 203,532 | 178,691 | 1,787 | 9,120 / 10,808 | 5,224 | yes |
| tinymind int8 (+SMLAD) | 191,119 | 166,194 | 1,662 | 8,248 / 9,080 | 5,224 | yes |
| TFLM int8 (CMSIS-NN) | 573,396 | 576,368 | 5,764 | 84,488 / 91,640 | 6,288 | yes |
| TFLM int8 (reference) | 2,459,339 | 2,435,580 | 24,356 | 41,088 / 46,192 | 5,668 | yes |
| TFLM float32 | 2,136,067 | 2,159,717 | 21,597 | 84,324 / 91,604 | 15,128 | n/a (float) |

### Per-layer cycles (kws, each layer timed separately)

| Layer | tinymind scalar O2 | tinymind scalar O3 | tinymind +SMLAD O2 | tinymind +SMLAD O3 | TFLM CMSIS-NN O2 | TFLM CMSIS-NN O3 |
|---|---:|---:|---:|---:|---:|---:|
| conv3x3 | 129,708 | 109,339 | 129,768 | 109,321 | 434,553 | 435,387 |
| maxpool | 10,162 | 10,157 | 10,157 | 10,156 | 35,807 | 36,383 |
| dwconv3x3 | 20,666 | 20,668 | 20,666 | 20,660 | 39,208 | 40,909 |
| pwconv | 40,744 | 35,710 | 29,879 | 27,485 | 53,212 | 53,863 |
| avgpool | 2,267 | 2,281 | 2,269 | 2,281 | 8,875 | 7,921 |
| fc | 1,511 | 1,057 | 958 | 953 | 2,097 | 2,031 |

