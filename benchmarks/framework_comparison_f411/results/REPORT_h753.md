## MLP 64-32-16-10, sklearn digits (360 test samples)

| Framework | O2 cycles | O3 cycles | O3 us @400MHz | flash O2 / O3 (B) | RAM (B) | acc | int8 bit-exact |
|---|---:|---:|---:|---:|---:|---:|---|
| tinymind int8 (scalar) | 10,700 | 10,700 | 27 | 5,688 / 5,888 | 148 | 96.11% | yes |
| tinymind int8 (+SMLAD) | 5,068 | 4,850 | 12 | 5,620 / 8,040 | 184 | 96.11% | yes |
| TFLM int8 (CMSIS-NN) | 7,747 | 7,677 | 19 | 34,092 / 38,196 | 2,600 | 96.11% | yes |
| TFLM int8 (reference) | 15,705 | 16,114 | 40 | 23,020 / 27,092 | 2,152 | 96.11% | yes |
| TFLM float32 | 19,712 | 19,853 | 50 | 40,584 / 44,816 | 1,824 | 96.11% | n/a (float) |
| emlearn float32 | 18,995 | 18,968 | 47 | 14,204 / 14,512 | 892 | 96.11% | n/a (float) |

### Per-layer cycles (mlp, each layer timed separately)

| Layer | tinymind scalar O2 | tinymind scalar O3 | tinymind +SMLAD O2 | tinymind +SMLAD O3 | TFLM CMSIS-NN O2 | TFLM CMSIS-NN O3 |
|---|---:|---:|---:|---:|---:|---:|
| fc0 | 8,082 | 8,072 | 3,670 | 3,547 | 4,722 | 4,770 |
| fc1 | 2,414 | 2,405 | 1,254 | 1,299 | 2,009 | 1,982 |
| fc2 | 888 | 896 | 628 | 632 | 1,245 | 1,200 |

## KWS CNN 20x20x1 -> conv3x3x8 -> maxpool -> dw3x3 -> pw16 -> avgpool -> fc10

| Framework | O2 cycles | O3 cycles | O3 us @400MHz | flash O2 / O3 (B) | RAM (B) | int8 bit-exact |
|---|---:|---:|---:|---:|---:|---|
| tinymind int8 (scalar) | 155,798 | 142,359 | 356 | 5,652 / 6,792 | 5,312 | yes |
| tinymind int8 (+SMLAD) | 122,476 | 111,410 | 279 | 5,328 / 6,284 | 5,384 | yes |
| TFLM int8 (CMSIS-NN) | 358,946 | 363,757 | 909 | 81,716 / 89,020 | 6,272 | yes |
| TFLM int8 (reference) | 1,597,938 | 1,397,015 | 3,493 | 38,412 / 43,828 | 5,684 | yes |
| TFLM float32 | 1,227,192 | 1,244,480 | 3,111 | 81,552 / 88,984 | 15,136 | n/a (float) |

### Per-layer cycles (kws, each layer timed separately)

| Layer | tinymind scalar O2 | tinymind scalar O3 | tinymind +SMLAD O2 | tinymind +SMLAD O3 | TFLM CMSIS-NN O2 | TFLM CMSIS-NN O3 |
|---|---:|---:|---:|---:|---:|---:|
| conv3x3 | 104,914 | 102,565 | 80,829 | 77,640 | 261,064 | 269,284 |
| maxpool | 6,513 | 6,505 | 6,511 | 6,516 | 30,185 | 28,622 |
| dwconv3x3 | 15,092 | 14,314 | 15,080 | 14,301 | 24,000 | 26,424 |
| pwconv | 28,941 | 29,043 | 21,012 | 17,440 | 32,109 | 32,405 |
| avgpool | 1,183 | 1,189 | 1,218 | 1,204 | 4,201 | 4,004 |
| fc | 861 | 864 | 617 | 632 | 1,385 | 1,457 |

