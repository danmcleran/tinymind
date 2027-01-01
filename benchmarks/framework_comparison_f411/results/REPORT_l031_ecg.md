## Heartbeat classifier (80 samples x 2 and 5 spacing values -> 3), 12 test beats

| Framework | O2 cycles | O3 cycles | O3 us @32MHz | flash O2 / O3 (B) | RAM (B) | int8 bit-exact |
|---|---:|---:|---:|---:|---:|---|
| tinymind int8 (scalar) | 333,358 | 292,703 | 9,147 | 19,680 / 21,520 | 1,808 | yes |
| TFLM int8 (CMSIS-NN) | does not fit | does not fit | - | 116,920 / 133,300 | 7,376+ | - |
| TFLM int8 (reference) | does not fit | does not fit | - | 85,760 / 98,924 | 6,864+ | - |

### Per-layer cycles (ecg, each layer timed separately)

| Layer | tinymind scalar O2 | tinymind scalar O3 |
|---|---:|---:|
| slice0 | 326 | 326 |
| conv5 | 201,770 | 175,143 |
| dwconv6 | 36,489 | 29,811 |
| conv7 | 27,885 | 27,210 |
| dwconv8 | 17,209 | 14,607 |
| conv9 | 15,274 | 14,736 |
| dwconv10 | 9,743 | 8,428 |
| conv11 | 9,066 | 8,616 |
| dwconv12 | 1,890 | 1,807 |
| slice17 | 49 | 51 |
| fc18 | 2,033 | 1,682 |
| fc19 | 4,247 | 3,692 |
| concat20 | 60 | 64 |
| fc21 | 1,424 | 1,230 |
| softmax22 | 6,914 | 6,327 |

