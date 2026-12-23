#include <stdint.h>
#include <stdio.h>

#include "mnist_model_data.h"

int main(void) {
    if (MNIST_INPUT_DIM != 784U || MNIST_HIDDEN_DIM != 16U || MNIST_OUTPUT_DIM != 10U) {
        return 1;
    }
    if (MNIST_ARRAY_N != 4U || MNIST_HIDDEN_TILE_COUNT != 4U) {
        return 2;
    }
    if (MNIST_HIDDEN_TILE_LEN != 196U || MNIST_OUTPUT_K_LEN != 16U) {
        return 3;
    }

    if (sizeof(mnist_fc1_weights) != (MNIST_FC1_WEIGHT_WORDS * sizeof(uint32_t))) {
        return 4;
    }
    if (sizeof(mnist_fc2_weights) != (MNIST_FC2_WEIGHT_WORDS * sizeof(uint32_t))) {
        return 5;
    }

    if (mnist_fc1_biases[0] != INT32_C(158) || mnist_fc1_biases[15] != INT32_C(748)) {
        return 6;
    }
    if (mnist_fc2_biases[0] != INT32_C(13) || mnist_fc2_biases[9] != INT32_C(44)) {
        return 7;
    }

    /* Representative packed FC1 and FC2 words retain little-endian lane order. */
    if (((mnist_fc1_weights[0] >> 0) & 0xFFU) != 0x07U ||
        ((mnist_fc1_weights[0] >> 8) & 0xFFU) != 0xFAU) {
        return 8;
    }

    /* Each FC2 group occupies 16 packed words. */
    if (sizeof(mnist_fc2_weights) / sizeof(mnist_fc2_weights[0]) != 48U) {
        return 9;
    }

    /* Final output group (output 8-9) occupies words 32-47. */
    for (uint32_t k = 32U; k < 48U; ++k) {
        uint32_t word = mnist_fc2_weights[k];
        if (((word >> 16) & 0xFFU) != 0U || ((word >> 24) & 0xFFU) != 0U) {
            return 10;
        }
    }

    printf("MNIST header host test passed\n");
    return 0;
}
