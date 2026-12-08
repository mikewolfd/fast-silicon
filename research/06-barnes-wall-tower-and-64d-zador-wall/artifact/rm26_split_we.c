
#include <stdint.h>
#include <string.h>

void split_we_rm26(const uint64_t *basis, uint64_t *counts) {
    /* counts is 33 x 33 array: counts[w0 * 33 + w1] */
    memset(counts, 0, 33 * 33 * sizeof(uint64_t));
    uint64_t cur = 0;
    counts[0] = 1;
    uint32_t total = 1U << 22;
    for (uint32_t step = 1; step < total; step++) {
        int lsb = __builtin_ctz(step);
        cur ^= basis[lsb];
        int w0 = __builtin_popcount((uint32_t)(cur & 0xFFFFFFFFULL));
        int w1 = __builtin_popcount((uint32_t)(cur >> 32));
        counts[w0 * 33 + w1]++;
    }
}
