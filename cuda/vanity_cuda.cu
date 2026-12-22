// Native CUDA backend for vyrion-vanity (Ed25519 + Vyrion ChildKey #0 + SHA-256 + Base58Check).
// Designed for NVIDIA Blackwell (sm_120 / RTX 5070 Ti) and newer/older CUDA GPUs.

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <cuda_runtime.h>

#ifdef _MSC_VER
#include <intrin.h>
#endif

// ============================================================================
// Constants
// ============================================================================

#define MAX_B58_LEN    36
#define MAX_PAT_LEN    36
#define MAX_RANGES     16
#define BATCH_K        8   // Keys per thread for Montgomery batch inversion

// __device__ __constant__ SHA-256 round constants
__device__ __constant__ uint32_t d_sha256_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

// SHA-512 round constants
__device__ __constant__ uint64_t d_sha512_k[80] = {
    0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
    0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
    0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
    0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
    0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
    0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
    0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
    0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
    0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
    0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
    0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
    0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
    0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
    0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
    0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
    0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
    0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
    0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
    0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
    0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL
};

__device__ __constant__ char d_b58_alphabet[59] =
    "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";

// ============================================================================
// SHA-256 (single-block specialized)
// ============================================================================

__device__ __forceinline__ uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32 - n));
}

__device__ __forceinline__ void sha256_block_compress(uint32_t state[8], const uint32_t w_in[16]) {
    uint32_t w[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) w[i] = w_in[i];

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];

    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        uint32_t wi;
        if (i < 16) {
            wi = w[i];
        } else {
            uint32_t w15 = w[(i - 15) & 15];
            uint32_t w2  = w[(i - 2)  & 15];
            uint32_t s0 = rotr32(w15, 7) ^ rotr32(w15, 18) ^ (w15 >> 3);
            uint32_t s1 = rotr32(w2, 17) ^ rotr32(w2, 19) ^ (w2 >> 10);
            wi = w[i & 15] + s0 + w[(i - 7) & 15] + s1;
            w[i & 15] = wi;
        }
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + d_sha256_k[i] + wi;
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;

        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

__device__ __forceinline__ void sha256_32(const uint8_t in[32], uint32_t out_be[8]) {
    uint32_t w[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        w[i] = ((uint32_t)in[4 * i + 0] << 24) |
               ((uint32_t)in[4 * i + 1] << 16) |
               ((uint32_t)in[4 * i + 2] << 8)  |
               ((uint32_t)in[4 * i + 3]);
    }
    w[8] = 0x80000000u;
    w[9] = 0; w[10] = 0; w[11] = 0; w[12] = 0; w[13] = 0; w[14] = 0;
    w[15] = 256u; // 32 * 8

    out_be[0] = 0x6a09e667u; out_be[1] = 0xbb67ae85u;
    out_be[2] = 0x3c6ef372u; out_be[3] = 0xa54ff53au;
    out_be[4] = 0x510e527fu; out_be[5] = 0x9b05688cu;
    out_be[6] = 0x1f83d9abu; out_be[7] = 0x5be0cd19u;
    sha256_block_compress(out_be, w);
}

__device__ __forceinline__ uint32_t double_sha256_21_first_word(uint8_t version, const uint32_t h_words[5]) {
    // payload = [version (1 byte), addr_hash (20 bytes)] = 21 bytes = 168 bits
    uint32_t w[16];
    w[0] = ((uint32_t)version << 24) | (h_words[0] >> 8);
    w[1] = (h_words[0] << 24) | (h_words[1] >> 8);
    w[2] = (h_words[1] << 24) | (h_words[2] >> 8);
    w[3] = (h_words[2] << 24) | (h_words[3] >> 8);
    w[4] = (h_words[3] << 24) | (h_words[4] >> 8);
    w[5] = (h_words[4] << 24) | 0x00800000u;
    #pragma unroll
    for (int i = 6; i < 15; ++i) w[i] = 0;
    w[15] = 168u;

    uint32_t s[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    sha256_block_compress(s, w);

    // Second SHA-256 over the 32-byte digest `s`
    uint32_t w2[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) w2[i] = s[i];
    w2[8] = 0x80000000u;
    #pragma unroll
    for (int i = 9; i < 15; ++i) w2[i] = 0;
    w2[15] = 256u;

    uint32_t s2[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    sha256_block_compress(s2, w2);
    return s2[0];
}

// ============================================================================
// SHA-512 (single-block specialized)
// ============================================================================

__device__ __forceinline__ uint64_t rotr64(uint64_t x, uint32_t n) {
    return (x >> n) | (x << (64 - n));
}

__device__ __forceinline__ void sha512_block_compress(uint64_t state[8], const uint64_t w_in[16]) {
    uint64_t w[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) w[i] = w_in[i];

    uint64_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint64_t e = state[4], f = state[5], g = state[6], h = state[7];

    #pragma unroll
    for (int i = 0; i < 80; ++i) {
        uint64_t wi;
        if (i < 16) {
            wi = w[i];
        } else {
            uint64_t w15 = w[(i - 15) & 15];
            uint64_t w2  = w[(i - 2)  & 15];
            uint64_t s0 = rotr64(w15, 1)  ^ rotr64(w15, 8)  ^ (w15 >> 7);
            uint64_t s1 = rotr64(w2,  19) ^ rotr64(w2,  61) ^ (w2 >> 6);
            wi = w[i & 15] + s0 + w[(i - 7) & 15] + s1;
            w[i & 15] = wi;
        }
        uint64_t S1 = rotr64(e, 14) ^ rotr64(e, 18) ^ rotr64(e, 41);
        uint64_t ch = (e & f) ^ ((~e) & g);
        uint64_t t1 = h + S1 + ch + d_sha512_k[i] + wi;
        uint64_t S0 = rotr64(a, 28) ^ rotr64(a, 34) ^ rotr64(a, 39);
        uint64_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint64_t t2 = S0 + maj;

        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

__device__ __forceinline__ uint64_t bswap64(uint64_t x) {
    return ((x & 0x00000000000000FFULL) << 56) |
           ((x & 0x000000000000FF00ULL) << 40) |
           ((x & 0x0000000000FF0000ULL) << 24) |
           ((x & 0x00000000FF000000ULL) << 8)  |
           ((x & 0x000000FF00000000ULL) >> 8)  |
           ((x & 0x0000FF0000000000ULL) >> 24) |
           ((x & 0x00FF000000000000ULL) >> 40) |
           ((x & 0xFF00000000000000ULL) >> 56);
}

// Computes Vyrion ChildKey #0 seed followed by Ed25519 scalar clamping:
//   child_seed = SHA-512(wallet_seed[32] || "vyrion" || 0x00000000)[:32]
//   ed_hash    = SHA-512(child_seed)[:32]
//   clamped little-endian 32 bytes written to `out_scalar`.
__device__ __forceinline__ void derive_clamped_scalar(const uint64_t seed_be[4], uint8_t out_scalar[32]) {
    // 42 bytes: seed(32) || "vyrion"(6) || 0x00000000(4) || 0x80 || padding || bitlen(336)
    uint64_t w[16];
    w[0] = seed_be[0];
    w[1] = seed_be[1];
    w[2] = seed_be[2];
    w[3] = seed_be[3];
    // "vyrion" = 76 79 72 69 6f 6e, followed by 00 00
    w[4] = 0x767972696f6e0000ULL;
    // remaining 00 00, then 0x80 padding byte
    w[5] = 0x0000800000000000ULL;
    #pragma unroll
    for (int i = 6; i < 15; ++i) w[i] = 0;
    w[15] = 336ULL; // 42 * 8

    uint64_t s1[8] = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
        0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
        0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
    };
    sha512_block_compress(s1, w);

    // Second SHA-512 over child_seed (first 32 bytes of s1)
    uint64_t w2[16];
    w2[0] = s1[0]; w2[1] = s1[1]; w2[2] = s1[2]; w2[3] = s1[3];
    w2[4] = 0x8000000000000000ULL;
    #pragma unroll
    for (int i = 5; i < 15; ++i) w2[i] = 0;
    w2[15] = 256ULL; // 32 * 8

    uint64_t s2[8] = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
        0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
        0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
    };
    sha512_block_compress(s2, w2);

    // Store first 32 bytes in natural byte order (big-endian u64 -> bytes) and clamp.
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint64_t v = bswap64(s2[i]);
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            out_scalar[8 * i + b] = (uint8_t)(v >> (8 * b));
        }
    }
    out_scalar[0] &= 248u;
    out_scalar[31] &= 127u;
    out_scalar[31] |= 64u;
}

// ============================================================================
// Field Arithmetic mod p = 2^255 - 19 (5 x 51-bit unsigned limbs)
// ============================================================================

struct fe {
    uint64_t v[5];
};

static constexpr uint64_t MASK51 = (1ULL << 51) - 1ULL;

__host__ __device__ __forceinline__ void fe_zero(fe& o) {
    o.v[0] = 0; o.v[1] = 0; o.v[2] = 0; o.v[3] = 0; o.v[4] = 0;
}

__host__ __device__ __forceinline__ void fe_one(fe& o) {
    o.v[0] = 1; o.v[1] = 0; o.v[2] = 0; o.v[3] = 0; o.v[4] = 0;
}

__host__ __device__ __forceinline__ void fe_copy(fe& o, const fe& a) {
    #pragma unroll
    for (int i = 0; i < 5; ++i) o.v[i] = a.v[i];
}

__host__ __device__ __forceinline__ void fe_reduce_limbs(fe& o) {
    uint64_t c;
    c = o.v[0] >> 51; o.v[0] &= MASK51; o.v[1] += c;
    c = o.v[1] >> 51; o.v[1] &= MASK51; o.v[2] += c;
    c = o.v[2] >> 51; o.v[2] &= MASK51; o.v[3] += c;
    c = o.v[3] >> 51; o.v[3] &= MASK51; o.v[4] += c;
    c = o.v[4] >> 51; o.v[4] &= MASK51; o.v[0] += c * 19ULL;
    c = o.v[0] >> 51; o.v[0] &= MASK51; o.v[1] += c;
}

__host__ __device__ __forceinline__ void fe_add(fe& o, const fe& a, const fe& b) {
    #pragma unroll
    for (int i = 0; i < 5; ++i) o.v[i] = a.v[i] + b.v[i];
    fe_reduce_limbs(o);
}

// Assumes a, b have limbs < 2^52 (always true after fe_reduce_limbs / fe_mul / fe_sq).
__host__ __device__ __forceinline__ void fe_sub(fe& o, const fe& a, const fe& b) {
    // Add 4*p so subtraction never underflows for limbs < 2^52.
    o.v[0] = (a.v[0] + 0x1FFFFFFFFFFFB4ULL) - b.v[0];
    o.v[1] = (a.v[1] + 0x1FFFFFFFFFFFFCULL) - b.v[1];
    o.v[2] = (a.v[2] + 0x1FFFFFFFFFFFFCULL) - b.v[2];
    o.v[3] = (a.v[3] + 0x1FFFFFFFFFFFFCULL) - b.v[3];
    o.v[4] = (a.v[4] + 0x1FFFFFFFFFFFFCULL) - b.v[4];
    fe_reduce_limbs(o);
}

__host__ __device__ __forceinline__ void fe_neg(fe& o, const fe& a) {
    fe z; fe_zero(z);
    fe_sub(o, z, a);
}

__host__ __device__ __forceinline__ void mac128(uint64_t& lo, uint64_t& hi, uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
    uint64_t p_lo = a * b;
    uint64_t p_hi = __umul64hi(a, b);
#elif defined(_MSC_VER)
    uint64_t p_lo, p_hi;
    p_lo = _umul128(a, b, &p_hi);
#else
    unsigned __int128 p = (unsigned __int128)a * (unsigned __int128)b;
    uint64_t p_lo = (uint64_t)p;
    uint64_t p_hi = (uint64_t)(p >> 64);
#endif
    uint64_t new_lo = lo + p_lo;
    hi += p_hi + (new_lo < lo ? 1ULL : 0ULL);
    lo = new_lo;
}

__host__ __device__ __forceinline__ uint64_t shr128_51(uint64_t lo, uint64_t hi) {
    return (lo >> 51) | (hi << 13);
}

__host__ __device__ __forceinline__ void fe_mul(fe& out, const fe& a, const fe& b) {
    const uint64_t a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3], a4 = a.v[4];
    const uint64_t b0 = b.v[0], b1 = b.v[1], b2 = b.v[2], b3 = b.v[3], b4 = b.v[4];
    const uint64_t b1_19 = b1 * 19ULL;
    const uint64_t b2_19 = b2 * 19ULL;
    const uint64_t b3_19 = b3 * 19ULL;
    const uint64_t b4_19 = b4 * 19ULL;

    uint64_t t0l = 0, t0h = 0;
    mac128(t0l, t0h, a0, b0);
    mac128(t0l, t0h, a1, b4_19);
    mac128(t0l, t0h, a2, b3_19);
    mac128(t0l, t0h, a3, b2_19);
    mac128(t0l, t0h, a4, b1_19);

    uint64_t t1l = 0, t1h = 0;
    mac128(t1l, t1h, a0, b1);
    mac128(t1l, t1h, a1, b0);
    mac128(t1l, t1h, a2, b4_19);
    mac128(t1l, t1h, a3, b3_19);
    mac128(t1l, t1h, a4, b2_19);

    uint64_t t2l = 0, t2h = 0;
    mac128(t2l, t2h, a0, b2);
    mac128(t2l, t2h, a1, b1);
    mac128(t2l, t2h, a2, b0);
    mac128(t2l, t2h, a3, b4_19);
    mac128(t2l, t2h, a4, b3_19);

    uint64_t t3l = 0, t3h = 0;
    mac128(t3l, t3h, a0, b3);
    mac128(t3l, t3h, a1, b2);
    mac128(t3l, t3h, a2, b1);
    mac128(t3l, t3h, a3, b0);
    mac128(t3l, t3h, a4, b4_19);

    uint64_t t4l = 0, t4h = 0;
    mac128(t4l, t4h, a0, b4);
    mac128(t4l, t4h, a1, b3);
    mac128(t4l, t4h, a2, b2);
    mac128(t4l, t4h, a3, b1);
    mac128(t4l, t4h, a4, b0);

    uint64_t c;
    uint64_t r0 = t0l & MASK51; c = shr128_51(t0l, t0h);
    uint64_t nl = t1l + c; t1h += (nl < t1l); t1l = nl;
    uint64_t r1 = t1l & MASK51; c = shr128_51(t1l, t1h);
    nl = t2l + c; t2h += (nl < t2l); t2l = nl;
    uint64_t r2 = t2l & MASK51; c = shr128_51(t2l, t2h);
    nl = t3l + c; t3h += (nl < t3l); t3l = nl;
    uint64_t r3 = t3l & MASK51; c = shr128_51(t3l, t3h);
    nl = t4l + c; t4h += (nl < t4l); t4l = nl;
    uint64_t r4 = t4l & MASK51; c = shr128_51(t4l, t4h);

    r0 += c * 19ULL;
    c = r0 >> 51; r0 &= MASK51;
    r1 += c;
    c = r1 >> 51; r1 &= MASK51;
    r2 += c;

    out.v[0] = r0; out.v[1] = r1; out.v[2] = r2; out.v[3] = r3; out.v[4] = r4;
}

__host__ __device__ __forceinline__ void fe_sq(fe& out, const fe& a) {
    const uint64_t a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3], a4 = a.v[4];
    const uint64_t a0_2 = a0 * 2ULL, a1_2 = a1 * 2ULL;
    const uint64_t a1_38 = a1 * 38ULL;
    const uint64_t a2_38 = a2 * 38ULL;
    const uint64_t a3_38 = a3 * 38ULL;
    const uint64_t a4_19 = a4 * 19ULL;

    uint64_t t0l = 0, t0h = 0;
    mac128(t0l, t0h, a0, a0);
    mac128(t0l, t0h, a1_38, a4);
    mac128(t0l, t0h, a2_38, a3);

    uint64_t t1l = 0, t1h = 0;
    mac128(t1l, t1h, a0_2, a1);
    mac128(t1l, t1h, a2_38, a4);
    mac128(t1l, t1h, a3, a3_38 >> 1); // a3 * a3 * 19

    uint64_t t2l = 0, t2h = 0;
    mac128(t2l, t2h, a0_2, a2);
    mac128(t2l, t2h, a1, a1);
    mac128(t2l, t2h, a3_38, a4);

    uint64_t t3l = 0, t3h = 0;
    mac128(t3l, t3h, a0_2, a3);
    mac128(t3l, t3h, a1_2, a2);
    mac128(t3l, t3h, a4, a4_19);

    uint64_t t4l = 0, t4h = 0;
    mac128(t4l, t4h, a0_2, a4);
    mac128(t4l, t4h, a1_2, a3);
    mac128(t4l, t4h, a2, a2);

    uint64_t c;
    uint64_t r0 = t0l & MASK51; c = shr128_51(t0l, t0h);
    uint64_t nl = t1l + c; t1h += (nl < t1l); t1l = nl;
    uint64_t r1 = t1l & MASK51; c = shr128_51(t1l, t1h);
    nl = t2l + c; t2h += (nl < t2l); t2l = nl;
    uint64_t r2 = t2l & MASK51; c = shr128_51(t2l, t2h);
    nl = t3l + c; t3h += (nl < t3l); t3l = nl;
    uint64_t r3 = t3l & MASK51; c = shr128_51(t3l, t3h);
    nl = t4l + c; t4h += (nl < t4l); t4l = nl;
    uint64_t r4 = t4l & MASK51; c = shr128_51(t4l, t4h);

    r0 += c * 19ULL;
    c = r0 >> 51; r0 &= MASK51;
    r1 += c;
    c = r1 >> 51; r1 &= MASK51;
    r2 += c;

    out.v[0] = r0; out.v[1] = r1; out.v[2] = r2; out.v[3] = r3; out.v[4] = r4;
}

__host__ __device__ __forceinline__ void fe_sq_n(fe& o, const fe& a, int n) {
    fe_sq(o, a);
    for (int i = 1; i < n; ++i) fe_sq(o, o);
}

// out = z^(p - 2) = z^(2^255 - 21)
__host__ __device__ static void fe_invert(fe& out, const fe& z) {
    fe t0, t1, t2, t3;
    fe_sq(t0, z);          // 2^1
    fe_sq(t1, t0);         // 2^2
    fe_sq(t1, t1);         // 2^3
    fe_mul(t1, z, t1);     // 2^3 + 1 = 9
    fe_mul(t0, t0, t1);    // 11
    fe_sq(t2, t0);         // 22
    fe_mul(t1, t1, t2);    // 2^5 - 1
    fe_sq_n(t2, t1, 5);
    fe_mul(t1, t2, t1);    // 2^10 - 1
    fe_sq_n(t2, t1, 10);
    fe_mul(t2, t2, t1);    // 2^20 - 1
    fe_sq_n(t3, t2, 20);
    fe_mul(t2, t3, t2);    // 2^40 - 1
    fe_sq_n(t2, t2, 10);
    fe_mul(t1, t2, t1);    // 2^50 - 1
    fe_sq_n(t2, t1, 50);
    fe_mul(t2, t2, t1);    // 2^100 - 1
    fe_sq_n(t3, t2, 100);
    fe_mul(t2, t3, t2);    // 2^200 - 1
    fe_sq_n(t2, t2, 50);
    fe_mul(t1, t2, t1);    // 2^250 - 1
    fe_sq_n(t1, t1, 5);
    fe_mul(out, t1, t0);   // 2^255 - 21
}

// Canonical reduction mod p and serialize to 32 little-endian bytes.
__host__ __device__ __forceinline__ void fe_to_bytes(uint8_t s[32], const fe& a) {
    uint64_t h0 = a.v[0], h1 = a.v[1], h2 = a.v[2], h3 = a.v[3], h4 = a.v[4];
    uint64_t q = (19ULL + h0) >> 51;
    q = (h1 + q) >> 51;
    q = (h2 + q) >> 51;
    q = (h3 + q) >> 51;
    q = (h4 + q) >> 51;

    h0 += 19ULL * q;
    uint64_t c = h0 >> 51; h0 &= MASK51;
    h1 += c; c = h1 >> 51; h1 &= MASK51;
    h2 += c; c = h2 >> 51; h2 &= MASK51;
    h3 += c; c = h3 >> 51; h3 &= MASK51;
    h4 += c; h4 &= MASK51;

    // Pack 5 x 51-bit limbs into 4 x 64-bit little-endian words
    uint64_t w0 = h0 | (h1 << 51);
    uint64_t w1 = (h1 >> 13) | (h2 << 38);
    uint64_t w2 = (h2 >> 26) | (h3 << 25);
    uint64_t w3 = (h3 >> 39) | (h4 << 12);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s[i]      = (uint8_t)(w0 >> (8 * i));
        s[8 + i]  = (uint8_t)(w1 >> (8 * i));
        s[16 + i] = (uint8_t)(w2 >> (8 * i));
        s[24 + i] = (uint8_t)(w3 >> (8 * i));
    }
}

__host__ __device__ __forceinline__ int fe_is_negative(const fe& a) {
    uint8_t s[32];
    fe_to_bytes(s, a);
    return (int)(s[0] & 1u);
}

__host__ static void fe_from_bytes(fe& o, const uint8_t s[32]) {
    uint64_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
    for (int i = 0; i < 8; ++i) {
        w0 |= (uint64_t)s[i]      << (8 * i);
        w1 |= (uint64_t)s[8 + i]  << (8 * i);
        w2 |= (uint64_t)s[16 + i] << (8 * i);
        w3 |= (uint64_t)s[24 + i] << (8 * i);
    }
    o.v[0] = w0 & MASK51;
    o.v[1] = ((w0 >> 51) | (w1 << 13)) & MASK51;
    o.v[2] = ((w1 >> 38) | (w2 << 26)) & MASK51;
    o.v[3] = ((w2 >> 25) | (w3 << 39)) & MASK51;
    o.v[4] = (w3 >> 12) & MASK51;
    fe_reduce_limbs(o);
}

__host__ __device__ __forceinline__ void fe_cmov(fe& f, const fe& g, uint64_t b) {
    uint64_t mask = (uint64_t)(-(int64_t)(b != 0));
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        f.v[i] ^= mask & (f.v[i] ^ g.v[i]);
    }
}

// ============================================================================
// Ed25519 Group Operations (ref10 twisted Edwards)
// ============================================================================

struct ge_p3 { fe X, Y, Z, T; };
struct ge_p2 { fe X, Y, Z; };
struct ge_p1p1 { fe X, Y, Z, T; };
struct ge_precomp { fe yplusx, yminusx, xy2d; };

__host__ __device__ __forceinline__ void ge_p3_0(ge_p3& h) {
    fe_zero(h.X); fe_one(h.Y); fe_one(h.Z); fe_zero(h.T);
}

__host__ __device__ __forceinline__ void ge_p1p1_to_p2(ge_p2& r, const ge_p1p1& p) {
    fe_mul(r.X, p.X, p.T);
    fe_mul(r.Y, p.Y, p.Z);
    fe_mul(r.Z, p.Z, p.T);
}

__host__ __device__ __forceinline__ void ge_p1p1_to_p3(ge_p3& r, const ge_p1p1& p) {
    fe_mul(r.X, p.X, p.T);
    fe_mul(r.Y, p.Y, p.Z);
    fe_mul(r.Z, p.Z, p.T);
    fe_mul(r.T, p.X, p.Y);
}

__host__ __device__ __forceinline__ void ge_p2_dbl(ge_p1p1& r, const ge_p2& p) {
    fe t0;
    fe_sq(r.X, p.X);
    fe_sq(r.Z, p.Y);
    fe_sq(r.T, p.Z);
    fe_add(r.T, r.T, r.T);
    fe_add(r.Y, p.X, p.Y);
    fe_sq(t0, r.Y);
    fe_add(r.Y, r.Z, r.X);
    fe_sub(r.Z, r.Z, r.X);
    fe_sub(r.X, t0, r.Y);
    fe_sub(r.T, r.T, r.Z);
}

__host__ __device__ __forceinline__ void ge_p3_dbl(ge_p1p1& r, const ge_p3& p) {
    ge_p2 q;
    fe_copy(q.X, p.X); fe_copy(q.Y, p.Y); fe_copy(q.Z, p.Z);
    ge_p2_dbl(r, q);
}

__host__ __device__ __forceinline__ void ge_madd(ge_p1p1& r, const ge_p3& p, const ge_precomp& q) {
    fe t0;
    fe_add(r.X, p.Y, p.X);
    fe_sub(r.Y, p.Y, p.X);
    fe_mul(r.Z, r.X, q.yplusx);
    fe_mul(r.Y, r.Y, q.yminusx);
    fe_mul(r.T, q.xy2d, p.T);
    fe_add(t0, p.Z, p.Z);
    fe_sub(r.X, r.Z, r.Y);
    fe_add(r.Y, r.Z, r.Y);
    fe_add(r.Z, t0, r.T);
    fe_sub(r.T, t0, r.T);
}

// General p3 + p3 -> p1p1 (used on host only for building the basepoint table)
__host__ static void ge_add_p3(ge_p1p1& r, const ge_p3& p, const ge_p3& q, const fe& d2) {
    fe a, b, c, d, e, f, g, h, t0;
    fe_sub(a, p.Y, p.X);
    fe_sub(t0, q.Y, q.X);
    fe_mul(a, a, t0);
    fe_add(b, p.Y, p.X);
    fe_add(t0, q.Y, q.X);
    fe_mul(b, b, t0);
    fe_mul(c, p.T, q.T);
    fe_mul(c, c, d2);
    fe_mul(d, p.Z, q.Z);
    fe_add(d, d, d);
    fe_sub(e, b, a);
    fe_sub(f, d, c);
    fe_add(g, d, c);
    fe_add(h, b, a);
    fe_copy(r.X, e); fe_copy(r.Y, h); fe_copy(r.Z, g); fe_copy(r.T, f);
}

// Signed radix-16 basepoint table: 32 positions x 8 multiples ((j+1) * 16^(2*pos) * B)
static ge_precomp* d_base_table = nullptr;

__device__ __forceinline__ void select_precomp(
    ge_precomp& t,
    const ge_precomp* __restrict__ table,
    int pos,
    int8_t b
) {
    uint8_t bneg = (uint8_t)(b < 0);
    uint8_t babs = bneg ? (uint8_t)(-b) : (uint8_t)b;

    fe_one(t.yplusx);
    fe_one(t.yminusx);
    fe_zero(t.xy2d);

    const ge_precomp* row = table + pos * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint64_t eq = (uint64_t)(babs == (uint8_t)(j + 1));
        fe_cmov(t.yplusx,  row[j].yplusx,  eq);
        fe_cmov(t.yminusx, row[j].yminusx, eq);
        fe_cmov(t.xy2d,    row[j].xy2d,    eq);
    }

    // Negate if b < 0: swap (y+x, y-x) and negate xy2d
    fe neg_ypx, neg_ymx, neg_xy2d;
    fe_copy(neg_ypx, t.yminusx);
    fe_copy(neg_ymx, t.yplusx);
    fe_neg(neg_xy2d, t.xy2d);
    fe_cmov(t.yplusx,  neg_ypx,  bneg);
    fe_cmov(t.yminusx, neg_ymx,  bneg);
    fe_cmov(t.xy2d,    neg_xy2d, bneg);
}

__device__ void ge_scalarmult_base(
    ge_p3& h,
    const uint8_t a[32],
    const ge_precomp* __restrict__ table
) {
    int8_t e[64];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        e[2 * i]     = (int8_t)(a[i] & 15u);
        e[2 * i + 1] = (int8_t)((a[i] >> 4) & 15u);
    }
    int8_t carry = 0;
    #pragma unroll
    for (int i = 0; i < 63; ++i) {
        e[i] += carry;
        carry = (int8_t)((e[i] + 8) >> 4);
        e[i] -= (int8_t)(carry << 4);
    }
    e[63] += carry;

    ge_p3_0(h);
    ge_p1p1 r;
    ge_precomp t;

    for (int i = 1; i < 64; i += 2) {
        select_precomp(t, table, i / 2, e[i]);
        ge_madd(r, h, t);
        ge_p1p1_to_p3(h, r);
    }

    ge_p2 s;
    ge_p3_dbl(r, h); ge_p1p1_to_p2(s, r);
    ge_p2_dbl(r, s); ge_p1p1_to_p2(s, r);
    ge_p2_dbl(r, s); ge_p1p1_to_p2(s, r);
    ge_p2_dbl(r, s); ge_p1p1_to_p3(h, r);

    for (int i = 0; i < 64; i += 2) {
        select_precomp(t, table, i / 2, e[i]);
        ge_madd(r, h, t);
        ge_p1p1_to_p3(h, r);
    }
}

__device__ __forceinline__ void ge_encode_with_invz(uint8_t pk[32], const fe& X, const fe& Y, const fe& recip) {
    fe x, y;
    fe_mul(x, X, recip);
    fe_mul(y, Y, recip);
    fe_to_bytes(pk, y);
    pk[31] ^= (uint8_t)(fe_is_negative(x) << 7);
}

// ============================================================================
// Base58Check Encoding & Pattern Matching on GPU
// ============================================================================

__device__ __forceinline__ int base58_encode_25(const uint8_t raw[25], char out[MAX_B58_LEN]) {
    // Convert 25 big-endian bytes into 7 big-endian uint32 words (28 bytes padded on left).
    uint32_t d[7];
    d[0] = (uint32_t)raw[0];
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        int o = 1 + i * 4;
        d[1 + i] = ((uint32_t)raw[o] << 24) |
                   ((uint32_t)raw[o + 1] << 16) |
                   ((uint32_t)raw[o + 2] << 8) |
                   ((uint32_t)raw[o + 3]);
    }

    int start = 0;
    while (start < 7 && d[start] == 0) ++start;

    char rev[MAX_B58_LEN];
    int len = 0;
    while (start < 7) {
        uint64_t rem = 0;
        for (int i = start; i < 7; ++i) {
            uint64_t cur = (rem << 32) | d[i];
            d[i] = (uint32_t)(cur / 58u);
            rem = cur % 58u;
        }
        rev[len++] = d_b58_alphabet[rem];
        while (start < 7 && d[start] == 0) ++start;
    }

    int zeros = 0;
    while (zeros < 25 && raw[zeros] == 0) ++zeros;
    for (int i = 0; i < zeros; ++i) rev[len++] = '1';

    for (int i = 0; i < len; ++i) {
        out[i] = rev[len - 1 - i];
    }
    return len;
}

__device__ __forceinline__ int cmp_bytes_21(const uint8_t a[21], const uint8_t b[21]) {
    #pragma unroll
    for (int i = 0; i < 21; ++i) {
        if (a[i] < b[i]) return -1;
        if (a[i] > b[i]) return 1;
    }
    return 0;
}

__device__ __forceinline__ int cmp_bytes_25(const uint8_t a[25], const uint8_t b[25]) {
    #pragma unroll
    for (int i = 0; i < 25; ++i) {
        if (a[i] < b[i]) return -1;
        if (a[i] > b[i]) return 1;
    }
    return 0;
}

__device__ __forceinline__ char to_lower_ascii(char c) {
    return (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c;
}

__device__ __forceinline__ bool eq_char(char a, char b, uint8_t ignore_case) {
    return ignore_case ? (to_lower_ascii(a) == to_lower_ascii(b)) : (a == b);
}

struct SearchParams {
    uint64_t base_seed_be[3]; // bytes 0..23 of wallet seed as big-endian u64s
    uint8_t  version;
    uint8_t  ignore_case;
    uint8_t  use_ranges;
    uint8_t  num_ranges;
    uint32_t prefix_len;
    uint32_t suffix_len;
    uint32_t contains_len;
    uint8_t  prefix[MAX_PAT_LEN];
    uint8_t  suffix[MAX_PAT_LEN];
    uint8_t  contains[MAX_PAT_LEN];
    uint8_t  range_lo[MAX_RANGES][25];
    uint8_t  range_hi[MAX_RANGES][25];
};

__device__ __forceinline__ bool match_payload_or_b58(
    const uint32_t h_words[5],
    const SearchParams& p
) {
    uint8_t payload[21];
    payload[0] = p.version;
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        payload[1 + 4 * i + 0] = (uint8_t)(h_words[i] >> 24);
        payload[1 + 4 * i + 1] = (uint8_t)(h_words[i] >> 16);
        payload[1 + 4 * i + 2] = (uint8_t)(h_words[i] >> 8);
        payload[1 + 4 * i + 3] = (uint8_t)(h_words[i]);
    }

    if (p.use_ranges) {
        // Fast path: check 21-byte prefix against precomputed 25-byte Base58 ranges BEFORE DoubleSHA!
        bool need_cs = false;
        for (int r = 0; r < p.num_ranges; ++r) {
            int c_lo = cmp_bytes_21(payload, p.range_lo[r]);
            int c_hi = cmp_bytes_21(payload, p.range_hi[r]);
            if (c_lo > 0 && c_hi < 0) {
                return true; // Strictly inside range regardless of 4-byte checksum!
            }
            if (c_lo >= 0 && c_hi <= 0) {
                need_cs = true;
            }
        }
        if (!need_cs) return false;

        // Only on exact 21-byte boundary do we compute DoubleSHA checksum.
        uint32_t cs = double_sha256_21_first_word(p.version, h_words);
        uint8_t raw[25];
        #pragma unroll
        for (int i = 0; i < 21; ++i) raw[i] = payload[i];
        raw[21] = (uint8_t)(cs >> 24);
        raw[22] = (uint8_t)(cs >> 16);
        raw[23] = (uint8_t)(cs >> 8);
        raw[24] = (uint8_t)(cs);

        for (int r = 0; r < p.num_ranges; ++r) {
            if (cmp_bytes_25(raw, p.range_lo[r]) >= 0 && cmp_bytes_25(raw, p.range_hi[r]) <= 0) {
                return true;
            }
        }
        return false;
    }

    // Full path (suffix / contains): compute checksum + Base58 encode.
    uint32_t cs = double_sha256_21_first_word(p.version, h_words);
    uint8_t raw[25];
    #pragma unroll
    for (int i = 0; i < 21; ++i) raw[i] = payload[i];
    raw[21] = (uint8_t)(cs >> 24);
    raw[22] = (uint8_t)(cs >> 16);
    raw[23] = (uint8_t)(cs >> 8);
    raw[24] = (uint8_t)(cs);

    char b58[MAX_B58_LEN];
    int len = base58_encode_25(raw, b58);

    if (p.prefix_len > 0) {
        if ((uint32_t)len < p.prefix_len) return false;
        for (uint32_t i = 0; i < p.prefix_len; ++i) {
            if (!eq_char(b58[i], (char)p.prefix[i], p.ignore_case)) return false;
        }
    }
    if (p.suffix_len > 0) {
        if ((uint32_t)len < p.suffix_len) return false;
        uint32_t off = (uint32_t)len - p.suffix_len;
        for (uint32_t i = 0; i < p.suffix_len; ++i) {
            if (!eq_char(b58[off + i], (char)p.suffix[i], p.ignore_case)) return false;
        }
    }
    if (p.contains_len > 0) {
        if ((uint32_t)len < p.contains_len) return false;
        bool found = false;
        uint32_t limit = (uint32_t)len - p.contains_len;
        for (uint32_t s = 0; s <= limit; ++s) {
            bool ok = true;
            for (uint32_t j = 0; j < p.contains_len; ++j) {
                if (!eq_char(b58[s + j], (char)p.contains[j], p.ignore_case)) {
                    ok = false;
                    break;
                }
            }
            if (ok) { found = true; break; }
        }
        if (!found) return false;
    }
    return true;
}

// ============================================================================
// Main Vanity Search Kernel (with per-thread Montgomery batch inversion)
// ============================================================================

__global__ void vanity_search_kernel(
    const ge_precomp* __restrict__ table,
    SearchParams params,
    uint64_t start_counter,
    uint64_t total_keys,
    uint64_t* out_counters,
    uint32_t max_hits,
    uint32_t* out_hit_count
) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;

    uint64_t seed_be[4];
    seed_be[0] = params.base_seed_be[0];
    seed_be[1] = params.base_seed_be[1];
    seed_be[2] = params.base_seed_be[2];

    for (uint64_t base = tid * BATCH_K; base < total_keys; base += stride * BATCH_K) {
        uint64_t rem = total_keys - base;
        int n = (rem >= BATCH_K) ? BATCH_K : (int)rem;

        fe xs[BATCH_K];
        fe ys[BATCH_K];
        fe zs[BATCH_K];
        uint64_t counters[BATCH_K];

        // Step 1: Compute BATCH_K Ed25519 points in projective coordinates.
        for (int k = 0; k < n; ++k) {
            uint64_t ctr = start_counter + base + (uint64_t)k;
            counters[k] = ctr;
            // Store counter as little-endian bytes [24..32] == big-endian u64 after bswap64.
            seed_be[3] = bswap64(ctr);

            uint8_t scalar[32];
            derive_clamped_scalar(seed_be, scalar);

            ge_p3 pt;
            ge_scalarmult_base(pt, scalar, table);
            xs[k] = pt.X;
            ys[k] = pt.Y;
            zs[k] = pt.Z;
        }

        // Step 2: Montgomery batch inversion of Z[0..n-1] (1 fe_invert per BATCH_K keys!).
        fe prefix[BATCH_K];
        prefix[0] = zs[0];
        for (int k = 1; k < n; ++k) {
            fe_mul(prefix[k], prefix[k - 1], zs[k]);
        }
        fe inv;
        fe_invert(inv, prefix[n - 1]);

        for (int k = n - 1; k >= 0; --k) {
            fe inv_z;
            if (k > 0) {
                fe_mul(inv_z, inv, prefix[k - 1]);
                fe_mul(inv, inv, zs[k]);
            } else {
                inv_z = inv;
            }

            uint8_t pk[32];
            ge_encode_with_invz(pk, xs[k], ys[k], inv_z);

            uint32_t h_words[8];
            sha256_32(pk, h_words);

            if (match_payload_or_b58(h_words, params)) {
                uint32_t slot = atomicAdd(out_hit_count, 1u);
                if (slot < max_hits) {
                    out_counters[slot] = counters[k];
                }
            }
        }
    }
}

__global__ void derive_one_kernel(
    const ge_precomp* __restrict__ table,
    uint64_t seed0, uint64_t seed1, uint64_t seed2, uint64_t seed3,
    uint8_t version,
    uint8_t out_pub[32],
    uint8_t out_hash[20],
    uint8_t out_b58[MAX_B58_LEN],
    uint32_t* out_b58_len
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint64_t seed_be[4] = { seed0, seed1, seed2, seed3 };
    uint8_t scalar[32];
    derive_clamped_scalar(seed_be, scalar);

    ge_p3 pt;
    ge_scalarmult_base(pt, scalar, table);
    fe inv_z;
    fe_invert(inv_z, pt.Z);
    ge_encode_with_invz(out_pub, pt.X, pt.Y, inv_z);

    uint32_t h[8];
    sha256_32(out_pub, h);
    uint8_t raw[25];
    raw[0] = version;
    for (int i = 0; i < 5; ++i) {
        out_hash[4 * i + 0] = raw[1 + 4 * i + 0] = (uint8_t)(h[i] >> 24);
        out_hash[4 * i + 1] = raw[1 + 4 * i + 1] = (uint8_t)(h[i] >> 16);
        out_hash[4 * i + 2] = raw[1 + 4 * i + 2] = (uint8_t)(h[i] >> 8);
        out_hash[4 * i + 3] = raw[1 + 4 * i + 3] = (uint8_t)(h[i]);
    }
    uint32_t cs = double_sha256_21_first_word(version, h);
    raw[21] = (uint8_t)(cs >> 24);
    raw[22] = (uint8_t)(cs >> 16);
    raw[23] = (uint8_t)(cs >> 8);
    raw[24] = (uint8_t)(cs);

    char b58[MAX_B58_LEN];
    int n = base58_encode_25(raw, b58);
    for (int i = 0; i < n; ++i) out_b58[i] = (uint8_t)b58[i];
    *out_b58_len = (uint32_t)n;
}

// ============================================================================
// Host Basepoint Table Builder
// ============================================================================

static void build_base_table_host(ge_precomp out[32][8], bool& curve_ok) {
    // RFC 8032 Ed25519 basepoint B (little-endian bytes)
    static const uint8_t bx_bytes[32] = {
        0x1a, 0xd5, 0x25, 0x8f, 0x60, 0x2d, 0x56, 0xc9,
        0xb2, 0xa7, 0x25, 0x95, 0x60, 0xc7, 0x2c, 0x69,
        0x5c, 0xdc, 0xd6, 0xfd, 0x31, 0xe2, 0xa4, 0xc0,
        0xfe, 0x53, 0x6e, 0xcd, 0xd3, 0x36, 0x69, 0x21
    };
    static const uint8_t by_bytes[32] = {
        0x58, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
        0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
        0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
        0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66
    };

    // d = -121665 / 121666 mod p
    fe num, den, den_inv, d, d2;
    fe_zero(num); num.v[0] = 121665ULL;
    fe_neg(num, num);
    fe_zero(den); den.v[0] = 121666ULL;
    fe_invert(den_inv, den);
    fe_mul(d, num, den_inv);
    fe_add(d2, d, d);

    ge_p3 B;
    fe_from_bytes(B.X, bx_bytes);
    fe_from_bytes(B.Y, by_bytes);
    fe_one(B.Z);
    fe_mul(B.T, B.X, B.Y);

    // Self-check curve equation: -x^2 + y^2 == 1 + d * x^2 * y^2 (mod p)
    {
        fe x2, y2, lhs, rhs, one;
        fe_sq(x2, B.X);
        fe_sq(y2, B.Y);
        fe_sub(lhs, y2, x2);
        fe_mul(rhs, x2, y2);
        fe_mul(rhs, rhs, d);
        fe_one(one);
        fe_add(rhs, rhs, one);
        uint8_t lb[32], rb[32];
        fe_to_bytes(lb, lhs);
        fe_to_bytes(rb, rhs);
        curve_ok = (memcmp(lb, rb, 32) == 0);
    }

    ge_p3 base = B;
    for (int i = 0; i < 32; ++i) {
        ge_p3 cur = base;
        for (int j = 0; j < 8; ++j) {
            fe inv_z, x, y, xy;
            fe_invert(inv_z, cur.Z);
            fe_mul(x, cur.X, inv_z);
            fe_mul(y, cur.Y, inv_z);
            fe_add(out[i][j].yplusx, y, x);
            fe_sub(out[i][j].yminusx, y, x);
            fe_mul(xy, x, y);
            fe_mul(out[i][j].xy2d, xy, d2);

            if (j < 7) {
                ge_p1p1 tmp;
                ge_add_p3(tmp, cur, base, d2);
                ge_p1p1_to_p3(cur, tmp);
            }
        }
        // base = 256 * base (8 doublings)
        ge_p1p1 tmp;
        ge_p2 p2;
        ge_p3_dbl(tmp, base); ge_p1p1_to_p2(p2, tmp);
        for (int k = 1; k < 7; ++k) {
            ge_p2_dbl(tmp, p2); ge_p1p1_to_p2(p2, tmp);
        }
        ge_p2_dbl(tmp, p2); ge_p1p1_to_p3(base, tmp);
    }
}

// ============================================================================
// C ABI Exports
// ============================================================================

static void set_err(char* buf, size_t len, const char* msg) {
    if (buf && len > 0) {
        snprintf(buf, len, "%s", msg);
    }
}

static uint64_t load_be64(const uint8_t* p) {
    return ((uint64_t)p[0] << 56) | ((uint64_t)p[1] << 48) |
           ((uint64_t)p[2] << 40) | ((uint64_t)p[3] << 32) |
           ((uint64_t)p[4] << 24) | ((uint64_t)p[5] << 16) |
           ((uint64_t)p[6] << 8)  | ((uint64_t)p[7]);
}

extern "C" {

int vyrion_cuda_init(
    int device_id,
    char* device_name_buf,
    size_t name_len,
    int* out_sms,
    int* out_major,
    int* out_minor,
    char* err_buf,
    size_t err_len
) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        set_err(err_buf, err_len, err != cudaSuccess ? cudaGetErrorString(err) : "no CUDA devices found");
        return -1;
    }
    if (device_id < 0 || device_id >= count) {
        set_err(err_buf, err_len, "invalid CUDA device index");
        return -2;
    }
    err = cudaSetDevice(device_id);
    if (err != cudaSuccess) {
        set_err(err_buf, err_len, cudaGetErrorString(err));
        return -3;
    }

    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, device_id);
    if (err != cudaSuccess) {
        set_err(err_buf, err_len, cudaGetErrorString(err));
        return -4;
    }
    if (device_name_buf && name_len > 0) snprintf(device_name_buf, name_len, "%s", prop.name);
    if (out_sms)   *out_sms = prop.multiProcessorCount;
    if (out_major) *out_major = prop.major;
    if (out_minor) *out_minor = prop.minor;

    bool curve_ok = false;
    static ge_precomp host_table[32][8];
    build_base_table_host(host_table, curve_ok);
    if (!curve_ok) {
        set_err(err_buf, err_len, "Ed25519 basepoint curve equation self-check failed");
        return -5;
    }

    if (d_base_table != nullptr) {
        cudaFree(d_base_table);
        d_base_table = nullptr;
    }
    err = cudaMalloc(&d_base_table, sizeof(host_table));
    if (err != cudaSuccess) {
        set_err(err_buf, err_len, cudaGetErrorString(err));
        return -6;
    }
    err = cudaMemcpy(d_base_table, host_table, sizeof(host_table), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        set_err(err_buf, err_len, cudaGetErrorString(err));
        cudaFree(d_base_table);
        d_base_table = nullptr;
        return -7;
    }
    return 0;
}

static uint64_t* g_d_counters = nullptr;
static uint32_t* g_d_hit_count = nullptr;
static uint32_t  g_max_hits_alloc = 0;

void vyrion_cuda_free(void) {
    if (d_base_table != nullptr) {
        cudaFree(d_base_table);
        d_base_table = nullptr;
    }
    if (g_d_counters != nullptr) {
        cudaFree(g_d_counters);
        g_d_counters = nullptr;
    }
    if (g_d_hit_count != nullptr) {
        cudaFree(g_d_hit_count);
        g_d_hit_count = nullptr;
    }
    g_max_hits_alloc = 0;
}

int vyrion_cuda_derive_one(
    const uint8_t wallet_seed[32],
    uint8_t version,
    uint8_t out_pub[32],
    uint8_t out_addr_hash[20],
    uint8_t out_addr_b58[MAX_B58_LEN],
    uint32_t* out_addr_len,
    char* err_buf,
    size_t err_len
) {
    if (d_base_table == nullptr) {
        set_err(err_buf, err_len, "CUDA backend not initialized");
        return -1;
    }

    uint8_t* d_pub = nullptr;
    uint8_t* d_hash = nullptr;
    uint8_t* d_b58 = nullptr;
    uint32_t* d_len = nullptr;
    cudaMalloc(&d_pub, 32);
    cudaMalloc(&d_hash, 20);
    cudaMalloc(&d_b58, MAX_B58_LEN);
    cudaMalloc(&d_len, sizeof(uint32_t));

    derive_one_kernel<<<1, 1>>>(
        d_base_table,
        load_be64(wallet_seed + 0),
        load_be64(wallet_seed + 8),
        load_be64(wallet_seed + 16),
        load_be64(wallet_seed + 24),
        version, d_pub, d_hash, d_b58, d_len
    );
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        set_err(err_buf, err_len, cudaGetErrorString(err));
        cudaFree(d_pub); cudaFree(d_hash); cudaFree(d_b58); cudaFree(d_len);
        return -2;
    }

    cudaMemcpy(out_pub, d_pub, 32, cudaMemcpyDeviceToHost);
    cudaMemcpy(out_addr_hash, d_hash, 20, cudaMemcpyDeviceToHost);
    cudaMemcpy(out_addr_b58, d_b58, MAX_B58_LEN, cudaMemcpyDeviceToHost);
    cudaMemcpy(out_addr_len, d_len, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaFree(d_pub); cudaFree(d_hash); cudaFree(d_b58); cudaFree(d_len);
    return 0;
}

int vyrion_cuda_search(
    const uint8_t base_seed[32],
    uint64_t start_counter,
    uint64_t batch_keys,
    uint32_t grid_blocks,
    uint32_t block_threads,
    uint8_t version,
    uint8_t ignore_case,
    const uint8_t* prefix, uint32_t prefix_len,
    const uint8_t* suffix, uint32_t suffix_len,
    const uint8_t* contains, uint32_t contains_len,
    const uint8_t* range_lo, const uint8_t* range_hi, uint32_t num_ranges,
    uint64_t* out_counters,
    uint32_t max_hits,
    uint32_t* out_hit_count,
    char* err_buf,
    size_t err_len
) {
    if (d_base_table == nullptr) {
        set_err(err_buf, err_len, "CUDA backend not initialized");
        return -1;
    }
    if (prefix_len > MAX_PAT_LEN || suffix_len > MAX_PAT_LEN || contains_len > MAX_PAT_LEN) {
        set_err(err_buf, err_len, "pattern too long");
        return -2;
    }
    if (num_ranges > MAX_RANGES) {
        set_err(err_buf, err_len, "too many numeric ranges");
        return -3;
    }

    if (g_max_hits_alloc < max_hits || g_d_counters == nullptr) {
        if (g_d_counters) cudaFree(g_d_counters);
        if (g_d_hit_count) cudaFree(g_d_hit_count);
        cudaError_t a1 = cudaMalloc(&g_d_counters, (size_t)max_hits * sizeof(uint64_t));
        cudaError_t a2 = cudaMalloc(&g_d_hit_count, sizeof(uint32_t));
        if (a1 != cudaSuccess || a2 != cudaSuccess) {
            set_err(err_buf, err_len, "failed to allocate GPU hit buffer");
            return -4;
        }
        g_max_hits_alloc = max_hits;
    }

    cudaMemset(g_d_hit_count, 0, sizeof(uint32_t));

    SearchParams p;
    memset(&p, 0, sizeof(p));
    p.base_seed_be[0] = load_be64(base_seed + 0);
    p.base_seed_be[1] = load_be64(base_seed + 8);
    p.base_seed_be[2] = load_be64(base_seed + 16);
    p.version = version;
    p.ignore_case = ignore_case;
    p.use_ranges = (num_ranges > 0) ? 1 : 0;
    p.num_ranges = (uint8_t)num_ranges;
    p.prefix_len = prefix_len;
    p.suffix_len = suffix_len;
    p.contains_len = contains_len;
    if (prefix_len > 0)   memcpy(p.prefix, prefix, prefix_len);
    if (suffix_len > 0)   memcpy(p.suffix, suffix, suffix_len);
    if (contains_len > 0) memcpy(p.contains, contains, contains_len);
    if (num_ranges > 0) {
        memcpy(p.range_lo, range_lo, (size_t)num_ranges * 25);
        memcpy(p.range_hi, range_hi, (size_t)num_ranges * 25);
    }

    vanity_search_kernel<<<grid_blocks, block_threads>>>(
        d_base_table, p, start_counter, batch_keys,
        g_d_counters, max_hits, g_d_hit_count
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        set_err(err_buf, err_len, cudaGetErrorString(err));
        return -5;
    }
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        set_err(err_buf, err_len, cudaGetErrorString(err));
        return -6;
    }

    uint32_t hits = 0;
    cudaMemcpy(&hits, g_d_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    if (hits > max_hits) hits = max_hits;
    if (hits > 0) {
        cudaMemcpy(out_counters, g_d_counters, (size_t)hits * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    }
    *out_hit_count = hits;
    return 0;
}

} // extern "C"
