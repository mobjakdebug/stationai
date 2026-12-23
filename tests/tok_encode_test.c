// chat/tokenizer.c: the two kinds of tokenizer.bin, encoded the way pc/ptok.py does it (no console, no GPU).
//
//   gcc -std=gnu99 -I chat tests/tok_encode_test.c chat/tokenizer.c -o build/tok_encode_test && build/tok_encode_test
//
// The files are built here, in memory, in the PTOK format (pc/ptok.py): "PTOK", n_vocab, n_merges, 256 byte ids, the
// tokens (special, length, bytes), then the merges (a, b, merged).

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tokenizer.h"

static uint8_t buf[1 << 20];
static size_t at;

static void u32(uint32_t v) { memcpy(buf + at, &v, 4), at += 4; }
static void tok(uint8_t special, const char* bytes, int n) {
    buf[at++] = special, buf[at++] = (uint8_t)n, buf[at++] = (uint8_t)(n >> 8);
    memcpy(buf + at, bytes, n), at += n;
}
static void merge(uint32_t a, uint32_t b, uint32_t m) { u32(a), u32(b), u32(m); }

// a GPT-2/Qwen byte-level vocabulary: every byte, plus "ab" (256) from the merge "a b"
static size_t byte_level(void) {
    at = 0;
    memcpy(buf, "PTOK", 4), at = 4;
    char one[1];
    (void)one;
    u32(257), u32(1);
    for (int b = 0; b < 256; b++) u32((uint32_t)b);             // byte_id: the identity
    for (int b = 0; b < 256; b++) {
        char c = (char)b;
        tok(0, &c, 1);
    }
    tok(0, "ab", 2);
    merge('a', 'b', 256);
    return at;
}

// a metaspace vocabulary (Nanbeige's shape): "▁" 0, "a" 1, "b" 2, "▁a" 3, "ab" 4, "<unk>" 5, "<|im_start|>" 6,
// then the byte fallback tokens "<0x00>" .. "<0xFF>" at 7 + byte
static size_t metaspace(void) {
    at = 0;
    memcpy(buf, "PTOK", 4), at = 4;
    u32(7 + 256), u32(2);
    for (int b = 0; b < 256; b++) u32(0xFFFFFFFFu);             // character level, with the metaspace prefix
    tok(0, "\xE2\x96\x81", 3);                                   // ▁ = E2 96 81
    tok(0, "a", 1);
    tok(0, "b", 1);
    tok(0, "\xE2\x96\x81" "a", 4);
    tok(0, "ab", 2);
    tok(0, "<unk>", 5);
    tok(1, "<|im_start|>", 12);
    for (int b = 0; b < 256; b++) {                              // <0xNN>
        char hex[7];
        const char* digs = "0123456789ABCDEF";
        memcpy(hex, "<0x", 3), hex[3] = digs[b >> 4], hex[4] = digs[b & 15], hex[5] = '>', hex[6] = 0;
        tok(0, hex, 6);
    }
    merge(0, 1, 3);                                              // ▁ a -> ▁a
    merge(1, 2, 4);                                              // a b -> ab
    return at;
}

static int fails;

static void want(const char* what, const char* text, const uint32_t* ids, int n) {
    Tokenizer t;
    uint32_t out[64];
    if (tok_load(&t, buf, at)) {
        printf("  %s: tok_load failed\n", what);
        fails++;
        return;
    }
    int got = tok_encode(&t, text, out, 64);
    int ok = got == n && !memcmp(out, ids, n * sizeof(uint32_t));
    tok_free(&t);
    printf("  %s: %-14s -> %d ids (%s)\n", what, text[0] == '\n' ? "\\n" : text, got, ok ? "ok" : "WRONG");
    if (!ok) {
        for (int i = 0; i < got; i++) printf("    got %u\n", out[i]);
        for (int i = 0; i < n; i++) printf("    want %u\n", ids[i]);
        fails++;
    }
}

int main(void) {
    printf("byte level (Qwen)\n");
    byte_level();
    {
        const uint32_t ab[] = {256}, a[] = {97}, hello[] = {104, 101, 108, 108, 111};
        want("byte level", "ab", ab, 1);
        want("byte level", "a", a, 1);
        want("byte level", "hello", hello, 5);
    }

    printf("character level (metaspace)\n");
    metaspace();
    {
        const uint32_t ab[] = {3, 2}, space_a[] = {3}, e_acute[] = {0, 7 + 0xC3, 7 + 0xA9};
        want("metaspace", "ab", ab, 2);
        want("metaspace", " a", space_a, 1);          // prepend_scheme "first": no second "▁"
        want("metaspace", "\xC3\xA9", e_acute, 3);     // a character it lacks: byte fallback
    }
    {   // decoding: a space is written "▁" in the vocabulary, and comes back as a space
        Tokenizer t;
        const uint8_t* b;
        tok_load(&t, buf, at);
        int len = (int)t.n_vocab;
        int bad = 0;
        for (int i = 0; i < len; i++) {
            if (t.raw_len[i] == 3 && !memcmp(t.raw[i], "\xE2\x96\x81", 3)) {
                int nb = tok_piece(&t, (uint32_t)i, &b);
                bad = !(nb == 1 && b[0] == ' ');
            }
        }
        printf("  decode ▁ -> space: %s\n", bad == 0 ? "ok" : "WRONG");
        fails += bad != 0;
        {   // a byte fallback token decodes to its byte
            const uint8_t* bb;
            int nb = tok_piece(&t, (uint32_t)(7 + 0x41), &bb);
            int ok = nb == 1 && bb[0] == 'A';
            printf("  decode <0x41> -> A: %s\n", ok ? "ok" : "WRONG");
            fails += !ok;
        }
        int id = tok_find(&t, "<|im_start|>");
        printf("  tok_find(<|im_start|>) = %d (%s)\n", id, id == 6 ? "ok" : "WRONG");
        fails += id != 6;
        tok_free(&t);
    }
    printf(fails ? "tok_encode_test: FAILED\n" : "tok_encode_test: ok\n");
    return fails ? 1 : 0;
}
