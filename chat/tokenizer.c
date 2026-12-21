// Qwen byte-level BPE tokenizer.
//
// Encoding follows Hugging Face's Qwen2 tokenizer: the text is first split with Qwen's pre-tokenizer pattern
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N} | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+
//   | \s+(?!\S) | \s+
// (tried in that order at each position), then each piece's bytes are merged pairwise by merge rank.
// Unicode classes are approximated for the scripts a chat in Latin languages needs: letters are ASCII letters
// plus everything outside ASCII except punctuation, symbol and space blocks; numbers are ASCII digits and the
// Latin-1 superscripts / fractions.

#include "tokenizer.h"

#include <stdlib.h>
#include <string.h>

static uint32_t rd32(const uint8_t* p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }

static int hexval(uint8_t c) {
    return c >= '0' && c <= '9' ? c - '0' : c >= 'A' && c <= 'F' ? c - 'A' + 10 : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
}


int tok_load(Tokenizer* t, const uint8_t* data, size_t size) {
    if (size < 12 + 1024 || memcmp(data, "PTOK", 4)) return -1;
    memset(t, 0, sizeof(*t));
    t->n_vocab = rd32(data + 4);
    t->n_merges = rd32(data + 8);
    t->byte_id = (const uint32_t*)(data + 12);
    const uint8_t* p = data + 12 + 1024;
    t->raw = malloc(sizeof(*t->raw) * t->n_vocab);
    t->raw_len = malloc(sizeof(*t->raw_len) * t->n_vocab);
    t->special = malloc(t->n_vocab);
    for (uint32_t i = 0; i < t->n_vocab; i++) {
        t->special[i] = p[0];
        t->raw_len[i] = (uint16_t)(p[1] | p[2] << 8);
        t->raw[i] = p + 3;
        p += 3 + t->raw_len[i];
    }
    uint32_t cap = 1;
    while (cap < t->n_merges * 2) cap <<= 1;
    t->mask = cap - 1;
    t->keys = calloc(cap, sizeof(uint64_t));
    t->rank = malloc(cap * sizeof(uint32_t));
    t->merged = malloc(cap * sizeof(uint32_t));
    for (uint32_t r = 0; r < t->n_merges; r++, p += 12) {
        uint64_t key = ((uint64_t)rd32(p) << 32 | rd32(p + 4)) + 1;
        uint32_t h = (uint32_t)(key * 0x9E3779B97F4A7C15ull >> 40) & t->mask;
        while (t->keys[h] && t->keys[h] != key) h = (h + 1) & t->mask;
        if (!t->keys[h]) {
            t->keys[h] = key;
            t->rank[h] = r;
            t->merged[h] = rd32(p + 8);
        }
    }
    // character level: a byte table of 0xFFFFFFFE / 0xFFFFFFFF instead of 256 token ids
    t->spm = t->byte_id[0] >= 0xFFFFFFFEu ? (t->byte_id[0] == 0xFFFFFFFFu ? 1 : 2) : 0;
    if (t->spm) {
        uint32_t cap = 1;
        while (cap < t->n_vocab * 2) cap <<= 1;
        t->cmask = cap - 1;
        t->ckeys = calloc(cap, sizeof(uint64_t));
        t->cids = malloc(cap * sizeof(uint32_t));
        for (uint32_t i = 0; i < t->n_vocab; i++) {
            uint64_t h = 0xCBF29CE484222325ull ^ (uint64_t)t->raw_len[i];
            for (uint32_t k = 0; k < t->raw_len[i]; k++) h = (h ^ t->raw[i][k]) * 0x100000001B3ull;
            uint64_t key = (h << 32 | t->raw_len[i]) + 1;
            uint32_t at = (uint32_t)(h >> 40) & t->cmask;
            while (t->ckeys[at] && t->ckeys[at] != key) at = (at + 1) & t->cmask;
            if (!t->ckeys[at]) t->ckeys[at] = key, t->cids[at] = i;   // (the lower id wins a collision of bytes)
        }
        t->unk = 0;
        for (int b = 0; b < 256; b++) t->bf[b] = 0xFFFFFFFFu;
        for (uint32_t i = 0; i < t->n_vocab; i++) {
            if (t->raw_len[i] == 5 && !memcmp(t->raw[i], "<unk>", 5)) t->unk = i;
            // "<0x61>": byte fallback, one token a byte of a character the vocabulary does not hold
            if (t->raw_len[i] == 6 && !memcmp(t->raw[i], "<0x", 3) && t->raw[i][5] == '>') {
                int hi = hexval(t->raw[i][3]), lo = hexval(t->raw[i][4]);
                if (hi >= 0 && lo >= 0) t->bf[hi * 16 + lo] = i;   // (the first one wins, as in the vocabulary)
            }
        }
    }
    return (size_t)(p - data) == size ? 0 : -2;
}

// The id of the token whose bytes are exactly these (a character of the text, or "▁").
static uint32_t char_id(const Tokenizer* t, const uint8_t* s, int n) {
    uint64_t h = 0xCBF29CE484222325ull ^ (uint64_t)n;
    for (int k = 0; k < n; k++) h = (h ^ s[k]) * 0x100000001B3ull;
    uint64_t key = (h << 32 | (uint64_t)n) + 1;
    uint32_t at = (uint32_t)(h >> 40) & t->cmask;
    while (t->ckeys[at]) {
        if (t->ckeys[at] == key) return t->cids[at];
        at = (at + 1) & t->cmask;
    }
    return t->unk;
}

static int find_merge(const Tokenizer* t, uint32_t a, uint32_t b, uint32_t* merged) {
    uint64_t key = ((uint64_t)a << 32 | b) + 1;
    uint32_t h = (uint32_t)(key * 0x9E3779B97F4A7C15ull >> 40) & t->mask;
    while (t->keys[h]) {
        if (t->keys[h] == key) {
            *merged = t->merged[h];
            return (int)t->rank[h];
        }
        h = (h + 1) & t->mask;
    }
    return -1;
}

// ---- Unicode helpers -------------------------------------------------------------------------------------------

static uint32_t next_cp(const uint8_t* s, int n, int i, int* len) {
    uint8_t c = s[i];
    int l = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
    if (i + l > n) l = 1;
    uint32_t cp = l == 1 ? c : l == 2 ? c & 0x1F : l == 3 ? c & 0x0F : c & 0x07;
    for (int k = 1; k < l; k++) cp = cp << 6 | (s[i + k] & 0x3F);
    *len = l;
    return cp;
}

static int is_space(uint32_t c) {
    return c == ' ' || (c >= 9 && c <= 13) || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
           c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

static int is_num(uint32_t c) {
    return (c >= '0' && c <= '9') || c == 0xB2 || c == 0xB3 || c == 0xB9 || (c >= 0xBC && c <= 0xBE);
}

static int is_letter(uint32_t c) {
    if (c < 0x80) return (c | 32) >= 'a' && (c | 32) <= 'z';
    if (c < 0xC0) return c == 0xAA || c == 0xB5 || c == 0xBA;
    if (c == 0xD7 || c == 0xF7) return 0;
    if (is_space(c) || is_num(c)) return 0;
    if ((c >= 0x2000 && c <= 0x2BFF) || (c >= 0x3000 && c <= 0x303F) || (c >= 0xFE30 && c <= 0xFE4F) ||
        (c >= 0xFF00 && c <= 0xFF20) || (c >= 0xFF3B && c <= 0xFF40) || (c >= 0xFF5B && c <= 0xFF65) ||
        (c >= 0x1F000 && c <= 0x1FAFF) || (c >= 0xE000 && c <= 0xF8FF) || c == 0xFFFD)
        return 0;
    return 1;
}

// Length in bytes of the pre-token starting at byte i.
static int pretoken(const uint8_t* s, int n, int i) {
    int l0, l1;
    uint32_t c = next_cp(s, n, i, &l0);

    // 1. contractions 's 't 're 've 'm 'll 'd (case-insensitive)
    if (c == '\'' && i + 1 < n) {
        static const char* suf[] = {"s", "t", "re", "ve", "m", "ll", "d"};
        for (int k = 0; k < 7; k++) {
            int m = (int)strlen(suf[k]);
            if (i + 1 + m <= n) {
                int ok = 1;
                for (int j = 0; j < m; j++)
                    if ((s[i + 1 + j] | 32) != suf[k][j]) ok = 0;
                if (ok) return 1 + m;
            }
        }
    }
    // 2. [^\r\n\p{L}\p{N}]?\p{L}+
    {
        int j = i;
        if (!is_letter(c) && c != '\r' && c != '\n' && !is_num(c) && i + l0 < n) {
            uint32_t c2 = next_cp(s, n, i + l0, &l1);
            if (is_letter(c2)) j = i + l0;
        }
        int k = j;
        while (k < n) {
            uint32_t ck = next_cp(s, n, k, &l1);
            if (!is_letter(ck)) break;
            k += l1;
        }
        if (k > j) return k - i;
    }
    // 3. \p{N}
    if (is_num(c)) return l0;
    // 4. ' '?[^\s\p{L}\p{N}]+[\r\n]*
    {
        int j = i;
        if (c == ' ') j += 1;
        int k = j;
        while (k < n) {
            uint32_t ck = next_cp(s, n, k, &l1);
            if (is_space(ck) || is_letter(ck) || is_num(ck)) break;
            k += l1;
        }
        if (k > j) {
            while (k < n && (s[k] == '\r' || s[k] == '\n')) k++;
            return k - i;
        }
    }
    // whitespace run starting here
    int end = i, last_nl = -1;
    while (end < n) {
        uint32_t ce = next_cp(s, n, end, &l1);
        if (!is_space(ce)) break;
        if (ce == '\r' || ce == '\n') last_nl = end + l1;
        end += l1;
    }
    // 5. \s*[\r\n]+
    if (last_nl > i) return last_nl - i;
    // 6. \s+(?!\S): whole run at the end of the text, else all but its last character
    if (end > i) {
        if (end == n) return end - i;
        int k = i, prev = i;
        while (k < end) {
            prev = k;
            next_cp(s, n, k, &l1);
            k += l1;
        }
        if (prev > i) return prev - i;
        return end - i;   // 7. \s+ (a single whitespace character)
    }
    return l0;
}

// The merges over a run of ids (the same loop for both kinds of vocabulary).
static int bpe_ids(const Tokenizer* t, uint32_t* buf, int len, uint32_t* out, int max) {
    for (;;) {
        int best = -1, best_i = -1;
        uint32_t best_id = 0, m;
        for (int i = 0; i + 1 < len; i++) {
            int r = find_merge(t, buf[i], buf[i + 1], &m);
            if (r >= 0 && (best < 0 || r < best)) {
                best = r;
                best_i = i;
                best_id = m;
            }
        }
        if (best < 0) break;
        buf[best_i] = best_id;
        memmove(buf + best_i + 1, buf + best_i + 2, (len - best_i - 2) * sizeof(uint32_t));
        len--;
    }
    if (len > max) len = max;
    memcpy(out, buf, len * sizeof(uint32_t));
    return len;
}

static int bpe(const Tokenizer* t, const uint8_t* s, int n, uint32_t* out, int max) {
    uint32_t buf[512];
    if (n > 512) n = 512;
    for (int i = 0; i < n; i++) buf[i] = t->byte_id[s[i]];
    return bpe_ids(t, buf, n, out, max);
}

// Character level: the metaspace rule (a space is the "▁" token, and the text starts with one), then the merges over
// the characters. No pre-tokenizer: a SentencePiece vocabulary is merged across whole words.
#define SPM_BAR 3
static int bpe_spm(const Tokenizer* t, const uint8_t* s, int n, uint32_t* out, int max) {
    static const uint8_t bar[SPM_BAR] = {0xE2, 0x96, 0x81};
    uint32_t buf[1024];
    int len = 0;
    // prepend_scheme "first": a "▁" in front unless the text already starts with one (a space becomes one)
    int has_bar = (n >= SPM_BAR && !memcmp(s, bar, SPM_BAR)) || (n >= 1 && s[0] == ' ');
    if (t->spm == 1 && !has_bar) buf[len++] = char_id(t, bar, SPM_BAR);
    for (int i = 0; i < n && len < 1024;) {
        int l = 1;
        if (s[i] >= 0xF0) l = 4;
        else if (s[i] >= 0xE0) l = 3;
        else if (s[i] >= 0xC0) l = 2;
        if (i + l > n) break;
        uint32_t id = (l == 1 && s[i] == ' ') ? char_id(t, bar, SPM_BAR) : char_id(t, s + i, l);
        if (id == t->unk && !(l == 1 && s[i] == ' ')) {   // not in the vocabulary: its bytes' <0xNN> tokens
            int known = 1;
            for (int k = 0; k < l; k++) known &= t->bf[s[i + k]] != 0xFFFFFFFFu;
            if (known && len + l < 1024) {
                for (int k = 0; k < l; k++) buf[len++] = t->bf[s[i + k]];
                i += l;
                continue;
            }
        }
        buf[len++] = id;
        i += l;
    }
    return bpe_ids(t, buf, len, out, max);
}

int tok_encode(const Tokenizer* t, const char* utf8, uint32_t* out, int max) {
    const uint8_t* s = (const uint8_t*)utf8;
    int n = (int)strlen(utf8), i = 0, count = 0;
    if (t->spm) return bpe_spm(t, s, n, out, max);
    while (i < n && count < max) {
        int l = pretoken(s, n, i);
        count += bpe(t, s + i, l, out + count, max - count);
        i += l;
    }
    return count;
}

void tok_free(Tokenizer* t) {
    free(t->raw), free(t->raw_len), free(t->special), free(t->keys), free(t->rank), free(t->merged);
    free(t->ckeys), free(t->cids);
    memset(t, 0, sizeof(*t));
}

int tok_find(const Tokenizer* t, const char* text) {
    size_t n = strlen(text);
    for (uint32_t i = 0; i < t->n_vocab; i++)
        if (t->raw_len[i] == n && !memcmp(t->raw[i], text, n)) return (int)i;
    return -1;
}

// (a character-level vocabulary writes a space as "▁": decoding turns it back into one, in a buffer of ours)
static uint8_t piece_buf[4096];

int tok_piece(const Tokenizer* t, uint32_t id, const uint8_t** bytes) {
    if (id >= t->n_vocab || t->special[id]) return 0;
    *bytes = t->raw[id];
    if (!t->spm) return t->raw_len[id];
    if (t->raw_len[id] == 6 && !memcmp(t->raw[id], "<0x", 3)) {   // a byte fallback token: that byte
        int hi = hexval(t->raw[id][3]), lo = hexval(t->raw[id][4]);
        if (hi >= 0 && lo >= 0 && t->raw[id][5] == '>') {
            piece_buf[0] = (uint8_t)(hi * 16 + lo);
            *bytes = piece_buf;
            return 1;
        }
    }
    int n = 0;
    for (uint32_t i = 0; i < t->raw_len[id] && n + 1 < (int)sizeof(piece_buf); i++) {
        if (i + 2 < t->raw_len[id] && t->raw[id][i] == 0xE2 && t->raw[id][i + 1] == 0x96 && t->raw[id][i + 2] == 0x81) {
            piece_buf[n++] = ' ';
            i += 2;
        } else {
            piece_buf[n++] = t->raw[id][i];
        }
    }
    *bytes = piece_buf;
    return n;
}
