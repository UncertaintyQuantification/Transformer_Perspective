// GPT-2 byte-level BPE tokenizer: the "gpt2" encoding of tiktoken (50,257 tokens), used by
// prepare_data_openwebtext.R to tokenize OpenWebText as nanoGPT's data/openwebtext/prepare.py
// does (enc.encode_ordinary(text), then the end-of-text token 50256 after every document).
//
// 1. Pre-tokenization follows tiktoken's pattern for gpt2 (r50k_pat_str)
//      '(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s
//    written out as a left-to-right scanner over Unicode code points. \p{L} (letters),
//    \p{N} (numbers) and \s (Unicode White_Space) come from gpt2_unicode_tables.h.
// 2. Every piece (its UTF-8 bytes) is encoded by tiktoken's byte-pair merge: the piece
//    itself if it is a token, otherwise starting from single bytes the adjacent pair whose
//    concatenation has the lowest rank (token id) is merged until no pair is a token.
// The ranks are the 50,256 byte strings of encoder.json (all tokens but <|endoftext|>).
#pragma once
#include <climits>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
#include "gpt2_unicode_tables.h"

namespace gpt2_bpe {

inline bool in_ranges(uint32_t c, const uint32_t (*r)[2], int count) {
  int lo = 0, hi = count - 1;
  while (lo <= hi) {
    const int mid = (lo + hi) / 2;
    if (c < r[mid][0]) hi = mid - 1;
    else if (c > r[mid][1]) lo = mid + 1;
    else return true;
  }
  return false;
}
inline bool is_letter(uint32_t c) {
  if (c < 128) return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
  return in_ranges(c, LETTER_RANGES, LETTER_RANGES_COUNT);
}
inline bool is_number(uint32_t c) {
  if (c < 128) return c >= '0' && c <= '9';
  return in_ranges(c, NUMBER_RANGES, NUMBER_RANGES_COUNT);
}
inline bool is_space(uint32_t c) {
  if (c < 128) return c == ' ' || (c >= 9 && c <= 13);
  return in_ranges(c, SPACE_RANGES, SPACE_RANGES_COUNT);
}
// [^\s\p{L}\p{N}]
inline bool is_other(uint32_t c) { return !is_space(c) && !is_letter(c) && !is_number(c); }

// Code points of a UTF-8 string with the byte offset where each starts (offsets has one
// more entry: the string length). An invalid byte becomes one code point 0xFFFD of length 1.
inline void decode_utf8(const std::string& s, std::vector<uint32_t>& cps, std::vector<size_t>& offsets) {
  cps.clear();
  offsets.clear();
  const size_t n = s.size();
  size_t i = 0;
  while (i < n) {
    const unsigned char b0 = (unsigned char)s[i];
    uint32_t cp = 0xFFFD;
    size_t len = 1;
    auto cont = [&](size_t k) { return i + k < n && (((unsigned char)s[i + k]) & 0xC0) == 0x80; };
    if (b0 < 0x80) {
      cp = b0;
    } else if ((b0 & 0xE0) == 0xC0 && cont(1)) {
      cp = ((b0 & 0x1Fu) << 6) | ((unsigned char)s[i + 1] & 0x3Fu);
      len = 2;
      if (cp < 0x80) { cp = 0xFFFD; len = 1; }
    } else if ((b0 & 0xF0) == 0xE0 && cont(1) && cont(2)) {
      cp = ((b0 & 0x0Fu) << 12) | (((unsigned char)s[i + 1] & 0x3Fu) << 6) | ((unsigned char)s[i + 2] & 0x3Fu);
      len = 3;
      if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) { cp = 0xFFFD; len = 1; }
    } else if ((b0 & 0xF8) == 0xF0 && cont(1) && cont(2) && cont(3)) {
      cp = ((b0 & 0x07u) << 18) | (((unsigned char)s[i + 1] & 0x3Fu) << 12) |
           (((unsigned char)s[i + 2] & 0x3Fu) << 6) | ((unsigned char)s[i + 3] & 0x3Fu);
      len = 4;
      if (cp < 0x10000 || cp > 0x10FFFF) { cp = 0xFFFD; len = 1; }
    }
    cps.push_back(cp);
    offsets.push_back(i);
    i += len;
  }
  offsets.push_back(n);
}

// Pieces of tiktoken's gpt2 pattern as [start, end) code point index pairs.
inline void pretokenize(const std::vector<uint32_t>& c, std::vector<std::pair<size_t, size_t>>& pieces) {
  pieces.clear();
  const size_t n = c.size();
  size_t i = 0;
  while (i < n) {
    const uint32_t c0 = c[i];
    // '(?:[sdmt]|ll|ve|re)
    if (c0 == '\'' && i + 1 < n) {
      const uint32_t c1 = c[i + 1];
      if (c1 == 's' || c1 == 'd' || c1 == 'm' || c1 == 't') { pieces.emplace_back(i, i + 2); i += 2; continue; }
      if (i + 2 < n) {
        const uint32_t c2 = c[i + 2];
        if ((c1 == 'l' && c2 == 'l') || (c1 == 'v' && c2 == 'e') || (c1 == 'r' && c2 == 'e')) {
          pieces.emplace_back(i, i + 3); i += 3; continue;
        }
      }
    }
    // ' ?\p{L}++', ' ?\p{N}++', ' ?[^\s\p{L}\p{N}]++' (the optional prefix is the ASCII space)
    bool (*classes[3])(uint32_t) = {is_letter, is_number, is_other};
    bool matched = false;
    for (int k = 0; k < 3 && !matched; ++k) {
      size_t j = i;
      if (c0 == ' ' && i + 1 < n && classes[k](c[i + 1])) j = i + 1;
      if (classes[k](c[j])) {
        size_t e = j;
        while (e < n && classes[k](c[e])) ++e;
        pieces.emplace_back(i, e);
        i = e;
        matched = true;
      }
    }
    if (matched) continue;
    // c0 is White_Space: '\s++$', then '\s+(?!\S)' (the run without its last character when
    // a non-space follows), then a single '\s'.
    size_t e = i;
    while (e < n && is_space(c[e])) ++e;
    if (e == n) { pieces.emplace_back(i, n); i = n; continue; }
    if (e - i >= 2) { pieces.emplace_back(i, e - 1); i = e - 1; continue; }
    pieces.emplace_back(i, i + 1);
    i += 1;
  }
}

struct Tokenizer {
  std::unordered_map<std::string, int> ranks;           // byte string -> token id
  std::unordered_map<std::string, std::vector<int>> cache;  // piece -> token ids
  size_t max_cache = 2000000;

  int rank(const std::string& piece, size_t a, size_t b) const {
    auto it = ranks.find(piece.substr(a, b - a));
    return it == ranks.end() ? INT_MAX : it->second;
  }

  // tiktoken's byte_pair_merge: parts holds the start of every current token plus two
  // sentinels; parts_rank[i] is the rank of merging tokens i and i + 1.
  void merge(const std::string& piece, std::vector<int>& out) const {
    const size_t len = piece.size();
    std::vector<size_t> start;
    std::vector<int> pr;
    start.reserve(len + 1);
    pr.reserve(len + 1);
    int min_rank = INT_MAX;
    size_t min_i = 0;
    for (size_t i = 0; i + 1 < len; ++i) {
      const int r = rank(piece, i, i + 2);
      if (r < min_rank) { min_rank = r; min_i = i; }
      start.push_back(i);
      pr.push_back(r);
    }
    start.push_back(len - 1); pr.push_back(INT_MAX);
    start.push_back(len); pr.push_back(INT_MAX);
    auto get_rank = [&](size_t i) {
      return i + 3 < start.size() ? rank(piece, start[i], start[i + 3]) : INT_MAX;
    };
    while (min_rank != INT_MAX) {
      const size_t i = min_i;
      if (i > 0) pr[i - 1] = get_rank(i - 1);
      pr[i] = get_rank(i);
      start.erase(start.begin() + i + 1);
      pr.erase(pr.begin() + i + 1);
      min_rank = INT_MAX;
      for (size_t k = 0; k + 1 < start.size(); ++k)
        if (pr[k] < min_rank) { min_rank = pr[k]; min_i = k; }
    }
    for (size_t k = 0; k + 1 < start.size(); ++k) out.push_back(rank(piece, start[k], start[k + 1]));
  }

  void encode_piece(const std::string& piece, std::vector<int>& out) {
    auto direct = ranks.find(piece);
    if (direct != ranks.end()) { out.push_back(direct->second); return; }
    auto hit = cache.find(piece);
    if (hit != cache.end()) { out.insert(out.end(), hit->second.begin(), hit->second.end()); return; }
    std::vector<int> ids;
    merge(piece, ids);
    if (cache.size() >= max_cache) cache.clear();
    cache.emplace(piece, ids);
    out.insert(out.end(), ids.begin(), ids.end());
  }

  // encode_ordinary: special-token text such as "<|endoftext|>" is ordinary text here.
  void encode(const std::string& text, std::vector<int>& out) {
    std::vector<uint32_t> cps;
    std::vector<size_t> off;
    std::vector<std::pair<size_t, size_t>> pieces;
    decode_utf8(text, cps, off);
    pretokenize(cps, pieces);
    for (const auto& p : pieces) encode_piece(text.substr(off[p.first], off[p.second] - off[p.first]), out);
  }
};

}  // namespace gpt2_bpe
