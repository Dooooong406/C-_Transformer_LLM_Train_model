#include "CppLLM.h"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace {
bool is_blocked_generation_token(const std::string& token) {
    return token == "<user>"
        || token == "<bot>"
        || token == "<sos>"
        || token == "<pad>"
        || token == "<unk>";
}

bool has_non_ascii_text(const std::string& text) {
    for (unsigned char c : text) {
        if (c >= 128) {
            return true;
        }
    }
    return false;
}
}

void Transformer::answer(std::string &sentence) {
    if (embeddingtable.empty() || weight_.out.empty() || id2word.empty() || word2id.empty()) {
        std::cout << "\nbot : 모델이 준비되지 않았습니다. 먼저 학습 또는 로드를 확인해 주세요.\n";
        return;
    }
    const auto unk_it = word2id.find("<unk>");
    if (unk_it == word2id.end()) {
        std::cout << "\nbot : 어휘 사전이 불완전합니다(<unk> 없음). 모델을 다시 학습해 주세요.\n";
        return;
    }

    if (has_non_ascii_text(sentence)) {
        std::cout << "\nbot : This model is trained for English conversation only.\n";
        return;
    }

    std::cout << std::endl << "bot : ";
    // Match the training pattern so generation starts from the bot role instead of free-running.
    sentence = "<user> <sos> " + sentence + " <eos> <bot> <sos>";
    str_vec sen = tokenize(sentence);
    // Keep generation focused on the recent dialog instead of diluting attention over old turns.
    const int max_context_tokens = 48;
    if (sen.size() > max_context_tokens) {
        sen.erase(sen.begin(), sen.end() - max_context_tokens);
    }

    Mat pe = func.positional_encoding(static_cast<int>(sen.size()) + 64, embedding_dim);
    const int max_generated_tokens = 24;
    const float repetition_penalty = 1.35f;
    const int repetition_window = 32;

    for (int step = 0; step < max_generated_tokens; step++) {
        for (std::string &token : sen) {
            if (word2id.find(token) == word2id.end()) {
                token = "<unk>";
            }
        }

        Mat X;
        for (int j = 0; j < sen.size(); j++) {
            const int token_id = word2id[sen[j]];
            if (token_id < 0 || token_id >= static_cast<int>(embeddingtable.size())) {
                std::cout << "\n[warn] invalid token id detected. stop generation.\n";
                return;
            }
            flt_vec row = embeddingtable[token_id];
            for (int p = 0; p < embedding_dim; p++) {
                row[p] += pe[j][p];
            }
            X.push_back(row);
        }
        if (X.empty()) {
            break;
        }

        AttentionCache attn_cache;
        Mat output = multiehead_attention(X, attn_cache);

        for (int j = 0; j < X.size(); j++) {
            for (int p = 0; p < X[j].size(); p++) {
                X[j][p] += output[j][p];
            }
        }

        for (flt_vec &row : X) {
            LayerNormCache cache;
            row = func.layernorm(row, cache);
        }

        FFNCache ffn_cache;
        Mat ffn_out = FFN(X, ffn_cache);

        for (int j = 0; j < X.size(); j++) {
            for (int p = 0; p < X[j].size(); p++) {
                X[j][p] += ffn_out[j][p];
            }
        }

        for (flt_vec &row : X) {
            LayerNormCache cache;
            row = func.layernorm(row, cache);
        }

        Mat logits = func.matmul(X, weight_.out);
        if (logits.empty() || logits.back().empty()) {
            break;
        }
        flt_vec next_logits = logits.back();
        // Penalize recently used tokens so the decoder is less likely to loop on stock phrases.
        const int recent_begin = std::max(0, static_cast<int>(sen.size()) - repetition_window);
        for (int idx = recent_begin; idx < sen.size(); idx++) {
            const auto token_it = word2id.find(sen[idx]);
            if (token_it == word2id.end()) {
                continue;
            }
            const int token_id = token_it->second;
            if (sen[idx] == "<user>" || sen[idx] == "<bot>" || sen[idx] == "<sos>" || sen[idx] == "<eos>") {
                continue;
            }
            if (next_logits[token_id] > 0.0f) {
                next_logits[token_id] /= repetition_penalty;
            } else {
                next_logits[token_id] *= repetition_penalty;
            }
        }

        for (int token_id = 0; token_id < id2word.size(); token_id++) {
            if (is_blocked_generation_token(id2word[token_id])) {
                next_logits[token_id] = -1e9f;
            }
        }

        int max_index = 0;
        float max_logit = next_logits[0];
        for (int token_id = 1; token_id < next_logits.size(); token_id++) {
            if (next_logits[token_id] > max_logit) {
                max_logit = next_logits[token_id];
                max_index = token_id;
            }
        }
        std::string next_word = id2word[max_index];
        sen.push_back(next_word);

        if (next_word == "<eos>") {
            break;
        }
        std::cout << next_word << " ";
    }

    std::cout << std::endl;
}
