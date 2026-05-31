//
// Created by dongdongie on 26. 3. 22..
//

#include "../CppLLM.h"
#include<sstream>

namespace {
const std::unordered_set<std::string> kKoreanChatStopwords = {
    "음", "어", "아", "오", "엇", "흠", "음...", "어...", "아...",
    "그", "저", "뭐", "뭔가", "약간", "좀", "진짜", "막", "그냥",
    "네", "응", "예", "아니", "근데", "그리고", "그래서"
};
}

void replace_all(std::string& str, const std::string& from, const std::string& to) {
    size_t start_pos = 0;
    while ((start_pos = str.find(from, start_pos)) != std::string::npos) {
        str.replace(start_pos, from.length(), to);
        start_pos += to.length();
    }
}

bool Transformer::should_filter_token(const std::string& token) const {
    if (!use_stopword_filter_) {
        return false;
    }
    if (token == "<sos>" || token == "<eos>" || token == "<user>" || token == "<bot>" || token == "<unk>") {
        return false;
    }

    // Only filter standalone Korean filler words; removing particles would break generation badly.
    return kKoreanChatStopwords.find(token) != kKoreanChatStopwords.end();
}

str_vec Transformer::tokenize(std::string str) {

    replace_all(str, ".", " . ");
    replace_all(str, "?", " ? ");
    replace_all(str, "!", " ! ");
    replace_all(str, ",", " , ");
    replace_all(str, "。", " 。 ");
    replace_all(str, "？", " ？ ");
    replace_all(str, "！", " ！ ");
    replace_all(str, "'m", "  am ");

    std::stringstream ss(str);
    std::string word;
    str_vec tokens;
    tokens.reserve(str.size() / 2);

    while (ss >> word) {
        for (char& c : word)
            c = std::tolower(c);
        if (should_filter_token(word)) {
            continue;
        }
        tokens.push_back(word);
    }

    return tokens;
}

void Transformer::makeVocab(const std::string& word , const int& embed_dim) {
    if (word2id.find(word) != word2id.end()) {
        return;
    }
    else {
        word2id[word] = vocab_size++;
        id2word.push_back(word);
        makeEmbeddingtable(embed_dim);
        return;
    }
}

void Transformer::makeEmbeddingtable(const int& embed_dim) {
    static std::mt19937 gen(std::random_device{}());
    // Keep embeddings in a small variance band so early attention scores stay stable.
    const float limit = std::sqrt(3.0f / static_cast<float>(embed_dim));
    std::uniform_real_distribution<float> dis(-limit, limit);

    flt_vec tb(embed_dim);
    for (int i = 0; i < embed_dim; i++) {
        tb[i] = dis(gen);
    }
    embeddingtable.push_back(tb);
}
