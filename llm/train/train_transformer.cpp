#include "../CppLLM.h"
#include <fstream>
#include <sstream>
#include <cmath>

void Transformer::transform_train(const int& train_count) {
    const std::string model_path = "/Users/dongdongie/CLionProjects/LLM_transformer/llm/trained_weight_english";
    std::random_device rd;
    std::mt19937 gen(rd());
    auto random_Mat = [&](int rows, int cols) {
        // Xavier-style limits reduce saturation and let us train with a smaller, safer LR.
        const float limit = std::sqrt(6.0f / static_cast<float>(rows + cols));
        std::uniform_real_distribution<float> dis(-limit, limit);
        Mat m(rows, flt_vec(cols));
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                m[i][j] = dis(gen);
        return m;
    };
    auto append_random_output_columns = [&](int old_cols, int new_cols) {
        const float limit = std::sqrt(6.0f / static_cast<float>(embedding_dim + new_cols));
        std::uniform_real_distribution<float> dis(-limit, limit);
        for (int row = 0; row < embedding_dim; row++) {
            weight_.out[row].resize(new_cols);
            for (int col = old_cols; col < new_cols; col++) {
                weight_.out[row][col] = dis(gen);
            }
        }
    };

    str_vec special_tokens = {"<sos>","<eos>","<pad>","<user>","<bot>","<unk>"};
    for (int i=0; i<special_tokens.size(); i++) {
        makeVocab(special_tokens[i], embedding_dim);
    }
    std::cout <<"special tokens : "<< special_tokens.size() << std::endl;
    str_vec sentence_data;
    auto append_training_pair = [&](const std::string& input_raw, const std::string& answer_raw) {
        if (input_raw.empty() || answer_raw.empty()) {
            return;
        }
        const std::string input = "<user> <sos> " + input_raw + " <eos> ";
        const std::string answer = "<bot> <sos> " + answer_raw + " <eos>";
        const std::string sentence = input + answer;
        sentence_data.push_back(sentence);
        str_vec tk = tokenize(sentence);
        for (const std::string& token : tk) {
            makeVocab(token, embedding_dim);
        }
    };

    const std::string train_data_path = "/Users/dongdongie/CLionProjects/LLM_transformer/llm/train_data.txt";
    std::ifstream data_file(train_data_path);
    if (!data_file.is_open()) {
        std::cout << "fail to open data file: " << train_data_path << "\n";
        return;
    }

    std::string line;
    while (std::getline(data_file, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }

        std::vector<std::string> fields;
        std::stringstream ss(line);
        std::string field;
        while (std::getline(ss, field, '\t')) {
            fields.push_back(field);
        }

        if (fields.size() >= 2) {
            append_training_pair(fields[0], fields[1]);
        }
    }

    std::cout <<"data : "<< sentence_data.size() << std::endl;
    std::cout<<"vocab size : "<<vocab_size<<std::endl;


    const bool output_shape_invalid =
        static_cast<int>(weight_.out.size()) != embedding_dim
        || (!weight_.out.empty() && static_cast<int>(weight_.out[0].size()) > vocab_size);
    if (output_shape_invalid) {
        weight_.out = random_Mat(embedding_dim, vocab_size);
    } else if (weight_.out.empty() || weight_.out[0].empty()) {
        weight_.out = random_Mat(embedding_dim, vocab_size);
    } else if (static_cast<int>(weight_.out[0].size()) < vocab_size) {
        const int old_vocab_size = static_cast<int>(weight_.out[0].size());
        append_random_output_columns(old_vocab_size, vocab_size);
        std::cout << "expanded output weight: " << old_vocab_size << " -> " << vocab_size << std::endl;
    } else {
        std::cout << "continue training with loaded output weight" << std::endl;
    }
    // The old 5e-3 step was large enough to blow up activations; 5e-4 is much stabler here.
    const float base_lr = 0.001;
    const float target_loss = 0.36
    ;

    std::vector<std::vector<int>> token_ids;
    int max_seq_len = 0;

    for (const std::string& s : sentence_data) {
        str_vec tk = tokenize(s);
        std::vector<int> ids;
        ids.reserve(tk.size());
        for (const std::string& token : tk) {
            ids.push_back(word2id[token]);
        }
        if (tk.size() > max_seq_len) {
            max_seq_len = static_cast<int>(tk.size());
        }
        token_ids.push_back(ids);
    }

    Mat pe = func.positional_encoding(max_seq_len, embedding_dim);

    const int sample_count = static_cast<int>(token_ids.size());
    for (int t=0;t<train_count;t++) {
        // Light decay helps later epochs settle without changing model dimensions.
        const float lr = base_lr / (1.0f + 0.1f * static_cast<float>(t));
        float total_loss = 0;
        for (int i=0;i<sample_count;i++) {
            //std::cout << t << "-" << float(i + 1) / float(sample_count) * 100.0f << "%" << std::endl;
            TransformerCache cache;
            const std::vector<int>& sample_ids = token_ids[i];
            const int seq_len = static_cast<int>(sample_ids.size());
            Mat X;
            X.reserve(seq_len);
            cache.ln1.reserve(seq_len);
            cache.ln2.reserve(seq_len);
            // Reuse pre-tokenized ids so the hot path avoids repeated hash-table lookups.
            cache.embedding.token_ids = sample_ids;
            for (int id : sample_ids) {
                X.push_back(embeddingtable[id]);
            }

            for (int j=0;j<seq_len;j++) {
                for (int p=0;p<embedding_dim;p++) {
                    X[j][p] += pe[j][p];
                }
            }
            //std::cout << X.size() << std::endl;
            cache.X_before_attn=X;

            Mat output = multiehead_attention(X,cache.attn);

            //std::cout << output.size() << std::endl;
            for (int j=0;j<seq_len;j++) {
                for (int p=0;p<X[j].size();p++) {
                    X[j][p]+=output[j][p];
                }
            }
            //std::cout<<-1<<std::endl;

            LayerNormCache reset;
            for (flt_vec &a: X) {
                a = func.layernorm(a, reset);
                cache.ln1.push_back(reset);
            }

            Mat ffn_out = FFN(X,cache.ffn);

            // residual
            for (int j=0;j<seq_len;j++) {
                for (int p=0;p<X[j].size();p++) {
                    X[j][p] += ffn_out[j][p];
                }
            }

            // norm
            for (flt_vec &a: X) {
                cache.ln2.push_back(reset);
                a = func.layernorm(a, cache.ln2.back());
            }

            cache.linear.X=X;

            Mat logits = func.matmul(X, weight_.out);
            Mat probs = func.softmax(logits);

            cache.softmax.probs=probs;

            float loss = 0;

            for (int t=0; t < seq_len-1; t++) {
                int target = sample_ids[t+1];
                // std::cout << probs[t][target] + 1e-6 << std::endl;
                loss += -log(probs[t][target] + 1e-6);
            }
            //std::cout <<"loss : "<< loss << std::endl;
            backward(cache,lr);
            total_loss += loss/float(seq_len-1);
        }
        float loss =total_loss/float(sample_count);
        std::cout <<"epoches : "<< t <<" loss : " << loss << std::endl;
        std::cout <<"목표치와 오차율 : "<< loss/target_loss << std::endl;
        if (loss < target_loss ) {break;}
    }

    // Persist the latest trained weights so the next run can load without retraining.
    save_model(model_path);
}
