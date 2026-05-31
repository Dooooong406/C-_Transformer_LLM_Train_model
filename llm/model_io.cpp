#include "CppLLM.h"
#include <limits>

void Transformer::write_matrix(std::ofstream& out, const Mat& matrix) const {
    out << matrix.size() << ' ';
    out << (matrix.empty() ? 0 : matrix[0].size()) << '\n';
    for (const flt_vec& row : matrix) {
        for (float value : row) {
            out << value << ' ';
        }
        out << '\n';
    }
}

bool Transformer::read_matrix(std::ifstream& in, Mat& matrix) {
    int rows = 0;
    int cols = 0;
    if (!(in >> rows >> cols)) {
        return false;
    }

    matrix.assign(rows, flt_vec(cols, 0.0f));
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            if (!(in >> matrix[i][j])) {
                return false;
            }
        }
    }
    return true;
}

void Transformer::save_model(const std::string& path) const {
    std::ofstream out(path);
    if (!out.is_open()) {
        std::cout << "fail to open model file for write\n";
        return;
    }

    out << embedding_dim << ' ' << d_k << ' ' << vocab_size << '\n';
    for (const std::string& token : id2word) {
        out << token << '\n';
    }

    write_matrix(out, embeddingtable);
    write_matrix(out, weight_.out);
    write_matrix(out, weight_.attn_out);
    write_matrix(out, weight_.q);
    write_matrix(out, weight_.k);
    write_matrix(out, weight_.v);
    write_matrix(out, weight_.W1);
    write_matrix(out, weight_.W2);
}

bool Transformer::load_model(const std::string& path) {
    std::ifstream in(path);
    if (!in.is_open()) {
        return false;
    }

    int loaded_embedding_dim = 0;
    int loaded_d_k = 0;
    int loaded_vocab_size = 0;
    if (!(in >> loaded_embedding_dim >> loaded_d_k >> loaded_vocab_size)) {
        return false;
    }

    in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');

    embedding_dim = loaded_embedding_dim;
    d_k = loaded_d_k;
    vocab_size = loaded_vocab_size;

    id2word.clear();
    id2word.reserve(vocab_size);
    word2id.clear();

    for (int i = 0; i < vocab_size; i++) {
        std::string token;
        if (!std::getline(in, token)) {
            return false;
        }
        id2word.push_back(token);
        word2id[token] = i;
    }

    const bool loaded = read_matrix(in, embeddingtable)
        && read_matrix(in, weight_.out)
        && read_matrix(in, weight_.attn_out)
        && read_matrix(in, weight_.q)
        && read_matrix(in, weight_.k)
        && read_matrix(in, weight_.v)
        && read_matrix(in, weight_.W1)
        && read_matrix(in, weight_.W2);
    if (!loaded) {
        return false;
    }

    auto valid_shape = [](const Mat& m, int rows, int cols) -> bool {
        if (static_cast<int>(m.size()) != rows) {
            return false;
        }
        for (const flt_vec& row : m) {
            if (static_cast<int>(row.size()) != cols) {
                return false;
            }
        }
        return true;
    };

    auto all_finite = [](const Mat& m) -> bool {
        for (const flt_vec& row : m) {
            for (float value : row) {
                if (!std::isfinite(value)) {
                    return false;
                }
            }
        }
        return true;
    };

    const int d_ff = embedding_dim * 4;
    const bool shape_ok =
        vocab_size > 0
        && valid_shape(embeddingtable, vocab_size, embedding_dim)
        && valid_shape(weight_.out, embedding_dim, vocab_size)
        && valid_shape(weight_.attn_out, embedding_dim, embedding_dim)
        && valid_shape(weight_.q, embedding_dim, d_k)
        && valid_shape(weight_.k, embedding_dim, d_k)
        && valid_shape(weight_.v, embedding_dim, d_k)
        && valid_shape(weight_.W1, embedding_dim, d_ff)
        && valid_shape(weight_.W2, d_ff, embedding_dim);
    if (!shape_ok) {
        return false;
    }

    const bool finite_ok =
        all_finite(embeddingtable)
        && all_finite(weight_.out)
        && all_finite(weight_.attn_out)
        && all_finite(weight_.q)
        && all_finite(weight_.k)
        && all_finite(weight_.v)
        && all_finite(weight_.W1)
        && all_finite(weight_.W2);
    if (!finite_ok) {
        return false;
    }

    return true;
}
