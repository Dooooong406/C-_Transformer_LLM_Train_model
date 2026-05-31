//
// Created by dongdongie on 26. 3. 22..
//

#ifndef LLM_TRANSFORMER_CPPLLM_H
#define LLM_TRANSFORMER_CPPLLM_H
#include<vector>
#include<string>
#include<iostream>
#include <cmath>
#include<unordered_map>
#include<unordered_set>
#include <random>
#include <ctime>
#include <fstream>

typedef std::vector<float> flt_vec;
typedef std::vector<std::string> str_vec;
typedef std::vector<flt_vec> Mat;


const int atten_heads = 8;

class Transformer {
private:

    std::string talkstream;
    struct Weight {
        Mat out;//output
        Mat attn_out;
        Mat q,k,v;//transformer
        Mat W1,W2;//ffn
    };

    struct d_Weight {
        Mat out;
        Mat q,k,v;
        Mat W1,W2;
    };

    struct LayerNormCache {
        flt_vec x={0};
        float mean=0;
        float var=0;
        flt_vec x_hat={0};
    };

    struct LinearCache {
        Mat X;
    };

    struct SingleHeadCache {
        Mat Q;
        Mat K;
        Mat V;
        Mat scores;   // QK^T
        Mat attn;     // softmax 결과
    };

    struct AttentionCache {
        SingleHeadCache heads[atten_heads];
        Mat concat;
    };

    struct FFNCache {
        Mat X; // 입력
        Mat ffn_out;
        Mat hidden;     // W1 결과
        Mat relu_out;   // ReLU 결과
    };

    struct EmbeddingCache {
        std::vector<int> token_ids;
    };

    struct SoftmaxCache {
        Mat probs;
    };

    struct TransformerCache {
        EmbeddingCache embedding;

        AttentionCache attn;

        std::vector<LayerNormCache> ln1;
        std::vector<LayerNormCache> ln2;

        FFNCache ffn;

        Mat X_before_attn;
        Mat X_before_ffn;

        LinearCache linear;
        SoftmaxCache softmax;
    };
    //vocab

    int d_k;
    std::unordered_map<std::string, int>  word2id;
    str_vec  id2word;
    int vocab_size = 0;
    Mat embeddingtable;
    bool use_stopword_filter_ = false;

    //weight


    Weight weight_;
    d_Weight d_W;
    //math calculate function
    class Math{
    public:
        Mat matmul(const Mat& A, const Mat& B) ;
        Mat matmul_with_right_transposed(const Mat& A, const Mat& B);
        Mat matmul_with_left_transposed(const Mat& A, const Mat& B);
        Mat transpose(const Mat& A);
        Mat softmax(const Mat& scores);
        flt_vec softmax(const flt_vec& scores);
        flt_vec mat_vec_mul( const flt_vec& x,const Mat& W);
        flt_vec layernorm(flt_vec& x,LayerNormCache& cache);
        flt_vec relu(const flt_vec& x);
        Mat positional_encoding(int max_len, int d_model);
        flt_vec layernorm_backward(flt_vec dout, LayerNormCache& cache);
        Mat softmax_backward(Mat dout, Mat probs);
    };

    Math func;

    //preprocess
    str_vec  tokenize(std::string str);
    bool should_filter_token(const std::string& token) const;
    void makeVocab(const std::string& word , const int& embed_dim);
    void makeEmbeddingtable(const int& embed_dim);

    //training
    //-attention
    Mat self_attention(Mat &Q,Mat &K,Mat &V,SingleHeadCache& attn_cache_head);
    Mat multiehead_attention(Mat& X,AttentionCache& cache);

    //feedforward
    Mat FFN(Mat& X,FFNCache& cache);

    //back propagation
    void backward(TransformerCache &cache,float lr);
    void write_matrix(std::ofstream& out, const Mat& matrix) const;
    bool read_matrix(std::ifstream& in, Mat& matrix);

public:
    int embedding_dim = 512;
    //train
    void transform_train(const int& train_count);
    void save_model(const std::string& path) const;
    bool load_model(const std::string& path);
    void set_stopword_filter(bool enabled) { use_stopword_filter_ = enabled; }

    Transformer(int d_dim):d_k(d_dim) {

        int d_model = embedding_dim;
        int d_ff = d_model*4;
        int in_dim =  embedding_dim;
        int out_dim = d_ff;

        float limit = sqrt(6.0f / (in_dim + out_dim));
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<double> dis(-limit, limit);


        auto random_Mat = [&](int rows, int cols) {
            Mat m(rows, flt_vec(cols));
            for (int i = 0; i < rows; i++)
                for (int j = 0; j < cols; j++)
                    m[i][j] = dis(gen);
            return m;
        };

        weight_.attn_out = random_Mat(embedding_dim, embedding_dim);
        weight_.k = random_Mat(embedding_dim,d_k);
        weight_.q = random_Mat(embedding_dim,d_k);
        weight_.v = random_Mat(embedding_dim,d_k);
        weight_.W1 = random_Mat(d_model,d_ff);
        weight_.W2 = random_Mat(d_ff,d_model);


    }

    void answer(std::string& sentence);
};

#endif //LLM_TRANSFORMER_CPPLLM_H
