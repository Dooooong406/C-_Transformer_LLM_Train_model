#include "../../CppLLM.h"

Mat Transformer::self_attention(Mat &Q,Mat &K,Mat &V,SingleHeadCache& attn_cache_head) {
    //std::cout<<"self"<<std::endl;
    int heads_dim = d_k/atten_heads;

    Mat scores = func.matmul_with_right_transposed(Q, K);
    //std::cout<<scores.size()<<std::endl;

    //std::cout<<"attention"<<std::endl;

    for (flt_vec &a :scores) {
        for (auto &b:a) {
            b /=sqrt(float(heads_dim));
        }
    }

    //std::cout<<scores.size()<<std::endl;

    //casual mask
    for (int i=0;i<scores.size();i++) {
        for (int j=0;j<scores[i].size();j++) {
            if (i<j)scores[i][j] = -1e9;
        }
    }
    //std::cout<<"casual"<<std::endl;
    Mat attn = func.softmax(scores);

    Mat result = func.matmul(attn,V);

    attn_cache_head.Q = Q;
    attn_cache_head.K = K;
    attn_cache_head.V = V;
    attn_cache_head.scores = scores;
    attn_cache_head.attn = attn;

    //std::cout<<"return"<<std::endl;

    return result;

}

Mat Transformer::multiehead_attention(Mat& X,AttentionCache& cache) {

    Mat Q = func.matmul(X, weight_.q);
    Mat K = func.matmul(X, weight_.k);
    Mat V = func.matmul(X, weight_.v);

    // Write each head directly into the final concat buffer to avoid an extra copy.
    Mat concat(X.size(), flt_vec(d_k, 0.0f));
    int heads_dim = d_k/atten_heads;

    for (int h = 0; h < atten_heads; h++) {

        //std::cout<<11<<std::endl;
        Mat Q_h, K_h, V_h;
        Q_h.reserve(Q.size());
        K_h.reserve(K.size());
        V_h.reserve(V.size());


        for (int i = 0; i < Q.size(); i++) {
            flt_vec q_row(heads_dim), k_row(heads_dim), v_row(heads_dim);

            for (int j = 0; j < heads_dim; j++) {
                q_row[j] = Q[i][h * heads_dim + j];
                k_row[j] = K[i][h * heads_dim + j];
                v_row[j] = V[i][h * heads_dim + j];
            }

            Q_h.push_back(q_row);
            K_h.push_back(k_row);
            V_h.push_back(v_row);
        }

        //std::cout << Q[0].size() << std::endl;
        //std::cout << head * d_k << std::endl;

        Mat head_output = self_attention(Q_h, K_h, V_h, cache.heads[h]);
        for (int i = 0; i < head_output.size(); i++) {
            for (int j = 0; j < heads_dim; j++) {
                concat[i][h * heads_dim + j] = head_output[i][j];
            }
        }
    }

    cache.concat = concat;

    //std::cout<<concat.size()<<std::endl;

    Mat output = func.matmul(concat, weight_.attn_out);
    return output;
}
