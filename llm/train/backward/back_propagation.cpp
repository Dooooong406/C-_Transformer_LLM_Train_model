#include "../../CppLLM.h"

void Transformer::backward(TransformerCache &cache,float lr) {
    Mat d_logits = cache.softmax.probs;

    for (int t = 0; t < d_logits.size()-1; t++) {
        int target = cache.embedding.token_ids[t+1];
        d_logits[t][target] -= 1.0f;
    }

    Mat dW_out = func.matmul_with_left_transposed(cache.linear.X, d_logits);



    Mat dX = func.matmul_with_right_transposed(d_logits, weight_.out);

    Mat d_ln2;
    d_ln2.reserve(dX.size());

    for (int i=0;i<dX.size();i++) {
        d_ln2.push_back(
            func.layernorm_backward(dX[i], cache.ln2[i])
        );
    }

    Mat d_residual1 = d_ln2;   // FFN
    Mat d_ffn_out  = d_ln2;   // skip connection

    // W2
    Mat dW2 = func.matmul_with_left_transposed(cache.ffn.relu_out, d_ffn_out);

    Mat d_hidden = func.matmul_with_right_transposed(d_ffn_out, weight_.W2);

    // ReLU
    for (int i=0;i<d_hidden.size();i++)
        for (int j=0;j<d_hidden[i].size();j++)
            if (cache.ffn.hidden[i][j] <= 0)
                d_hidden[i][j] = 0;

    // W1
    Mat dW1 = func.matmul_with_left_transposed(cache.ffn.X, d_hidden);

    Mat d_ffn_input = func.matmul_with_right_transposed(d_hidden, weight_.W1);

    Mat d_after_ffn;
    d_after_ffn.reserve(d_residual1.size());

    for (int i=0;i<d_residual1.size();i++) {
        flt_vec row(d_residual1[i].size());

        for (int j=0;j<row.size();j++) {
            row[j] = d_residual1[i][j] + d_ffn_input[i][j];
        }

        d_after_ffn.push_back(row);
    }

    Mat d_ln1;
    d_ln1.reserve(d_after_ffn.size());

    for (int i=0;i<d_after_ffn.size();i++) {
        d_ln1.push_back(
            func.layernorm_backward(d_after_ffn[i], cache.ln1[i])
        );
    }

    Mat d_attn_out = d_ln1;
    Mat d_X_before = d_ln1;

    int seq_len = cache.X_before_attn.size();

    Mat dQ_total(seq_len, flt_vec(d_k,0));
    Mat dK_total(seq_len, flt_vec(d_k,0));
    Mat dV_total(seq_len, flt_vec(d_k,0));

    Mat dConcat = func.matmul_with_right_transposed(d_attn_out, weight_.attn_out);

    int heads_dim = d_k/atten_heads;
    for (int h=0; h<atten_heads; h++) {
        auto& c = cache.attn.heads[h];
        Mat d_head;
        d_head.reserve(dConcat.size());
        for (int i = 0; i < dConcat.size(); i++) {
            flt_vec row(heads_dim);
            for (int j = 0; j < heads_dim; j++) {
                row[j] = dConcat[i][h * heads_dim + j];
            }
            d_head.push_back(row);
        }

        // V
        Mat dV = func.matmul_with_left_transposed(c.attn, d_head);

        // attn
        Mat dAttn = func.matmul_with_right_transposed(d_head, c.V);

        // softmax
        Mat dScores = func.softmax_backward(dAttn, c.attn);

        // Q, K
        Mat dQ = func.matmul(dScores, c.K);
        Mat dK = func.matmul_with_left_transposed(dScores, c.Q);

        for (int i=0;i<dQ.size();i++) {
            for (int j=0;j<dQ[i].size();j++) {
                dQ_total[i][h*(d_k/atten_heads) + j] += dQ[i][j];
                dK_total[i][h*(d_k/atten_heads) + j] += dK[i][j];
                dV_total[i][h*(d_k/atten_heads) + j] += dV[i][j];
            }
        }
    }

    Mat dWq = func.matmul_with_left_transposed(cache.X_before_attn, dQ_total);
    Mat dWk = func.matmul_with_left_transposed(cache.X_before_attn, dK_total);
    Mat dWv = func.matmul_with_left_transposed(cache.X_before_attn, dV_total);
    Mat dW_attn_out = func.matmul_with_left_transposed(cache.attn.concat, d_attn_out);

    Mat Q = func.matmul_with_right_transposed(dQ_total, weight_.q);
    Mat K = func.matmul_with_right_transposed(dK_total, weight_.k);
    Mat V = func.matmul_with_right_transposed(dV_total, weight_.v);
    Mat dX_attn(seq_len, flt_vec(d_k,0));

    for (int i=0;i<Q.size();i++) {
        for (int j=0;j<Q[i].size();j++) {
            dX_attn[i][j] += Q[i][j]+K[i][j]+V[i][j];
        }
    }

    for (int i=0;i<dX_attn.size();i++) {
        for (int j=0;j<dX_attn[i].size();j++) {
            d_X_before[i][j] += dX_attn[i][j];
        }
    }

    for (int t=0;t<cache.embedding.token_ids.size();t++) {
        int id = cache.embedding.token_ids[t];

        for (int j=0;j<embedding_dim;j++) {
            embeddingtable[id][j] -= lr * d_X_before[t][j];
        }
    }

    // output
    for (int i=0;i<weight_.out.size();i++)
        for (int j=0;j<weight_.out[i].size();j++)
            weight_.out[i][j] -= lr * dW_out[i][j];

    // FFN
    for (int i=0;i<weight_.W1.size();i++)
        for (int j=0;j<weight_.W1[i].size();j++)
            weight_.W1[i][j] -= lr * dW1[i][j];

    for (int i=0;i<weight_.W2.size();i++)
        for (int j=0;j<weight_.W2[i].size();j++)
            weight_.W2[i][j] -= lr * dW2[i][j];

    // Attention
    for (int i=0;i<weight_.q.size();i++)
        for (int j=0;j<weight_.q[i].size();j++)
            weight_.q[i][j] -= lr * dWq[i][j];

    for (int i=0;i<weight_.k.size();i++)
        for (int j=0;j<weight_.k[i].size();j++)
            weight_.k[i][j] -= lr * dWk[i][j];

    for (int i=0;i<weight_.v.size();i++)
        for (int j=0;j<weight_.v[i].size();j++)
            weight_.v[i][j] -= lr * dWv[i][j];

    for (int i=0;i<weight_.attn_out.size();i++)
        for (int j=0;j<weight_.attn_out[i].size();j++)
            weight_.attn_out[i][j] -= lr * dW_attn_out[i][j];
}
