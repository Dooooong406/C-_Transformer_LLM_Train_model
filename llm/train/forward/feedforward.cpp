 #include "../../CppLLM.h"


 Mat Transformer::FFN(Mat& X,FFNCache& cache) {

    cache.X = X;
    Mat h = func.matmul(X, weight_.W1);   // (n x d_model) → (n x d_ff)
    cache.hidden=h;
    for (auto &a:h) {
        a = func.relu(a);
    }
    cache.relu_out = h;

     Mat out = func.matmul(h, weight_.W2); // (n x d_ff) → (n x d_model)
    cache.ffn_out=out;
     return out;
 }//
// Created by dongdongie on 26. 4. 2..
//