#include "../CppLLM.h"
#include <algorithm>
#include <thread>

namespace {
int choose_worker_count(int rows, int cols) {
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    // Thread fan-out only helps once the matrix work is large enough.
    const long long work = static_cast<long long>(rows) * static_cast<long long>(cols);
    if (work < 32768) {
        return 1;
    }
    return std::min<int>(rows, static_cast<int>(hw));
}

template <typename Fn>
void parallel_for_rows(int rows, int cols, Fn&& fn) {
    const int worker_count = choose_worker_count(rows, cols);
    if (worker_count <= 1) {
        fn(0, rows);
        return;
    }

    std::vector<std::thread> workers;
    workers.reserve(worker_count);
    const int chunk = (rows + worker_count - 1) / worker_count;
    for (int worker = 0; worker < worker_count; worker++) {
        const int begin = worker * chunk;
        const int end = std::min(rows, begin + chunk);
        if (begin >= end) {
            break;
        }
        workers.emplace_back([&, begin, end]() {
            fn(begin, end);
        });
    }
    for (std::thread& worker : workers) {
        worker.join();
    }
}
}

Mat Transformer::Math::matmul(const Mat &A, const Mat &B) {
    int n = static_cast<int>(A.size());
    int m = static_cast<int>(B[0].size());
    int p = static_cast<int>(B.size());
    Mat result(n, flt_vec(m, 0.0f));

    if (A[0].size() != B.size()) {
        std::cout << "matmul shape error\n";
        exit(0);
    }

    // Parallelize across output rows so training uses multiple CPU cores on Apple Silicon.
    parallel_for_rows(n, m, [&](int begin, int end) {
        for (int i = begin; i < end; i++) {
            const flt_vec& a_row = A[i];
            flt_vec& result_row = result[i];
            for (int k = 0; k < p; k++) {
                const float a_ik = a_row[k];
                const flt_vec& b_row = B[k];
                for (int j = 0; j < m; j++) {
                    result_row[j] += a_ik * b_row[j];
                }
            }
        }
    });

    return result;
}

Mat Transformer::Math::matmul_with_right_transposed(const Mat &A, const Mat &B) {
    int n = static_cast<int>(A.size());
    int m = static_cast<int>(B.size());
    int p = static_cast<int>(A[0].size());
    Mat result(n, flt_vec(m, 0.0f));

    if (p != B[0].size()) {
        std::cout << "matmul shape error\n";
        exit(0);
    }

    // Avoid materializing B^T in hot attention/backward paths.
    parallel_for_rows(n, m, [&](int begin, int end) {
        for (int i = begin; i < end; i++) {
            const flt_vec& a_row = A[i];
            flt_vec& result_row = result[i];
            for (int j = 0; j < m; j++) {
                const flt_vec& b_row = B[j];
                float sum = 0.0f;
                for (int k = 0; k < p; k++) {
                    sum += a_row[k] * b_row[k];
                }
                result_row[j] = sum;
            }
        }
    });

    return result;
}

Mat Transformer::Math::matmul_with_left_transposed(const Mat &A, const Mat &B) {
    int n = static_cast<int>(A[0].size());
    int m = static_cast<int>(B[0].size());
    int p = static_cast<int>(A.size());
    Mat result(n, flt_vec(m, 0.0f));

    if (p != B.size()) {
        std::cout << "matmul shape error\n";
        exit(0);
    }

    // Compute A^T * B directly to skip large temporary transpose matrices.
    parallel_for_rows(n, m, [&](int begin, int end) {
        for (int i = begin; i < end; i++) {
            flt_vec& result_row = result[i];
            for (int k = 0; k < p; k++) {
                const float a_ki = A[k][i];
                const flt_vec& b_row = B[k];
                for (int j = 0; j < m; j++) {
                    result_row[j] += a_ki * b_row[j];
                }
            }
        }
    });

    return result;
}

Mat Transformer::Math::transpose(const Mat &A) {
    Mat result(A[0].size(), flt_vec(A.size()));

    for (int i = 0; i < A[0].size(); i++) {
        for (int j = 0; j < A.size(); j++) {
            result[i][j] = A[j][i];
        }
    }
    return result;

}

Mat Transformer::Math::softmax(const Mat &scores) {
    Mat result;
    result.reserve(scores.size());
    for (int i=0;i<scores.size();i++) {
        flt_vec probs(scores[i].size());
        //std::cout << 1 << std::endl;
        float max_score = scores[i][0];
        //std::cout << 1.1 << std::endl;
        for (auto s : scores[i])
            if (s > max_score) max_score = s;

        //std::cout << 2 << std::endl;
        float sum = 0.0f;
        for (int j = 0; j < scores[i].size(); j++) {
            probs[j] = std::exp(scores[i][j] - max_score); // exp ����
            sum += probs[j];
        }
        for (int j = 0; j < probs.size(); j++) {
            probs[j] /= sum;
        }
        result.push_back(probs);
    }

    return result;
}

flt_vec Transformer::Math:: softmax(const flt_vec& scores) {
    //std::cout << "softmax" << std::endl;
    flt_vec probs(scores.size());
    //std::cout << 1 << std::endl;
    float max_score = scores[0];
    //std::cout << 1.1 << std::endl;
    for (auto s : scores)
        if (s > max_score) max_score = s;

    //std::cout << 2 << std::endl;
    float sum = 0.0f;
    for (int i = 0; i < scores.size(); i++) {
        probs[i] = std::exp(scores[i] - max_score); // exp ����
        sum += probs[i];
    }

    //std::cout << 3 << std::endl;
    if (sum == 0.0f)sum+=1e-7;
    for (int i = 0; i < probs.size(); i++) {
        probs[i] /= sum;
    }

    //std::cout << 4 << std::endl;
    return probs;
}

flt_vec Transformer::Math:: mat_vec_mul( const flt_vec& x,const Mat& W) {
    flt_vec result(W.size(), 0.0f);
    for (int i = 0; i < W.size(); i++) {
        for (int j = 0; j < x.size(); j++) {
            result[i] += W[i][j] * x[j];
        }
    }
    return result;
}

flt_vec Transformer::Math::layernorm(flt_vec& x, LayerNormCache& cache) {
    int n = x.size();
    //std::cout<<"n="<<n<<std::endl;
    float mean = 0;
    for (auto v : x) mean += v;
    mean /= n;
    //std::cout<<"mean: "<<mean<<std::endl;
    float var = 0;
    for (auto v : x) var += (v - mean) * (v - mean);
    var /= n;
    //std::cout<<"var: "<<var<<std::endl;

    float eps = 1e-6;

    flt_vec x_hat(n);
    const float inv_std = 1.0f / sqrt(var + eps);
    for (int i = 0; i < n; i++) {
        x_hat[i] = (x[i] - mean) * inv_std;
    }

    // cache
    cache.x = x;
    cache.mean=mean;
    cache.var = var;
    cache.x_hat = x_hat;

    return x_hat;
}

flt_vec Transformer::Math::relu(const flt_vec& x) {
    flt_vec a=x;
    for (auto &v : a) {
        v = std::max(0.0f, v);
    }
    return a;
}

Mat Transformer::Math::positional_encoding(int max_len, int d_model) {
    Mat pe(max_len, flt_vec(d_model,0));

    for (int pos = 0; pos < max_len; pos++) {
        for (int i = 0; i < d_model; i++) {
            float div = pow(10000.0, (2 * (i/2)) / (float)d_model);
            if (i % 2 == 0)
                pe[pos][i] = sin(pos / div);
            else
                pe[pos][i] = cos(pos / div);
        }
    }

    return pe;
}

flt_vec Transformer::Math::layernorm_backward(flt_vec dout, LayerNormCache &cache)
 {

    int n = dout.size();
    flt_vec dx(n);

    float mean1 = 0, mean2 = 0;

    for (int i=0;i<n;i++) {
        mean1 += dout[i];
        mean2 += dout[i] * cache.x_hat[i];
    }

    mean1 /= n;
    mean2 /= n;

    const float inv_std = 1.0f / sqrt(cache.var + 1e-5);
    for (int i=0;i<n;i++) {
        dx[i] = (dout[i] - mean1 - cache.x_hat[i]*mean2) * inv_std;
    }

    return dx;
}

Mat Transformer::Math::softmax_backward(Mat dout, Mat probs) {
    Mat dx = dout;

    for (int i=0;i<dx.size();i++) {

        float sum = 0;

        // 전체 영향 계산
        for (int j=0;j<dx[i].size();j++) {
            sum += dout[i][j] * probs[i][j];
        }

        // 각 값 업데이트
        for (int j=0;j<dx[i].size();j++) {
            dx[i][j] = probs[i][j] * (dout[i][j] - sum);
        }
    }

    return dx;
}
