#include <iostream>
#include"llm/CppLLM.h"

// TIP 코드를 <b>Run</b>하려면 <shortcut actionId="Run"/>을(를) 누르거나 여백에서 <icon src="AllIcons.Actions.Execute"/> 아이콘을 클릭하세요.
int main() {
    const std::string model_path = "/Users/dongdongie/CLionProjects/LLM_transformer/llm/trained_weight_english";
    Transformer l = Transformer(512);
    l.set_stopword_filter(false);
    // Prefer loading a trained model; train only when there is no saved weight.
    if (!l.load_model(model_path)) {
        std::cout << "saved model not found. start training..." << std::endl;
        l.transform_train(10000);
        l.save_model(model_path);
    } else {
        std::cout << "loaded trained model: " << model_path << std::endl;
    }
    l.transform_train(10000);
    l.save_model(model_path);
    for (;;) {
        std::string sentence;
        if (!getline(std::cin, sentence)) {
            break;
        }
        if (sentence.empty()) {
            continue;
        }
        l.answer(sentence);
    }
    return 0;
    // TIP <a href="https://www.jetbrains.com/help/clion/">jetbrains.com/help/clion/</a>에서 CLion 도움말을 참조하세요. 또한, 메인 메뉴의 '도움말 | IDE 기능 알아보기'를 선택하여 CLion에 관한 대화형 강의를 이용할 수도 있습니다.
}
