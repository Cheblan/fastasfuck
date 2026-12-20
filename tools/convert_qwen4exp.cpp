#include "formats/convert_qwen4exp.hpp"
#include "tools/convert_common.hpp"

int main(int argc, char **argv) {
    return faf::tools::run_convert_main("convert_qwen4exp", argc, argv, [](faf::ConvertOptions &o) {
        if (o.vision) {
            const std::string path = o.src_dir + "/config.json";
            faf::tools::populate_vision_config(faf::tools::read_config_json(path), path, o);
        }
        faf::convert_qwen4exp(o);
    });
}
