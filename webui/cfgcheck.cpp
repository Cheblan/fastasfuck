//go:build ignore

// The engine's --help and --config F --print-config alone (serve/server_config.cpp): no GPU, no ROCm.
// (The line above keeps the Go build of this directory from treating this file as cgo source.)
#include "serve/server_config.hpp"

#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    try {
        std::string models_dir = "/models";
        std::vector<std::string> args;
        args.reserve((size_t)argc);
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--models-dir") == 0 && i + 1 < argc) {
                models_dir = argv[++i];
                continue;
            }
            args.push_back(argv[i]);
        }
        faf::ServerSettings s(faf::fastasfuck_server_options(models_dir));
        s.load(args);
        if (s.help()) std::fputs(s.usage("fastasfuck_server").c_str(), stdout);
        else if (s.print_config()) std::fputs(s.render().c_str(), stdout);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
