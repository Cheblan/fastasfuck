//go:build ignore

// The engine's --help and --config F --print-config alone (serve/server_config.cpp): no GPU, no ROCm.
// (The line above keeps the Go build of this directory from treating this file as cgo source.)
#include "serve/server_config.hpp"

#include <cstdio>
#include <exception>

int main(int argc, char **argv) {
    try {
        strix::ServerSettings s(strix::fastasfuck_server_options("/models"));  // /models: the engine image's models dir
        s.load({argv + 1, argv + argc});
        if (s.help()) std::fputs(s.usage("fastasfuck_server").c_str(), stdout);
        else if (s.print_config()) std::fputs(s.render().c_str(), stdout);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
