# Third-party material and upstream attribution

faf is an independent fork of [shawnshekari/strixite](https://github.com/shawnshekari/strixite), licensed under
the GNU Affero General Public License v3.0 (`LICENSE`). Upstream strixite was written from scratch (with other engines
such as llama.cpp's Qwen support and multi-token-prediction branches studied only as read-only references), and all
modifications and additions in faf are likewise distributed under AGPL-3.0 with full commit history preserved.

What this repository bundles from third parties is listed below, each under its own license. We make a good-faith
effort to respect every license involved; if you believe something here falls short of a license's terms, please open
an issue and we will correct it promptly.

## cpp-httplib 0.56.0 - MIT

`third_party/cpp-httplib/httplib.h`, by Yuji Hirose, vendored unchanged; its license is in
`third_party/cpp-httplib/LICENSE`. It serves faf's HTTP API.

## stb_image 2.30 and stb_image_write 1.16 - public domain (or MIT)

`third_party/stb/stb_image.h` and `third_party/stb/stb_image_write.h`, by Sean Barrett and contributors, vendored
unchanged from https://github.com/nothings/stb; the license is at the end of each file. stb_image decodes PNG, JPEG,
GIF, BMP and TGA images; stb_image_write is used only by the tests.

## libwebp 1.6.0 (decoder only) - BSD 3-clause, with an additional patent grant

`third_party/libwebp/`, by Google, the decoder subset of the official release (signature-verified; sources listed in
`third_party/libwebp/README.faf.md`), vendored unchanged; its license is in `third_party/libwebp/COPYING` and the
patent grant in `third_party/libwebp/PATENTS`. It decodes WebP images.

## crucible-strix-halo (parts of one file, commit d9fe9ea) - Apache License 2.0

`kernels/moe_mxfp4_pairs.hiph` adapts parts of `engine/model/nemochonk/kernels/sparse_decode.h` from
https://github.com/jaedync/crucible-strix-halo (pull request 309), by jaedync: several loads in flight over a list of
active inputs, the first chain parked in LDS while the second runs, and the fold over the waves. They are changed for
faf's weight layout and summation order. The license is in `third_party/crucible-strix-halo/LICENSE`; the part of the
project's NOTICE that concerns this file reads:

```
Crucible
Copyright 2026 jaedync

This product includes software developed as part of the Crucible project.
```

## Unicode Character Database - Unicode License v3

`serve/unicode_tables.inc` holds tables derived from the Unicode Character Database (general categories and
character classes from Unicode 16.0.0; canonical combining classes, decompositions and compositions from Unicode
15.0.0), generated from Python's `unicodedata` module. The tokenizer needs them to split and normalize text exactly
as the model's reference tokenizer does. The Unicode License v3 asks for its notice to accompany such data:

```
UNICODE LICENSE V3

COPYRIGHT AND PERMISSION NOTICE

Copyright © 1991-2026 Unicode, Inc.

NOTICE TO USER: Carefully read the following legal agreement. BY
DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a
copy of data files and any associated documentation (the "Data Files") or
software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, and/or sell
copies of the Data Files or Software, and to permit persons to whom the
Data Files or Software are furnished to do so, provided that either (a)
this copyright and permission notice appear with all copies of the Data
Files or Software, or (b) this copyright and permission notice appear in
associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
THIRD PARTY RIGHTS.

IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall
not be used in advertising or otherwise to promote the sale, use or other
dealings in these Data Files or Software without prior written
authorization of the copyright holder.
```

## Model weights

The model weights that faf executes are not distributed as part of this repository. The engine server is licensed under AGPL-3.0, whereas licenses for any served model weights, fine-tunes, tokenizers, and derived checkpoints (such as derivatives of [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)) are governed separately by their respective original authors and creators. Please consult the corresponding model repositories and authors directly for their specific licensing terms.

## Build and test dependencies

Not shipped here; each is installed by whoever builds faf, under its own license: Arch Linux native AMD ROCm packages (`rocm-hip-sdk`, `hip-runtime-amd`, `rocm-llvm`), CMake, Ninja, and GCC C++ standard library.
