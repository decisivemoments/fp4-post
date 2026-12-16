# DeepMath boxed v1

Derived from [DeepMath-103K](https://huggingface.co/datasets/zwhe99/DeepMath-103K)
by Zhiwei He et al. (2025), [paper](https://arxiv.org/abs/2504.11456).
The upstream data card specifies the MIT license. Attribution and license
apply to the upstream material. This derivative retains 100,435 training
prompts after deduplication, holdout exclusions and answer compatibility
checks. It adds the PPU instruction suffix and formats reference answers
as boxed LaTeX. See docs/ppu_deepmath_boxed_2026-12-16.md on the code
branch for selection criteria. Only train-data/ is a training input.
quarantine.json and the index maps are audit records.

## MIT License

Copyright (c) 2025 DeepMath-103K contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
