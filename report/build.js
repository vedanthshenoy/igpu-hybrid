const fs = require('fs');
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, LevelFormat, Header, Footer, PageNumber, TableOfContents,
  PageBreak, ExternalHyperlink,
} = require('docx');

const FONT = 'Calibri';
const ACCENT = '1F4E79';
const CONTENT_W = 9026; // A4 width 11906 - 2 x 1440 margins

// ---------- inline markup: **bold**, `code` ----------
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith('**')) out.push(new TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), font: 'Consolas', size: 19, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}
const P = (t, opts = {}) => new Paragraph({ children: runs(t), spacing: { after: 120 }, ...opts });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(t)] });
const B = (t, level = 0) => new Paragraph({ numbering: { reference: 'bullets', level }, children: runs(t), spacing: { after: 60 } });
const N = (t, ref = 'num1') => new Paragraph({ numbering: { reference: ref, level: 0 }, children: runs(t), spacing: { after: 60 } });
const pageBreak = () => new Paragraph({ children: [new PageBreak()] });

function callout(title, lines, fill = 'EAF1F8', bar = ACCENT) {
  const border = { style: BorderStyle.SINGLE, size: 4, color: 'C9D7E8' };
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: [CONTENT_W],
    rows: [new TableRow({ cantSplit: true, children: [new TableCell({
      width: { size: CONTENT_W, type: WidthType.DXA },
      shading: { fill, type: ShadingType.CLEAR, color: 'auto' },
      borders: { top: border, bottom: border, right: border, left: { style: BorderStyle.SINGLE, size: 24, color: bar } },
      margins: { top: 120, bottom: 120, left: 200, right: 200 },
      children: [new Paragraph({ children: [new TextRun({ text: title, bold: true, color: bar })], spacing: { after: 80 } }),
        ...lines.map((l) => new Paragraph({ children: runs(l), spacing: { after: 60 } }))],
    })] })],
  });
}

function table(headers, rows, widths, opts = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const border = { style: BorderStyle.SINGLE, size: 4, color: 'BFBFBF' };
  const borders = { top: border, bottom: border, left: border, right: border };
  const cell = (text, w, i, isHead, rIdx) => new TableCell({
    width: { size: w, type: WidthType.DXA }, borders,
    shading: isHead ? { fill: ACCENT, type: ShadingType.CLEAR, color: 'auto' }
      : (rIdx % 2 ? { fill: 'F2F6FA', type: ShadingType.CLEAR, color: 'auto' } : undefined),
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({
      alignment: (!isHead && i > 0 && opts.numeric !== false && (String(text).match(/,/g) || []).length < 2 && /^[-+~<>]?[\d.,]+\s*(x|s|ms|%|t\/s|GB\/s|W|GFLOPS|TFLOPS)?\*?$|^\*\*[\d.]+x\*\*$/.test(String(text).trim())) ? AlignmentType.RIGHT : AlignmentType.LEFT,
      children: isHead ? [new TextRun({ text, bold: true, color: 'FFFFFF', size: 19 })] : runs(String(text), { size: 19 }),
    })],
  });
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, widths[i], i, true, 0)) }),
      ...rows.map((r, ri) => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, widths[i], i, false, ri)) }))],
  });
}
const caption = (t) => new Paragraph({ children: [new TextRun({ text: t, italics: true, size: 18, color: '595959' })], spacing: { before: 60, after: 200 } });
const gap = () => new Paragraph({ children: [], spacing: { after: 80 } });

// ---------- content ----------
const c = [];

// Title page
c.push(new Paragraph({ children: [], spacing: { before: 2400 } }));
c.push(new Paragraph({ alignment: AlignmentType.LEFT, children: [new TextRun({ text: 'Faster Prompt Processing on a Laptop iGPU', font: FONT, size: 56, bold: true, color: ACCENT })], spacing: { after: 200 } }));
c.push(new Paragraph({ children: [new TextRun({ text: 'llama.cpp on an AMD Ryzen 5 5600H with Radeon Vega 7 graphics: an end-to-end engineering report', size: 30, color: '404040' })], spacing: { after: 600 },
  border: { bottom: { style: BorderStyle.SINGLE, size: 12, color: ACCENT, space: 12 } } }));
c.push(P('**Project:** igpu-hybrid (github.com/vedanthshenoy/igpu-hybrid)'));
c.push(P('**Period covered:** 9 to 13 December 2026 (baseline, Steps 1 to 8, upstream issue)'));
c.push(P('**Upstream:** llama.cpp issue #34519 and follow-up comment'));
c.push(P('**Prepared with:** Claude Code (benchmarks, analysis and write-up), run on the owner\'s laptop'));
c.push(new Paragraph({ children: [], spacing: { after: 600 } }));
c.push(callout('Headline result', [
  '**Qwen2.5-1.5B, 4096-token prompt:** time to first token 26.2 s -> 13.4 s (**1.96x faster**), bit-identical output quality.',
  '**Gemma-2-2B, 4096-token prompt:** 173 s -> 31 s (**5.5x faster**). A one-line fix of a llama.cpp bug gives 3.9x of that on its own.',
  '**Llama-3.2-1B, 4096-token prompt:** 19.5 s -> 11.5 s (**1.70x faster**).',
  'Text generation speed (decode) is unchanged; perplexity is unchanged in every case.',
]));
c.push(pageBreak());

// TOC
c.push(new Paragraph({ children: [new TextRun({ text: 'Contents', bold: true, size: 32, color: ACCENT })], spacing: { after: 200 } }));
c.push(new TableOfContents('Contents', { hyperlink: true, headingStyleRange: '1-1' }));
c.push(pageBreak());

// 1 Executive summary
c.push(H1('1. Executive summary'));
c.push(P('The goal of this project is simple to state: make open language models answer sooner on an ordinary laptop that has only integrated graphics. "Sooner" here means **time to first token (TTFT)**: how long the model takes to read the prompt (the **prefill** phase) before it writes the first word of its answer. For chat with long histories, documents or agent tools, prompts of several thousand tokens are normal, and prefill dominates the wait.'));
c.push(P('The work was built on top of llama.cpp (the engine behind Ollama, LM Studio and many others) rather than replacing it. Every change was measured against unmodified ("stock") llama.cpp on the same machine, with the same model files, and checked for correctness before it was kept.'));
c.push(H3('Results at a glance'));
c.push(table(['Model (head size)', 'Prompt', 'TTFT stock', 'TTFT tuned', 'Speedup', 'Perplexity check'], [
  ['Qwen2.5-1.5B (128)', '512', '2.27 s', '1.31 s', '**1.74x**', 'unchanged at every step (6.05)'],
  ['Qwen2.5-1.5B (128)', '4096', '26.16 s', '13.37 s', '**1.96x**', 'same'],
  ['Llama-3.2-1B (64)', '512', '1.62 s', '1.12 s', '**1.45x**', '8.8052 -> 8.8022'],
  ['Llama-3.2-1B (64)', '4096', '19.51 s', '11.46 s', '**1.70x**', 'same'],
  ['Gemma-2-2B (256)', '512', '3.47 s', '2.48 s', '**1.40x**', '8.3574 -> 8.3561'],
  ['Gemma-2-2B (256)', '4096', '172.97 s', '31.43 s', '**5.50x**', 'same'],
], [2100, 800, 1250, 1250, 1100, 2526]));
c.push(caption('Table 1. End-to-end prefill on the Vega 7 iGPU, llama-bench, Q4_K_M models, medians of rotated rounds. Qwen: final configuration (Step 8); Llama and Gemma: Step 7 configuration (the Step 8 matmul fix not yet applied). Decode speed is within noise of stock in every case.'));
c.push(H3('What was learned'));
c.push(B('**Splitting work between the CPU and the iGPU helps (1.16-1.25x), but tuning the iGPU alone helps more.** The CPU split was measured first; its verdict redirected the project to GPU kernels.'));
c.push(B('**llama.cpp does not use the best settings for this GPU.** Its matrix-multiply tile for AMD GCN graphics is switched off on the Windows driver, and its attention kernel uses generic tiles. Choosing better tiles gave most of the gain.'));
c.push(B('**The GPU driver compiles some 16-bit code badly, and dumping its machine code shows where.** In attention it split 8-byte reads into four 2-byte reads (fixing it: 13% faster attention). In the matrix multiply it split every packed accumulator in half and rebuilt it on every loop pass, so only 31% of the inner loop was useful math (fixing it: the slowest matmul 1.55x faster).'));
c.push(B('**A real llama.cpp bug:** for models with head size 256 (Gemma family), attention becomes ~31x slower once the prompt passes 1024 tokens, because the kernel runs out of registers. It was reported upstream as issue #34519 with a one-line fix.'));
c.push(B('**What did not help:** quantized KV cache, TurboQuant-style tricks, 16-bit activations, register prefetching, and fine-grained work-stealing. Each was measured and rejected for a stated reason.'));


// 2 Machine
c.push(H1('2. The machine and what it can do'));
c.push(P('All measurements were made on one laptop. Understanding its limits first is what made the later decisions straightforward: every optimisation is a bet about which limit is binding.'));
c.push(H2('2.1 Hardware'));
c.push(table(['Component', 'Specification', 'What it means for inference'], [
  ['CPU', 'AMD Ryzen 5 5600H, Zen 3, 6 cores / 12 threads, up to 4.2 GHz, AVX2 + FMA, 16 MB L3', 'About 0.75 TFLOPS fp32 peak. Good at decode for small models; slower than the iGPU at prefill.'],
  ['Integrated GPU', 'Radeon Vega 7 (gfx90c, GCN 5), 7 compute units = 448 shaders, up to 1.8 GHz, wave64', 'About 1.6 TFLOPS fp32 and 3.2 TFLOPS fp16 (packed) peak. The main prefill engine.'],
  ['GPU features', 'fp16 yes; no int8 dot product; no matrix cores (no cooperative matrix); 64 KB shared memory per workgroup', 'Quantized weights must be expanded to fp16/fp32 inside the shader before multiplying. No tensor-core shortcuts.'],
  ['Memory', '8 GB DDR4-3200, **single channel**, shared by CPU and GPU (unified memory)', '25.6 GB/s theoretical for everything. This caps decode and makes every extra memory pass expensive.'],
  ['Power', '45 W class APU; measured 31 W with the iGPU busy, 48 W with iGPU and CPU both busy', 'CPU and GPU share one power and thermal budget.'],
  ['Software', 'Windows 11, AMD proprietary driver 31.0.12044, Vulkan backend, llama.cpp build b13083', 'Vulkan is the GPU path on this machine (no ROCm for this iGPU on Windows).'],
  ['Discrete GPU', 'Radeon RX 5500M (Vulkan1)', 'Deliberately excluded: the target is the far larger number of laptops with only integrated graphics.'],
], [1500, 3700, 3826]));
c.push(caption('Table 2. Hardware and software of the test machine.'));
c.push(H2('2.2 First-principles limits'));
c.push(P('Two numbers decide almost everything: how fast the chip can calculate, and how fast it can read memory. Their ratio (the "ridge point") says how much arithmetic each byte must feed before calculation, rather than memory, becomes the bottleneck.'));
c.push(B('**iGPU ridge point:** 1.6 TFLOPS / 25.6 GB/s = about 63 floating-point operations per byte read.'));
c.push(B('**Prefill** multiplies a batch of 512 prompt tokens by each weight matrix. Every weight byte is reused 512 times, which is far above the ridge point. Prefill is therefore **compute-bound**: faster kernels make it faster.'));
c.push(B('**Decode** (writing the answer) processes one token at a time, so each weight byte is used about once. Decode is **memory-bound**: the ceiling is roughly 25.6 GB/s divided by the 1 GB model, about 23 tokens/s, and no kernel tuning can beat that. This is why the project focused on prefill.'));
c.push(B('**Single-channel memory** halves the bandwidth a second memory stick would give. It also makes any work that reads or writes large intermediate results (activations) relatively costly.'));
c.push(H2('2.3 Baseline: how stock llama.cpp runs on it'));
c.push(table(['Device', 'Prefill, 512 tokens', 'Decode', 'Notes'], [
  ['CPU, 6 threads', '135-169 t/s', '14 t/s', 'Steady-state, after warm-up'],
  ['Vega 7 iGPU', '213-228 t/s', '17-19 t/s', 'Flash attention on'],
  ['RX 5500M (not used)', '1264 t/s', '77 t/s', 'For scale only'],
], [2300, 2000, 1400, 3326]));
c.push(caption('Table 3. Stock llama.cpp b13083, Qwen2.5-1.5B-Instruct Q4_K_M. Background load and free RAM were logged for every run, because the machine is often busy with other work.'));
c.push(P('A per-operation profile of stock prefill showed that about 85% of the time was matrix multiplication running at 315-615 GFLOPS, only 15-35% of the GPU\'s fp16 peak, and that attention grew with prompt length. That gap between measured and theoretical speed is the opportunity this project went after.'));


// 3 How llama.cpp handles it
c.push(H1('3. How llama.cpp handles this machine'));
c.push(P('llama.cpp\'s Vulkan backend picks its GPU kernels and their parameters ("tiles") from what the device reports: vendor, driver, architecture, and features such as matrix cores or integer dot products. On this laptop it makes the following choices.'));
c.push(table(['Area', 'What stock llama.cpp does here', 'Consequence'], [
  ['Matrix multiply (prefill)', 'Uses a generic tile. A tile tuned for AMD GCN exists in the code, but it is enabled only on the Linux RADV driver; it was switched off for the AMD Windows driver in 2025 (PR #13016) after one Ryzen 5700U report.', 'Matmuls ran at ~630 GFLOPS. The GCN tile is 1.7-2.0x faster on this machine.'],
  ['Attention (flash attention)', 'No matrix cores, so it uses the "scalar" shader with 16 query rows x 32 keys per workgroup (8 rows below 1024 keys); staging K in shared memory is enabled only on NVIDIA.', 'Attention ran at ~140 GFLOPS and became ~47% of a 4096-token prefill.'],
  ['Head size 256', 'From 1024 keys on, the tile grows to 16 rows. A cap to 8 rows exists, but only for Qualcomm GPUs.', 'The kernel needs 252 registers per thread, spills to memory and runs ~31x slower (the Gemma bug).'],
  ['Memory loads', 'The shader reads K and V as 16-bit vectors.', 'The AMD driver splits each 8-byte read into four 2-byte reads.'],
  ['CPU and GPU together', 'Each layer runs on one device; the scheduler does not run the CPU and the iGPU at the same time.', 'Half of the chip\'s compute sits idle during prefill.'],
], [1700, 4100, 3226]));
c.push(caption('Table 4. Stock behaviour on this machine and its consequence.'));
c.push(P('None of these choices is careless. Each is a safe default made with limited hardware to test on, which is exactly why measuring on real machines and reporting back upstream is valuable.'));

// 4 Method
c.push(H1('4. Method: how every decision was made'));
c.push(P('The same discipline was applied at every step. It is what makes the numbers in this report trustworthy, and it is what caught several ideas that looked good on paper but were slower in practice.'));
c.push(N('**Measure the ceiling before building anything.** Before writing a CPU+GPU scheduler, a cheap experiment measured whether the two devices could even run fast at the same time. Only ideas with a large enough ceiling got built.'));
c.push(N('**Profile, then attack the biggest share.** Per-operation timings (llama.cpp\'s Vulkan performance logger) decided what to work on next: first matmuls, then attention once matmuls were fixed.'));
c.push(N('**Change one thing at a time, behind a switch.** A small patch to llama.cpp exposes each setting as an environment variable. Stock and tuned runs use the same compiled library, so the only difference between them is the setting under test.'));
c.push(N('**Check correctness on every variant.** Every tile and shader change was compared with a 64-bit reference result; 308 of 535 attention tiles that the code accepted gave silently wrong answers and were discarded. Kept changes also passed llama.cpp\'s own operator tests and a perplexity check on real text.'));
c.push(N('**Benchmark like a skeptic.** Runs were rotated (stock, tuned, stock...) so drift hits all sides equally; medians of several rounds were reported; background CPU load and free RAM were logged per run, and noisy runs were repeated.'));
c.push(N('**Reject what does not pay, and say why.** Rejected ideas are documented with the measurement that killed them, so nobody needs to try them again.'));


// 5 Phase 1
c.push(H1('5. Phase 1: can the CPU and iGPU share the work? (Steps 1-3)'));
c.push(H2('5.1 Reasoning'));
c.push(P('On a unified-memory laptop the CPU and the iGPU read the same RAM, and at prefill they are not far apart in speed (CPU ~150 t/s, iGPU ~220 t/s). In principle, using both could approach the sum. Three things could spoil that: the shared power budget and memory bus, the cost of synchronising the two devices after each operation, and the slower device holding up the faster one (stragglers).'));
c.push(H2('5.2 Step 1: steady-state headroom'));
c.push(P('Both devices ran independent prefill jobs at the same time for minutes, after a 90-second warm-up so that short turbo boosts did not flatter the result. Package power and clocks were logged every second.'));
c.push(table(['Run', 'Prefill t/s', 'Package power'], [
  ['iGPU alone', '226.6', '31 W'],
  ['CPU alone, 5 threads', '146.6', '33 W'],
  ['Both at once', '218.0 + 135.6 = **353.6**', '48 W, steady'],
], [3500, 3200, 2326]));
c.push(caption('Table 5. Step 1. The combination reaches 1.56x the iGPU alone; each device keeps 93-96% of its solo speed.'));
c.push(H2('5.3 Step 2: synchronisation and stragglers'));
c.push(B('A Vulkan submit-and-wait round trip takes **0.04-0.07 ms**, 0.3-2% of one matmul. Synchronisation is cheap.'));
c.push(B('The CPU is the straggler: its slowest 1% of matmuls take 1.27-1.30x the median, against 1.04-1.08x for the iGPU. A fixed split loses only about 5% to this.'));
c.push(B('Small GPU work pieces are inefficient: a 256-row tile runs the iGPU at only 63-70% of its full-matmul speed.'));
c.push(H2('5.4 Step 3: a real split with real weights'));
c.push(P('A test program loaded every weight of the model and ran one 512-token batch of matmuls under twelve different split schedules, each checked against a 64-bit reference.'));
c.push(table(['Schedule', 'ms per batch', 'vs iGPU only'], [
  ['iGPU only', '1910', '1.00x'],
  ['Row split, no data movement (ideal)', '1368', '1.40x'],
  ['Row split with real activation transfers', '1602', '1.19x'],
  ['Uniform work-stealing, 128-row tiles', '2219', '0.86x'],
  ['**Tensor-parallel FFN split (all costs included)**', '**1459**', '**1.31x**'],
], [5000, 2000, 2026]));
c.push(caption('Table 6. Step 3, selected schedules. Projected TTFT gain: 1.25x at 512 tokens, falling to 1.16x at 4096 because attention stays on the iGPU.'));
c.push(callout('Verdict and why it changed direction', [
  'The best split (each device computes its own slice of the FFN layer and the partial results are added) gives **1.16-1.25x** with no accuracy loss. Splitting every matmul by rows loses most of its gain moving activations over the single memory channel, and work-stealing loses to small-tile inefficiency.',
  'But the iGPU matmuls were running at only 15-35% of peak. Improving the kernels speeds up every prompt with no scheduler change and should beat +20%, so the project switched to kernels first, with the split to be re-measured afterwards.',
]));


// 6 Phase 2
c.push(H1('6. Phase 2: matrix-multiply tiles (Step 4)'));
c.push(H2('6.1 Reasoning'));
c.push(P('A matmul kernel divides the output into tiles. Each workgroup loads a block of weights and a block of activations into fast shared memory and reuses them many times. The tile shape controls the balance between reuse (bigger tiles read memory less often) and occupancy (smaller tiles use fewer registers, so more groups run at once and hide memory latency). The best balance depends on the GPU, so the generic tile was unlikely to be right for Vega 7.'));
c.push(H2('6.2 What was changed'));
c.push(B('A dev patch made the three tile sizes (small, medium, large) settable through environment variables (`GGML_VK_WT_S/M/L`), so they could be swept without rebuilding shaders.'));
c.push(B('**Medium tile:** llama.cpp\'s own GCN tile `256,64,64,32,16,16,2,2,2,1,16` was 1.7-2.0x faster on every matmul with inner dimension 1536.'));
c.push(B('**Large tile for very long inner dimension:** the FFN down-projection (inner dimension 8960) was erratic under sustained load with the medium tile. A 128x128 tile, used only when the inner dimension is at least 8192 (`GGML_VK_WT_L_MIN_K=8192`), made it 1.24-1.42x faster and stable. At 4096 the large tile is slower, hence the threshold.'));
c.push(H2('6.3 Results'));
c.push(table(['Prompt', 'Stock t/s', 'Tuned t/s', 'Speedup', 'TTFT stock', 'TTFT tuned'], [
  ['512', '218.7', '292.8', '**1.34x**', '2.34 s', '1.75 s'],
  ['1024', '211.8', '281.9', '**1.33x**', '4.84 s', '3.63 s'],
  ['2048', '188.8', '243.4', '**1.29x**', '10.85 s', '8.42 s'],
  ['4096', '152.1', '186.3', '**1.22x**', '26.93 s', '21.98 s'],
], [1200, 1500, 1500, 1500, 1663, 1663]));
c.push(caption('Table 7. Step 4 end-to-end on Qwen2.5-1.5B. All prefill matmuls together: 631 -> 998 GFLOPS (1.58x). MUL_MAT operator tests 2928/2928 pass; perplexity identical.'));
c.push(P('**Rejected:** converting activations to 16-bit before the matmul, to halve their memory traffic. It made the FFN down-projection 13-17% slower, which showed that matmul is not limited by activation bandwidth.'));
c.push(P('**Why the gain shrinks with prompt length:** the speedup falls from 1.34x to 1.22x because attention, untouched in this step, grows quadratically with the prompt. After Step 4, attention was about 47% of a 4096-token prefill. That pointed directly at the next step.'));

// 7 Phase 3
c.push(H1('7. Phase 3: the attention tile (Step 5)'));
c.push(H2('7.1 Reasoning'));
c.push(P('Attention compares every prompt token with every earlier token, so its cost grows with the square of the prompt length. After Step 4 it ran at about 140 GFLOPS, a seventh of the tuned matmuls, while doing similar arithmetic. That gap again suggested a poor fit between the kernel\'s tile and this GPU.'));
c.push(H2('7.2 What was done'));
c.push(B('The patch added `GGML_VK_FA_SCALAR`, which sets the attention tile: query rows per workgroup, keys per block, row split, workgroup size, d_split (how many threads share one head dimension), and whether K is staged in shared memory.'));
c.push(B('A dedicated tool (`fa_tune`) timed attention for one 512-token batch at every context length from 512 to 4096, using the model\'s exact shapes, and checked each result against a 64-bit reference.'));
c.push(B('**535 tiles were screened; 308 gave wrong output** even though llama.cpp\'s own support check accepted them. Without the correctness check, the "fastest" tile would have been a broken one.'));
c.push(B('Best tile: `16,16,4,256,16,1,0` (16 query rows, 16 keys, row split 4, 256 threads, d_split 16, K staged in shared memory, which stock enables only on NVIDIA).'));
c.push(table(['Prompt', 'Stock', 'Step 4', 'Step 5', 'Step 5 vs stock', 'TTFT stock -> Step 5'], [
  ['512', '228.0', '311.3', '344.7', '**1.51x**', '2.25 -> 1.49 s'],
  ['2048', '195.6', '255.4', '301.2', '**1.54x**', '10.47 -> 6.80 s'],
  ['4096', '157.4', '193.7', '250.5', '**1.59x**', '26.02 -> 16.35 s'],
], [1100, 1300, 1300, 1300, 1700, 2326]));
c.push(caption('Table 8. Step 5 end-to-end (prefill t/s). Attention alone was 1.92x faster at 4096 tokens. Operator tests: same pass set as stock; perplexity at 2048 context unchanged.'));


// 8 Phase 4
c.push(H1('8. Phase 4: inside the attention shader (Step 6)'));
c.push(H2('8.1 Reasoning: look at what the GPU actually executes'));
c.push(P('Tile tuning had reached its limit, so the next question was what the compiled kernel really does. The patch added `GGML_VK_PIPELINE_ISA=<folder>`, which asks the AMD driver for the machine code it generated (through the Vulkan extension VK_KHR_pipeline_executable_properties). The dump showed:'));
c.push(B('128 vector registers per thread, which allows only 2 waves per SIMD unit, so little latency hiding.'));
c.push(B('An inner loop of 922 instructions, heavy on shared-memory reads and fp16 -> fp32 conversions.'));
c.push(B('**Every 8-byte K/V read split into four 2-byte reads** (`buffer_load_ushort`): the compiler only assumed 2-byte alignment for 16-bit arrays.'));
c.push(H2('8.2 Shader changes tried'));
c.push(P('Each change was put behind one bit of `GGML_VK_FA_OPT`, timed on the same tile, and checked against the reference.'));
c.push(table(['Change', 'Attention time (pp4096)', 'Kept?', 'Why'], [
  ['None (Step 5 tile)', '5356 ms', '-', 'Baseline'],
  ['Read K/V through a 32-bit-pair view so the driver emits 8-byte loads', '4729 ms (1.13x)', 'Yes', 'Fixes the split loads'],
  ['Fused multiply-add for the P x V product', '+1.5% more', 'Yes', 'Fewer instructions'],
  ['Keep each thread\'s query rows in registers', '4184 ms (1.28x with the above)', 'Yes, f32 accumulation only', 'Stops re-reading shared memory every block'],
  ['Prefetch the next K/V block into registers', '0.73x (slower)', 'No', 'Registers 128 -> 146 halves occupancy'],
  ['Store Q and K as fp32 in shared memory', '0.40x (slower)', 'No', 'Doubles shared-memory traffic'],
], [3300, 2000, 1500, 2226]));
c.push(caption('Table 9. Step 6 shader options. The two rejected options show the kernel is limited by shared-memory bandwidth and occupancy, not by arithmetic.'));
c.push(P('**A driver oddity:** keeping queries in registers gives wrong answers on this driver when attention accumulates in 16-bit (about 160 operator tests fail), although the mathematics is identical. With 32-bit accumulation, which llama.cpp uses for model inference, every test passes, so the patch enables it only there.'));
c.push(H2('8.3 Other head sizes and the Gemma bug'));
c.push(P('With 8-byte loads, reading K/V directly beats staging it, so the tile was re-swept, and repeated for the head sizes used by other small models (a per-head-size switch `GGML_VK_FA_SCALAR_HS<n>` was added).'));
c.push(table(['Head size (model)', 'Stock', 'Tuned', 'Speedup', 'Best tile'], [
  ['64 (Llama-3.2-1B)', '7.4 s', '2.95 s', '**2.51x**', '8,32,4,256,8,0,0'],
  ['80 (Phi-2)', '19.9 s', '8.2 s', '**2.44x**', '8,32,4,256,4,0,0'],
  ['96 (Phi-3-mini)', '27.6 s', '8.9 s', '**3.11x**', '8,32,4,256,8,0,0'],
  ['128 (Qwen2.5-1.5B)', '10.2 s', '3.8 s', '**2.68x**', '8,16,2,128,16,0,0'],
  ['256 (Gemma-2-2B)', '140 s', '5.3 s', '**26x**', '8,16,4,256,16,1,0'],
], [2400, 1300, 1300, 1300, 2726]));
c.push(caption('Table 10. Attention time for a whole 4096-token prefill, model-shaped synthetic data, all results checked against a 64-bit reference.'));
c.push(callout('The head-size-256 bug', [
  'From 1024 keys on, stock llama.cpp raises the attention tile to 16 query rows. At head size 256 that needs **252 registers plus 736 bytes of spill memory per thread**, and each attention call gets about **31x slower** (19 ms -> 607 ms at 2048 keys).',
  'llama.cpp already caps the rows at 8 for head sizes above 128, but only on Qualcomm GPUs. Applying the same cap here (one line) takes 4096-token attention from 140 s to 18.8 s with nothing else changed.',
], 'FDF2E9', 'C55A11'));
c.push(H2('8.4 End-to-end after Step 6'));
c.push(table(['Prompt', 'Stock t/s', 'Step 5 t/s', 'Step 6 t/s', 'vs stock', 'TTFT stock -> Step 6'], [
  ['512', '223.3', '329.5', '337.1', '**1.51x**', '2.29 -> 1.52 s'],
  ['1024', '215.2', '322.1', '334.9', '**1.56x**', '4.76 -> 3.06 s'],
  ['2048', '192.1', '293.1', '311.9', '**1.62x**', '10.66 -> 6.57 s'],
  ['4096', '155.0', '246.6', '273.5', '**1.76x**', '26.43 -> 14.98 s'],
], [1100, 1350, 1350, 1350, 1300, 2576]));
c.push(caption('Table 11. Qwen2.5-1.5B, final configuration. Decode 17.80 -> 17.99 t/s (unchanged). Perplexity 6.0478 -> 6.0456 (+/- 0.09). Operator tests: exactly the stock failing set (73 pre-existing failures at head sizes 512/576).'));


// 9 Phase 5
c.push(H1('9. Phase 5: real models (Step 7)'));
c.push(P('Steps 5 and 6 tuned other head sizes on synthetic data shaped like real models. Step 7 downloaded two real models (bartowski Q4_K_M GGUFs) to confirm the gains, and the Gemma bug, end to end. Three configurations ran on the same library: stock, "cap" (only the one-line row cap), and fully tuned.'));
c.push(table(['Prompt', 'Stock t/s', 'Cap t/s', 'Tuned t/s', 'Cap vs stock', 'Tuned vs stock', 'TTFT stock -> tuned'], [
  ['512', '147.4', '149.1', '206.4', '1.01x', '**1.40x**', '3.47 -> 2.48 s'],
  ['1024', '75.7', '137.5', '194.8', '1.82x', '**2.57x**', '13.52 -> 5.26 s'],
  ['2048', '43.0', '119.1', '166.8', '2.77x', '**3.88x**', '47.65 -> 12.28 s'],
  ['4096', '23.7', '93.0', '130.3', '3.93x', '**5.50x**', '172.97 -> 31.43 s'],
], [900, 1100, 1100, 1150, 1300, 1400, 2076]));
c.push(caption('Table 12. Gemma-2-2B-it. Stock speed halves exactly at 1024 tokens, where the bug starts. Perplexity: stock and cap bit-identical (8.3574), tuned 8.3561.'));
c.push(table(['Prompt', 'Stock t/s', 'Tuned t/s', 'Speedup', 'TTFT stock', 'TTFT tuned'], [
  ['512', '315.7', '457.0', '**1.45x**', '1.62 s', '1.12 s'],
  ['1024', '294.4', '443.4', '**1.51x**', '3.48 s', '2.31 s'],
  ['2048', '261.1', '413.6', '**1.58x**', '7.84 s', '4.95 s'],
  ['4096', '210.0', '357.5', '**1.70x**', '19.51 s', '11.46 s'],
], [1200, 1500, 1500, 1500, 1663, 1663]));
c.push(caption('Table 13. Llama-3.2-1B-Instruct. Perplexity 8.8052 -> 8.8022. Decode unchanged.'));


// 10 Step 8
c.push(H1('10. Phase 6: the matmul inner loop (Step 8)'));
c.push(H2('10.1 Reasoning'));
c.push(P('After Step 7, a profile of a 4096-token prompt showed matrix multiplies still at 67% of prefill time, and the FFN down-projection about 30% slower than the FFN up-projection although both do the same amount of arithmetic. Two questions decided what to do next: what arithmetic the kernel really uses, and where its instructions go. Both are answered by the GPU machine code, so the ISA dump from Step 6 was pointed at the matmul shader.'));
c.push(H2('10.2 What the machine code showed'));
c.push(B('On this GPU llama.cpp already multiplies in **packed 16-bit math** (two multiply-adds per instruction, `v_pk_fma_f16`). The relevant ceiling is therefore the 3.2 TFLOPS fp16 peak: FFN-up ran at 34% of it and FFN-down at 24%, so there was real headroom.'));
c.push(B('In the large tile\'s inner loop, only **64 of 208 instructions were multiply-adds**. At the end of every loop pass, the driver split each packed accumulator into two 16-bit halves (64 move instructions) and packed them back together at the top of the next pass (32 more). That work produces nothing; it is how the AMD compiler handles 16-bit pairs that live across a loop.'));
c.push(H2('10.3 The fix'));
c.push(P('A new option (`GGML_VK_MM_OPT=1`, a specialization constant in llama.cpp\'s matmul shader) keeps the accumulators as plain 32-bit integers across the loop and reinterprets them as 16-bit pairs only for the multiply-add. Reinterpreting is free, the arithmetic is identical, and the compiler no longer splits anything. The same idea fixed the attention loads in Step 6: give this compiler 32-bit types and it behaves.'));
c.push(table(['Measure', 'Before', 'After'], [
  ['Inner-loop instructions (large tile)', '208', '113'],
  ['of which multiply-adds', '64 (31%)', '64 (57%)'],
  ['Registers per thread', '107', '99'],
  ['FFN down-projection, one 512-token batch', '16.9 ms (831 GFLOPS)', '10.9 ms (1289 GFLOPS), **1.55x**'],
  ['All matmuls, one 512-token batch (with new tile rule)', '1289 ms', '1048 ms, **1.23x**'],
], [4200, 2200, 2626], { numeric: false }));
c.push(caption('Table 14. Step 8 matmul fix. The error against the 64-bit reference is unchanged; MUL_MAT 2928/2928 and MUL_MAT_ID 1506/1506 operator tests pass.'));
c.push(P('With the artifact gone, the large tile became the faster choice for every weight with at least 1024 rows, not only for very long inner dimensions. The tile rule therefore changed from "large tile when the inner dimension is at least 8192" to "large tile when the weight has at least 1024 rows" (`GGML_VK_WT_L_MIN_M=1024`). Step 4\'s finding that the large tile was slower at shorter inner dimensions was partly this same artifact.'));
c.push(H2('10.4 End-to-end result'));
c.push(table(['Prompt', 'Stock t/s', 'Step 6 t/s', 'Step 8 t/s', 'vs stock', 'vs Step 6', 'TTFT stock -> Step 8'], [
  ['512', '226.0', '344.4', '392.3', '**1.74x**', '1.14x', '2.27 -> 1.31 s'],
  ['1024', '217.8', '340.7', '391.9', '**1.80x**', '1.15x', '4.70 -> 2.61 s'],
  ['2048', '194.4', '317.6', '362.4', '**1.86x**', '1.14x', '10.53 -> 5.65 s'],
  ['4096', '156.6', '275.5', '306.3', '**1.96x**', '1.11x', '26.16 -> 13.37 s'],
], [900, 1150, 1150, 1150, 1150, 1150, 2376]));
c.push(caption('Table 15. Qwen2.5-1.5B, 3 rotated rounds x 2 repetitions. Every round ranks Step 8 above Step 6 above stock. Decode unchanged (18.7 t/s). Perplexity 6.0456 for Step 6 and Step 8, bit-identical.'));

// 11 Side investigations
c.push(H1('11. Side investigations'));
c.push(table(['Question', 'Finding'], [
  ['Do bartowski or Thireus model files run faster?', 'The uploader does not matter; the format does. bartowski IQ4_XS: same perplexity, 1.04x prefill, 1.07x decode. Q4_0: 1.06x prefill and 1.19x decode but +1.3% perplexity. Thireus publishes no Qwen2.5-1.5B and targets ik_llama formats.'],
  ['Does a quantized KV cache speed up prefill?', 'No. q4_0 KV was 0.93x at 4096 tokens; decode at depth gained 1.08x. llama.cpp already applies a Hadamard rotation when the KV cache is quantized.'],
  ['Does TurboQuant-style "attention without dequantization" help?', 'Validated before applying, then not applied: the rotation is already in llama.cpp, lookup tables do the same work as dequantization on a GPU, and the 1-bit residual formula as commonly quoted is biased (the paper\'s estimator is asymmetric).'],
  ['Does leaving a CPU core for the GPU driver help?', 'Inside one process, 5 and 6 threads give the same hybrid speed; 5 has lower variance. A safe default, not a rule.'],
], [3000, 6026], { numeric: false }));
c.push(caption('Table 16. Questions answered along the way.'));

// 11 Upstream
c.push(H1('12. Upstream engagement'));
c.push(P('llama.cpp asks contributors to discuss before sending large changes, and has explicit rules for AI-assisted contributions: disclose the assistant, keep posts short, and put long data in collapsible sections. The work was therefore reported as one issue rather than a batch of pull requests.'));
c.push(B('**Issue #34519** (13 December 2026): the head-size-256 spill with the one-line fix, plus the other findings (split 16-bit loads, queries in registers, tile choices, the disabled GCN matmul tile) and a request for owners of other AMD GCN/Vega GPUs to reproduce. It states that the work was done with help from Claude Code.'));
c.push(B('**Follow-up comment:** the real Gemma-2-2B numbers from Step 7, showing the cap alone gives 3.9x at 4096 tokens with bit-identical perplexity.'));
c.push(B('**Next upstream step, if maintainers agree:** a small pull request with the cap. llama.cpp allows a new contributor one open pull request at a time.'));


// 12 Now
c.push(H1('13. Where the time goes now, and what is next'));
c.push(P('A profile of the Step 6/7 configuration on a 4096-token Qwen2.5-1.5B prompt (15.4 s in total, matching the 15.0 s end-to-end result) showed where the time went; it is what led to Step 8:'));
c.push(table(['Operation', 'Share', 'Time', 'Speed'], [
  ['FFN up/gate matmul (1536 -> 8960)', '34%', '5.2 s', '~1.08 TFLOPS'],
  ['Attention', '25%', '3.9 s', '640 -> 400 GFLOPS as context grows'],
  ['FFN down matmul (8960 -> 1536)', '26%', '4.0 s', '**720-780 GFLOPS**'],
  ['Attention projections (Q/K/V/O)', '7%', '1.1 s', '~1.0 TFLOPS'],
  ['SwiGLU, residual add, norm, RoPE', '7.5%', '1.2 s', 'memory-bound'],
], [3600, 1000, 1200, 3226]));
c.push(caption('Table 17. Per-operation profile before Step 8 (GGML_VK_PERF_LOGGER). Step 8 has since made the FFN down matmul 1.55x and all matmuls 1.23x faster.'));
c.push(H2('13.1 Ranked next steps'));
c.push(N('**Done in Step 8: FFN down-projection and the matmul machine code.** The cause was not the long inner dimension but a compiler artifact; fixing it gave 1.23x on all matmuls and 1.11-1.15x end to end. Remaining matmul overhead: packing pairs of rows for each packed multiply-add (about 1 instruction per 4 in the medium tile), which a different shared-memory layout could remove.', 'num2'));
c.push(N('**Faster attention (up to ~12% at 4096 tokens).** It runs at 40-60% of matmul speed. Closing the gap needs the shader to handle several query rows per thread (register blocking); hard, uncertain payoff.', 'num2'));
c.push(N('**Activation memory (about 5%).** Between operations, activations go to RAM in 32-bit form; the 512 x 8960 FFN intermediate is 18 MB per layer per batch. Fusing SwiGLU and the residual add into the matmul\'s final stage removes those round trips. 16-bit activations were already measured slower, and the intermediate is too large for on-chip memory, so ~5% is the ceiling.', 'num2'));
c.push(N('**Re-measure the CPU + iGPU split.** The iGPU is now 1.5-1.76x faster than when the split was measured, so the CPU\'s share shrinks; the expected gain is roughly 1.05-1.10x. Re-running Step 3 on the tuned library settles it.', 'num2'));
c.push(N('**Prompt caching (largest real-world win).** In chat and agent use most of each prompt repeats. Reusing its saved state (llama-server cache reuse, saved slots) means only new tokens need prefill, which no kernel change can match.', 'num2'));
c.push(P('Step 8 already took a 4096-token prompt from 14.9 s to 13.4 s. Items 2 and 3 together might reach roughly 11-12 s.'));

// 13 Reproduce
c.push(H1('14. How to reproduce'));
c.push(P('Apply `patches/ggml-vulkan-wt-override.patch` to llama.cpp b13083, build `ggml-vulkan.dll`, then set these environment variables before running any llama.cpp program. Without them the library behaves exactly like stock.'));
c.push(table(['Variable', 'Value', 'Effect'], [
  ['GGML_VK_WT_M', '256,64,64,32,16,16,2,2,2,1,16', 'GCN medium matmul tile'],
  ['GGML_VK_WT_L', '256,128,128,32,64,64,2,4,4,1,64', 'Large matmul tile'],
  ['GGML_VK_WT_L_MIN_M', '1024', 'Use the large tile only for weights with >= 1024 rows (replaces GGML_VK_WT_L_MIN_K=8192 from Step 4)'],
  ['GGML_VK_MM_OPT', '1', 'Matmul accumulators kept as 32-bit across the loop (Step 8)'],
  ['GGML_VK_FA_OPT', '19', 'Attention shader options: 8-byte loads, fused P x V, queries in registers'],
  ['GGML_VK_FA_SCALAR', '8,16,2,128,16,0,0', 'Attention tile for head size 128'],
  ['GGML_VK_FA_SCALAR_HS64', '8,32,4,256,8,0,0', 'Attention tile for head size 64'],
  ['GGML_VK_FA_SCALAR_HS256', '8,16,4,256,16,1,0 (or just 8 for the fix alone)', 'Attention tile for head size 256'],
], [2700, 3200, 3126], { numeric: false }));
c.push(caption('Table 18. Settings of the final configuration.'));
c.push(P('Scripts in the repository reproduce every table: `step1`-`step3` (CPU+iGPU split), `step4-*` (matmul tiles), `step5-*` (attention tile sweep, end-to-end, perplexity), `step6-*` (shader options, end-to-end, perplexity), `step7-models.ps1` (real models) and `step8-e2e.ps1` (matmul fix). Raw results are in `results/`.'));
c.push(H2('14.1 Timeline'));
c.push(table(['Date', 'Milestone'], [
  ['9 Dec 2026', 'Baseline measured; lab set up (llama.cpp b13083, own Vulkan build)'],
  ['11 Dec 2026', 'Steps 1-3: CPU+iGPU split study, verdict: kernels first'],
  ['12 Dec 2026', 'Step 4 matmul tiles; Step 5 attention tile; Step 6 shader changes, head sizes, Gemma bug; repository made public'],
  ['13 Dec 2026', 'Issue #34519 posted; Step 7 real-model confirmation; follow-up comment posted; Step 8 matmul fix (1.96x over stock at 4096 tokens)'],
], [2000, 7026], { numeric: false }));

// Glossary
c.push(H1('Appendix: glossary'));
c.push(table(['Term', 'Meaning'], [
  ['Prefill', 'Reading the prompt: all prompt tokens are processed in batches before the first output token.'],
  ['Decode', 'Generating the answer one token at a time.'],
  ['TTFT', 'Time to first token: prompt length divided by prefill speed, plus a little overhead.'],
  ['Ubatch', 'The batch of prompt tokens processed at once on the GPU (512 here).'],
  ['Tile', 'The block of the output one GPU workgroup computes; its shape decides data reuse and register use.'],
  ['Wave64 / SIMD', 'On GCN, 64 threads execute together as one wave; each compute unit has 4 SIMD units.'],
  ['VGPR', 'Vector register. More registers per thread means fewer waves can run at once (lower occupancy).'],
  ['Spill', 'When a kernel needs more registers than exist, values go to slow memory; often a large slowdown.'],
  ['LDS / shared memory', 'Fast on-chip memory shared by a workgroup (64 KB here).'],
  ['ISA', 'The GPU machine code the driver produces from a shader.'],
  ['Head size', 'Width of each attention head (64-256 for small models); it changes the attention kernel\'s register needs.'],
  ['Perplexity', 'A standard measure of how well a model predicts text; an unchanged value means unchanged output quality.'],
  ['f64 reference', 'The same computation in 64-bit floating point on the CPU, used to check every GPU variant.'],
], [2200, 6826], { numeric: false }));

// ---------- document ----------
const doc = new Document({
  creator: 'igpu-hybrid', title: 'Faster Prompt Processing on a Laptop iGPU',
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: 34, bold: true, color: ACCENT },
        paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, outlineLevel: 0,
          border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: 'C9D7E8', space: 4 } } } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: 27, bold: true, color: '2E75B6' },
        paragraph: { spacing: { before: 260, after: 120 }, keepNext: true, outlineLevel: 1 } },
      { id: 'Heading3', name: 'Heading 3', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: 23, bold: true, color: '404040' },
        paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [
    { reference: 'bullets', levels: [
      { level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } },
      { level: 1, format: LevelFormat.BULLET, text: '–', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 1080, hanging: 270 } } } }] },
    { reference: 'num1', levels: [{ level: 0, format: LevelFormat.DECIMAL, text: '%1.', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 360 } } } }] },
    { reference: 'num2', levels: [{ level: 0, format: LevelFormat.DECIMAL, text: '%1.', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 360 } } } }] },
  ] },
  sections: [{
    properties: { page: { margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } }, titlePage: true },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: 'Faster prompt processing on a laptop iGPU', size: 16, color: '808080' })] })] }) },
    footers: {
      default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: ['Page ', PageNumber.CURRENT, ' of ', PageNumber.TOTAL_PAGES], size: 16, color: '808080' })] })] }),
      first: new Footer({ children: [new Paragraph({ children: [] })] }),
    },
    children: c,
  }],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(process.argv[2], buf); console.log('wrote', process.argv[2], buf.length); });
