//! Phase 1 telemetry tests:
//! 1. Deterministic CPU-vs-GPU parity for GPU-fused `k_argmax1`/`k_argmax2` telemetry
//!    (`top1_minus_top2_margin`, `shannon_entropy`) across full 200,064 vocab & edge cases.
//! 2. Non-blocking 2-in-flight greedy decode telemetry readback via `DecodeBackend`.
//! 3. Live M4 Metal test (`INKLING_TEST_GGUF`) verifying live telemetry parity and throughput.

use inkling::engine::{
    reference_argmax_telemetry, unpack_telemetry, ArgmaxArgs, Engine, StepTelemetry,
};
use inkling::metal::{Enc, Gpu};
use inkling::sampler::Sampler;
use inkling::session::{
    generate_with_backend_telemetry, DecodeBackend, DecodeState, Session, Stats,
};
use inkling::tokenizer::Tokenizer;
use objc2_metal::{MTLBuffer, MTLCommandBuffer};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

const VOCAB: usize = 200_064;

fn metal_src() -> String {
    format!(
        "{}\n{}",
        include_str!("../src/kernels.metal"),
        include_str!("../src/prefill.metal")
    )
}

fn with_gpu<R>(f: impl FnOnce(&Gpu) -> R) -> R {
    static GPU: OnceLock<Mutex<Gpu>> = OnceLock::new();
    let guard = GPU
        .get_or_init(|| Mutex::new(Gpu::new(&metal_src(), &[])))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    f(&guard)
}

/// Deterministic xorshift64* PRNG.
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn next_f32(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }
}

fn run_gpu_argmax_telemetry(gpu: &Gpu, logits: &[f32], out_index: u32) -> (u32, StepTelemetry) {
    let n = logits.len();
    let nparts = 128u32;
    let part_off = n.next_multiple_of(64) as u32;
    let total_f32 = part_off as usize + (nparts as usize) * 5 + 64;
    let mut act_data = vec![0.0f32; total_f32];
    act_data[..n].copy_from_slice(logits);

    let act_bytes = unsafe {
        std::slice::from_raw_parts(act_data.as_ptr() as *const u8, act_data.len() * 4)
    };
    let act_buf = gpu.buffer_with(act_bytes);
    let toks_buf = gpu.buffer(((out_index as usize) + 4) * 4);
    let telem_buf = gpu.buffer(((out_index as usize) + 4) * 4);

    let args = ArgmaxArgs {
        logits_off: 0,
        n: n as u32,
        part_off,
        nparts,
        out_index,
        pad: [0; 3],
    };

    let cb = gpu.cmd();
    let e = Enc::new(&cb);
    e.buf(&act_buf, 0, 2);
    e.buf(&toks_buf, 0, 6);
    e.buf(&telem_buf, 0, 8);
    e.pso(&gpu.pso("k_argmax1"));
    e.bytes(&args, 5);
    e.dispatch((nparts as usize, 1, 1), 1024);
    e.barrier();
    e.pso(&gpu.pso("k_argmax2"));
    e.bytes(&args, 5);
    e.dispatch((1, 1, 1), 32);
    e.end();
    cb.commit();
    cb.waitUntilCompleted();

    let tok = unsafe { *(toks_buf.contents().as_ptr() as *const i32).add(out_index as usize) as u32 };
    let packed =
        unsafe { *(telem_buf.contents().as_ptr() as *const u32).add(out_index as usize) };
    (tok, unpack_telemetry(packed))
}

fn assert_f16_close(label: &str, got: f32, want: f32) {
    assert!(
        got.is_finite(),
        "{label}: GPU value is non-finite ({got}), expected {want}"
    );
    let tol = 0.01f32.max(want.abs() * 0.005);
    let diff = (got - want).abs();
    assert!(
        diff <= tol,
        "{label}: mismatch got={got:.6} want={want:.6} diff={diff:.6} tol={tol:.6}"
    );
}

#[test]
fn gpu_argmax_telemetry_matches_cpu_reference() {
    with_gpu(|gpu| {
        let mut rng = Rng::new(0x1234_5678_9ABC_DEF0);

        let mut peaked: Vec<f32> = (0..VOCAB).map(|_| rng.next_f32() * 2.0 - 5.0).collect();
        peaked[42_123] = 14.5;
        peaked[100_007] = 9.25;
        peaked[7] = 8.0;

        let mut ambiguous: Vec<f32> = (0..VOCAB).map(|_| rng.next_f32() * 3.0).collect();
        ambiguous[199_999] = 6.12;
        ambiguous[5] = 5.98;
        ambiguous[1024] = 5.85;

        let mut tied = vec![-2.0f32; 4096];
        tied[1234] = 7.5;
        tied[3000] = 7.5;
        tied[500] = 4.0;

        let uniform = vec![3.25f32; 2048];

        let mut shifted: Vec<f32> = (0..8192).map(|_| 500.0 + rng.next_f32() * 2.0).collect();
        shifted[777] = 508.5;
        shifted[888] = 506.0;

        let mut masked = vec![f32::NEG_INFINITY; 4096];
        masked[10] = 3.0;
        masked[2049] = 2.0;
        masked[4000] = 1.0;

        let single = vec![4.2f32];
        let small: Vec<f32> = (0..37).map(|i| (i as f32) * 0.15 - 2.0).collect();

        let cases: Vec<(&str, &[f32], u32)> = vec![
            ("peaked_200k", &peaked, 3),
            ("ambiguous_200k", &ambiguous, 7),
            ("tied_4096", &tied, 1),
            ("uniform_2048", &uniform, 2),
            ("shifted_8192", &shifted, 4),
            ("masked_neginf", &masked, 5),
            ("single_1", &single, 0),
            ("small_37", &small, 6),
        ];

        for (name, logits, out_idx) in cases {
            let (ref_tok, ref_t) = reference_argmax_telemetry(logits);
            let (gpu_tok, gpu_t) = run_gpu_argmax_telemetry(gpu, logits, out_idx);
            assert_eq!(gpu_tok, ref_tok, "{name}: argmax token mismatch");
            assert_f16_close(&format!("{name}.margin"), gpu_t.margin, ref_t.margin);
            assert_f16_close(&format!("{name}.entropy"), gpu_t.entropy, ref_t.entropy);
        }
    });
}

struct MockTelemetryBackend {
    max_ctx: usize,
    inflight_count: RefCell<usize>,
    max_inflight: RefCell<usize>,
    toks: RefCell<Vec<u32>>,
    telem: RefCell<Vec<StepTelemetry>>,
    scripted: RefCell<VecDeque<(u32, StepTelemetry)>>,
}

impl DecodeBackend for MockTelemetryBackend {
    type Step = usize;
    fn max_ctx(&self) -> usize {
        self.max_ctx
    }
    fn release_batch(&self) {}
    fn sample_logits(&self, _sampler: &mut Sampler) -> u32 {
        0
    }
    fn set_token(&self, pos: usize, tok: u32) {
        self.toks.borrow_mut()[pos] = tok;
    }
    fn gen_reserve(&self, _pos: usize) {}
    fn gen_capacity(&self) -> usize {
        self.max_ctx
    }
    fn launch_step(&self, pos: usize, _argmax: bool) -> Self::Step {
        let mut c = self.inflight_count.borrow_mut();
        *c += 1;
        let mut m = self.max_inflight.borrow_mut();
        if *c > *m {
            *m = *c;
        }
        if let Some((tok, t)) = self.scripted.borrow_mut().pop_front() {
            self.toks.borrow_mut()[pos + 1] = tok;
            self.telem.borrow_mut()[pos + 1] = t;
        }
        pos
    }
    fn wait_step(&self, _step: &Self::Step) {
        let mut c = self.inflight_count.borrow_mut();
        *c -= 1;
    }
    fn token_at(&self, pos: usize) -> u32 {
        self.toks.borrow()[pos]
    }
    fn telemetry_at(&self, pos: usize) -> StepTelemetry {
        self.telem.borrow()[pos]
    }
}

#[test]
fn two_in_flight_greedy_decode_streams_telemetry_without_stalling() {
    let mut scripted = VecDeque::new();
    for i in 1..=8u32 {
        scripted.push_back((
            100 + i,
            StepTelemetry {
                margin: i as f32 * 0.5,
                entropy: 1.0 + i as f32 * 0.1,
            },
        ));
    }
    let mut telem = vec![StepTelemetry::default(); 64];
    telem[10] = StepTelemetry {
        margin: 4.25,
        entropy: 0.75,
    };
    let backend = MockTelemetryBackend {
        max_ctx: 64,
        inflight_count: RefCell::new(0),
        max_inflight: RefCell::new(0),
        toks: RefCell::new(vec![0; 64]),
        telem: RefCell::new(telem),
        scripted: RefCell::new(scripted),
    };
    let mut n_past = 10usize;
    let mut pending = None;
    let mut stats = Stats::default();
    let mut state = DecodeState {
        eos: 999,
        n_past: &mut n_past,
        pending: &mut pending,
        stats: &mut stats,
    };
    let mut sampler = Sampler::new(0.0, 0, 1.0, 1.0, 0);
    let mut observed: Vec<(u32, StepTelemetry)> = Vec::new();
    let n = generate_with_backend_telemetry(&backend, &mut state, 100, 6, &mut sampler, |tok, t| {
        observed.push((tok, t));
        true
    });

    assert_eq!(n, 6);
    assert_eq!(
        *backend.max_inflight.borrow(),
        2,
        "greedy decode must maintain 2 steps in flight"
    );
    assert_eq!(observed[0], (100, StepTelemetry { margin: 4.25, entropy: 0.75 }));
    for (i, &(tok, telem)) in observed.iter().enumerate().take(6).skip(1) {
        assert_eq!(tok, 100 + i as u32);
        assert_eq!(telem.margin, i as f32 * 0.5);
        assert_eq!(telem.entropy, 1.0 + i as f32 * 0.1);
    }
}

#[test]
#[ignore = "requires local Inkling-2-Mini GGUF via INKLING_TEST_GGUF and Metal GPU"]
fn live_m4_telemetry_parity_and_throughput() {
    let model_path = std::env::var("INKLING_TEST_GGUF")
        .expect("set INKLING_TEST_GGUF to path of Inkling-2-Mini GGUF");
    let eng = Engine::load(&model_path, 2048);
    let tk = Tokenizer::load(&eng.g);

    let prompt_text = "Explain in detail how Apple Silicon unified memory works for LLM KV cache paging:";
    let prompt = tk.encode(prompt_text, true);
    eng.reset();
    let mut sess = Session::new(&eng, &tk);
    let first = sess.prefill(&prompt);
    let gpu_t0 = eng.telemetry_at(prompt.len());
    let (ref_tok0, ref_t0) = reference_argmax_telemetry(&eng.logits());
    assert_eq!(first, ref_tok0, "live prefill argmax mismatch");
    assert_f16_close("live.prefill.margin", gpu_t0.margin, ref_t0.margin);
    assert_f16_close("live.prefill.entropy", gpu_t0.entropy, ref_t0.entropy);
    eprintln!(
        "[phase1] prefill parity OK: tok={first} gpu=({:.3}, {:.3}) cpu=({:.3}, {:.3})",
        gpu_t0.margin, gpu_t0.entropy, ref_t0.margin, ref_t0.entropy
    );

    eng.reset();
    let mut sess = Session::new(&eng, &tk);
    let first = sess.prefill(&prompt);
    let mut sampler = Sampler::new(0.0, 0, 1.0, 1.0, 0);
    let mut telems = Vec::with_capacity(128);
    let t0 = Instant::now();
    let n_gen = sess.generate_with_telemetry(first, 128, &mut sampler, |_tok, t| {
        telems.push(t);
        true
    });
    let elapsed = t0.elapsed().as_secs_f64();
    let tps = n_gen as f64 / elapsed;
    eprintln!(
        "[phase1] 2-in-flight greedy + telemetry: {n_gen} tok in {:.3}s = {:.2} tok/s",
        elapsed, tps
    );
    assert!(n_gen >= 64, "expected >= 64 generated tokens, got {n_gen}");
    assert!(
        telems.iter().all(|t| t.margin.is_finite() && t.entropy.is_finite() && t.margin >= 0.0 && t.entropy >= 0.0),
        "all telemetry values must be finite and non-negative"
    );
    assert!(
        tps >= 78.0,
        "2-in-flight greedy decode with telemetry regressed below 78 tok/s: {tps:.2} tok/s"
    );
}
