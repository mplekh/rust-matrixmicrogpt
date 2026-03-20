use crate::algebra::*;
use crate::mt19937_rng::PythonRandom;

const FLASH_BLOCK: usize = 4;
const N_STREAMS: usize = 2;

fn ceil_div(a: usize, b: usize) -> usize {
    (a + b - 1) / b
}

pub struct AdamState {
    pub m: Matrix,
    pub v: Matrix,
}

// ------------------------------------------------------------
// Forward cache
// ------------------------------------------------------------

pub struct Cache {
    pub ids: Vec<usize>,
    pub seq_len: usize,

    pub embeddings: Matrix,
    pub embed_rms: Vec<f32>,

    // HC attention stage
    pub hc_attn_mixed: [Matrix; 2],
    pub hc_attn_y: Matrix,
    pub hc_attn_aggregated: Matrix,
    pub attn_norm: Matrix,
    pub attn_rms: Vec<f32>,

    pub queries: Matrix,
    pub keys: Matrix,
    pub values: Matrix,
    pub attn_output: Matrix,
    pub attn_m_by_head: Vec<Vec<f32>>,
    pub attn_l_by_head: Vec<Vec<f32>>,

    // HC MLP stage
    pub hc_mlp_streams_in: [Matrix; 2],
    pub hc_mlp_mixed: [Matrix; 2],
    pub hc_mlp_y: Matrix,
    pub hc_mlp_aggregated: Matrix,
    pub mlp_norm: Matrix,
    pub mlp_rms: Vec<f32>,

    pub mlp_hidden: Matrix,
    pub mlp_hidden_relu: Matrix,

    // HC contraction
    pub hc_streams_final: [Matrix; 2],
    pub final_hidden: Matrix,
}

// ------------------------------------------------------------
// GPT
// ------------------------------------------------------------

pub struct GPT {

    pub n_embd: usize,
    pub n_head: usize,
    pub head_dim: usize,

    pub wte: Matrix,
    pub wpe: Matrix,

    pub attn_wq: Matrix,
    pub attn_wk: Matrix,
    pub attn_wv: Matrix,
    pub attn_wo: Matrix,

    pub mlp_fc1: Matrix,
    pub mlp_fc2: Matrix,

    pub lm_head: Matrix,

    // mHC parameters
    pub hc_attn_t: Matrix,
    pub hc_attn_alpha: Matrix,
    pub hc_attn_beta: Matrix,
    pub hc_mlp_t: Matrix,
    pub hc_mlp_alpha: Matrix,
    pub hc_mlp_beta: Matrix,
    pub hc_contract: Matrix,

    pub adam: Vec<AdamState>,
}

fn flash_attention_forward_head(
    queries: &Matrix,
    keys: &Matrix,
    values: &Matrix,
    attn_output: &mut Matrix,
    head_start: usize,
    head_end: usize,
    head_dim: usize,
    seq_len: usize,
) -> (Vec<f32>, Vec<f32>) {
    let scale = 1.0 / (head_dim as f32).sqrt();
    let num_q_blocks = ceil_div(seq_len, FLASH_BLOCK);
    let num_k_blocks = ceil_div(seq_len, FLASH_BLOCK);

    let mut m = vec![f32::NEG_INFINITY; seq_len];
    let mut l = vec![0.0f32; seq_len];

    for bq in 0..num_q_blocks {
        let q_start = bq * FLASH_BLOCK;
        let q_end = (q_start + FLASH_BLOCK).min(seq_len);

        for bk in 0..num_k_blocks {
            let k_start = bk * FLASH_BLOCK;
            let k_end = (k_start + FLASH_BLOCK).min(seq_len);

            if k_start > q_end - 1 {
                break;
            }

            for q in q_start..q_end {
                let actual_k_len = k_end - k_start;
                let mut scores = [0.0f32; FLASH_BLOCK];

                for ki in 0..actual_k_len {
                    let k = k_start + ki;
                    let mut dot = 0.0f32;
                    for r in head_start..head_end {
                        dot += keys[(r, k)] * queries[(r, q)];
                    }
                    scores[ki] = dot * scale;
                }

                for ki in 0..actual_k_len {
                    let k = k_start + ki;
                    if k > q {
                        scores[ki] = f32::NEG_INFINITY;
                    }
                }

                let mut block_max = f32::NEG_INFINITY;
                for ki in 0..actual_k_len {
                    if scores[ki] > block_max {
                        block_max = scores[ki];
                    }
                }

                let m_new = m[q].max(block_max);

                let old_scale = if m[q] == f32::NEG_INFINITY {
                    0.0
                } else {
                    (m[q] - m_new).exp()
                };

                let mut p = [0.0f32; FLASH_BLOCK];
                let mut p_sum = 0.0f32;
                for ki in 0..actual_k_len {
                    if scores[ki] != f32::NEG_INFINITY {
                        p[ki] = (scores[ki] - m_new).exp();
                    }
                    p_sum += p[ki];
                }

                let l_new = old_scale * l[q] + p_sum;

                if l_new == 0.0 {
                    m[q] = m_new;
                    l[q] = l_new;
                    continue;
                }

                let rescale_old = old_scale * l[q] / l_new;
                let scale_new = 1.0 / l_new;

                for r in head_start..head_end {
                    attn_output[(r, q)] *= rescale_old;
                    for ki in 0..actual_k_len {
                        let k = k_start + ki;
                        attn_output[(r, q)] += scale_new * p[ki] * values[(r, k)];
                    }
                }

                m[q] = m_new;
                l[q] = l_new;
            }
        }
    }

    (m, l)
}

fn flash_attention_backward_head(
    attn_output_grad: &Matrix,
    queries: &Matrix,
    keys: &Matrix,
    values: &Matrix,
    attn_output: &Matrix,
    m_vec: &[f32],
    l_vec: &[f32],
    queries_grad: &mut Matrix,
    keys_grad: &mut Matrix,
    values_grad: &mut Matrix,
    head_start: usize,
    head_end: usize,
    head_dim: usize,
    seq_len: usize,
) {
    let scale = 1.0 / (head_dim as f32).sqrt();
    let num_q_blocks = ceil_div(seq_len, FLASH_BLOCK);
    let num_k_blocks = ceil_div(seq_len, FLASH_BLOCK);

    let mut d_vec = vec![0.0f32; seq_len];
    for q in 0..seq_len {
        for r in head_start..head_end {
            d_vec[q] += attn_output_grad[(r, q)] * attn_output[(r, q)];
        }
    }

    for bq in 0..num_q_blocks {
        let q_start = bq * FLASH_BLOCK;
        let q_end = (q_start + FLASH_BLOCK).min(seq_len);

        for bk in 0..num_k_blocks {
            let k_start = bk * FLASH_BLOCK;
            let k_end = (k_start + FLASH_BLOCK).min(seq_len);

            if k_start > q_end - 1 {
                break;
            }

            for q in q_start..q_end {
                if l_vec[q] == 0.0 {
                    continue;
                }

                let actual_k_len = k_end - k_start;

                for ki in 0..actual_k_len {
                    let k = k_start + ki;

                    let mut dot = 0.0f32;
                    for r in head_start..head_end {
                        dot += keys[(r, k)] * queries[(r, q)];
                    }
                    let s = dot * scale;

                    let p = if k > q {
                        0.0
                    } else {
                        (s - m_vec[q]).exp() / l_vec[q]
                    };

                    let mut dp = 0.0f32;
                    for r in head_start..head_end {
                        dp += attn_output_grad[(r, q)] * values[(r, k)];
                    }

                    let ds = p * (dp - d_vec[q]);

                    for r in head_start..head_end {
                        values_grad[(r, k)] += p * attn_output_grad[(r, q)];
                    }

                    for r in head_start..head_end {
                        queries_grad[(r, q)] += ds * keys[(r, k)] * scale;
                    }

                    for r in head_start..head_end {
                        keys_grad[(r, k)] += ds * queries[(r, q)] * scale;
                    }
                }
            }
        }
    }
}

// ------------------------------------------------------------
// mHC helpers
// ------------------------------------------------------------

/// Mix two streams with doubly-stochastic matrix [[t, 1-t], [1-t, t]]
fn hc_mix(streams: &[Matrix; 2], t: f32) -> [Matrix; 2] {
    let n = streams[0].data.len();
    let mut mixed0 = Matrix::new(streams[0].rows, streams[0].cols);
    let mut mixed1 = Matrix::new(streams[0].rows, streams[0].cols);
    let omt = 1.0 - t;
    for i in 0..n {
        mixed0.data[i] = t * streams[0].data[i] + omt * streams[1].data[i];
        mixed1.data[i] = omt * streams[0].data[i] + t * streams[1].data[i];
    }
    [mixed0, mixed1]
}

/// Aggregate two streams into one: alpha[0]*s[0] + alpha[1]*s[1]
fn hc_aggregate(streams: &[Matrix; 2], alpha: &Matrix) -> Matrix {
    let a0 = alpha[(0, 0)];
    let a1 = alpha[(1, 0)];
    let n = streams[0].data.len();
    let mut out = Matrix::new(streams[0].rows, streams[0].cols);
    for i in 0..n {
        out.data[i] = a0 * streams[0].data[i] + a1 * streams[1].data[i];
    }
    out
}

/// Distribute sublayer output y back to streams: streams[i] = mixed[i] + beta[i] * y
fn hc_distribute(mixed: &[Matrix; 2], y: &Matrix, beta: &Matrix) -> [Matrix; 2] {
    let b0 = beta[(0, 0)];
    let b1 = beta[(1, 0)];
    let n = mixed[0].data.len();
    let mut s0 = Matrix::new(mixed[0].rows, mixed[0].cols);
    let mut s1 = Matrix::new(mixed[0].rows, mixed[0].cols);
    for i in 0..n {
        s0.data[i] = mixed[0].data[i] + b0 * y.data[i];
        s1.data[i] = mixed[1].data[i] + b1 * y.data[i];
    }
    [s0, s1]
}

/// Contract two streams into one: w[0]*s[0] + w[1]*s[1]
fn hc_contract(streams: &[Matrix; 2], weights: &Matrix) -> Matrix {
    hc_aggregate(streams, weights)
}

impl GPT {

    fn init(rows: usize, cols: usize, rng: &mut PythonRandom) -> Matrix {
        Matrix::from_fn(rows, cols, |_, _| rng.gauss(0.0, 0.08) as f32)
    }

    pub fn new(
        vocab_size: usize,
        block_size: usize,
        n_embd: usize,
        n_head: usize,
        rng: &mut PythonRandom,
    ) -> Self {

        let head_dim = n_embd / n_head;

        let mut params = vec![
            Self::init(vocab_size, n_embd, rng), // wte
            Self::init(block_size, n_embd, rng), // wpe
            Self::init(vocab_size, n_embd, rng), // lm_head
            Self::init(n_embd, n_embd, rng),     // wq
            Self::init(n_embd, n_embd, rng),     // wk
            Self::init(n_embd, n_embd, rng),     // wv
            Self::init(n_embd, n_embd, rng),     // wo
            Self::init(4*n_embd, n_embd, rng),   // fc1
            Self::init(n_embd, 4*n_embd, rng),   // fc2
        ];

        // mHC parameters with deterministic initialization
        // hc_attn_t: sigmoid(0.0) = 0.5 → A = [[0.5, 0.5], [0.5, 0.5]]
        let mut hc_attn_t = Matrix::new(1, 1);
        hc_attn_t[(0, 0)] = 0.0;
        params.push(hc_attn_t);

        // hc_attn_alpha: [0.5, 0.5] → equal aggregation
        let mut hc_attn_alpha = Matrix::new(N_STREAMS, 1);
        hc_attn_alpha[(0, 0)] = 0.5;
        hc_attn_alpha[(1, 0)] = 0.5;
        params.push(hc_attn_alpha);

        // hc_attn_beta: [1.0, 1.0] → full sublayer output to both streams
        let mut hc_attn_beta = Matrix::new(N_STREAMS, 1);
        hc_attn_beta[(0, 0)] = 1.0;
        hc_attn_beta[(1, 0)] = 1.0;
        params.push(hc_attn_beta);

        // hc_mlp_t: same as attn
        let mut hc_mlp_t = Matrix::new(1, 1);
        hc_mlp_t[(0, 0)] = 0.0;
        params.push(hc_mlp_t);

        let mut hc_mlp_alpha = Matrix::new(N_STREAMS, 1);
        hc_mlp_alpha[(0, 0)] = 0.5;
        hc_mlp_alpha[(1, 0)] = 0.5;
        params.push(hc_mlp_alpha);

        let mut hc_mlp_beta = Matrix::new(N_STREAMS, 1);
        hc_mlp_beta[(0, 0)] = 1.0;
        hc_mlp_beta[(1, 0)] = 1.0;
        params.push(hc_mlp_beta);

        // hc_contract: [0.5, 0.5] → equal contraction
        let mut hc_contract_w = Matrix::new(N_STREAMS, 1);
        hc_contract_w[(0, 0)] = 0.5;
        hc_contract_w[(1, 0)] = 0.5;
        params.push(hc_contract_w);

        let adam = params.iter()
            .map(|p| AdamState {
                m: Matrix::new(p.rows, p.cols),
                v: Matrix::new(p.rows, p.cols),
            }).collect();

        Self {
            n_embd,
            n_head,
            head_dim,

            wte: params[0].clone(),
            wpe: params[1].clone(),
            lm_head: params[2].clone(),
            attn_wq: params[3].clone(),
            attn_wk: params[4].clone(),
            attn_wv: params[5].clone(),
            attn_wo: params[6].clone(),
            mlp_fc1: params[7].clone(),
            mlp_fc2: params[8].clone(),

            hc_attn_t: params[9].clone(),
            hc_attn_alpha: params[10].clone(),
            hc_attn_beta: params[11].clone(),
            hc_mlp_t: params[12].clone(),
            hc_mlp_alpha: params[13].clone(),
            hc_mlp_beta: params[14].clone(),
            hc_contract: params[15].clone(),

            adam,
        }
    }

    pub fn forward(&self, tokens: &[usize]) -> (Cache, Matrix) {

        let seq_len = tokens.len() - 1;
        let ids = tokens[..seq_len].to_vec();

        // Embedding
        let mut embeddings = Matrix::new(self.n_embd, seq_len);

        for t in 0..seq_len {
            let id = ids[t];
            for r in 0..self.n_embd {
                embeddings[(r, t)] =
                    self.wte[(id, r)]
                    + self.wpe[(t, r)];
            }
        }

        let (embed_norm, embed_rms) = rmsnorm(&embeddings);

        // === Expand to N_STREAMS ===
        let streams: [Matrix; 2] = [embed_norm.clone(), embed_norm.clone()];

        // === Attention sublayer with mHC ===

        // 1. Mix with doubly-stochastic matrix
        let t_attn = 1.0 / (1.0 + (-self.hc_attn_t[(0, 0)]).exp()); // sigmoid
        let hc_attn_mixed = hc_mix(&streams, t_attn);

        // 2. Aggregate to single stream
        let hc_attn_aggregated = hc_aggregate(&hc_attn_mixed, &self.hc_attn_alpha);

        // 3. Attention sublayer
        let (attn_norm, attn_rms) = rmsnorm(&hc_attn_aggregated);

        let queries = Matrix::matmul(&self.attn_wq, &attn_norm);
        let keys = Matrix::matmul(&self.attn_wk, &attn_norm);
        let values = Matrix::matmul(&self.attn_wv, &attn_norm);

        let mut attn_output = Matrix::new(self.n_embd, seq_len);
        let mut attn_m_by_head = Vec::with_capacity(self.n_head);
        let mut attn_l_by_head = Vec::with_capacity(self.n_head);

        for h in 0..self.n_head {
            let head_start = h * self.head_dim;
            let head_end = head_start + self.head_dim;
            let (m_vec, l_vec) = flash_attention_forward_head(
                &queries, &keys, &values, &mut attn_output,
                head_start, head_end, self.head_dim, seq_len,
            );
            attn_m_by_head.push(m_vec);
            attn_l_by_head.push(l_vec);
        }

        let hc_attn_y = Matrix::matmul(&self.attn_wo, &attn_output);

        // 4. Distribute to streams
        let streams_after_attn = hc_distribute(&hc_attn_mixed, &hc_attn_y, &self.hc_attn_beta);

        // === MLP sublayer with mHC ===

        let hc_mlp_streams_in = streams_after_attn.clone();

        // 5. Mix
        let t_mlp = 1.0 / (1.0 + (-self.hc_mlp_t[(0, 0)]).exp()); // sigmoid
        let hc_mlp_mixed = hc_mix(&hc_mlp_streams_in, t_mlp);

        // 6. Aggregate
        let hc_mlp_aggregated = hc_aggregate(&hc_mlp_mixed, &self.hc_mlp_alpha);

        // 7. MLP sublayer
        let (mlp_norm, mlp_rms) = rmsnorm(&hc_mlp_aggregated);

        let mlp_hidden = Matrix::matmul(&self.mlp_fc1, &mlp_norm);
        let mlp_hidden_relu = mlp_hidden.relu();
        let hc_mlp_y = Matrix::matmul(&self.mlp_fc2, &mlp_hidden_relu);

        // 8. Distribute
        let streams_after_mlp = hc_distribute(&hc_mlp_mixed, &hc_mlp_y, &self.hc_mlp_beta);

        // === Contraction ===
        let hc_streams_final = streams_after_mlp.clone();
        let final_hidden = hc_contract(&hc_streams_final, &self.hc_contract);

        let logits = Matrix::matmul(&self.lm_head, &final_hidden);

        (
            Cache {
                ids,
                seq_len,
                embeddings,
                embed_rms,
                hc_attn_mixed,
                hc_attn_y,
                hc_attn_aggregated,
                attn_norm,
                attn_rms,
                queries,
                keys,
                values,
                attn_output,
                attn_m_by_head,
                attn_l_by_head,
                hc_mlp_streams_in,
                hc_mlp_mixed,
                hc_mlp_y,
                hc_mlp_aggregated,
                mlp_norm,
                mlp_rms,
                mlp_hidden,
                mlp_hidden_relu,
                hc_streams_final,
                final_hidden,
            },
            logits,
        )
    }

    pub fn cross_entropy(
        &self,
        logits: &Matrix,
        targets: &[usize],
    ) -> (f32, Matrix) {

        let mut probs = logits.clone();
        probs.softmax_columns();

        let mut loss = 0.0f32;

        for t in 0..targets.len() {
            loss -= probs[(targets[t], t)].ln();
        }

        loss /= targets.len() as f32;

        for t in 0..targets.len() {
            probs[(targets[t], t)] -= 1.0f32;
        }

        probs.scale_inplace(1.0f32 / targets.len() as f32);

        (loss, probs)
    }

    pub fn backward(&self, cache: &Cache, dlogits: &Matrix) -> Vec<Matrix> {
        let seq_len = cache.seq_len;
        let mut grads: Vec<Matrix> = vec![];

        let d_lm_head = Matrix::matmul(dlogits, &cache.final_hidden.transpose());
        let d_final_hidden = Matrix::matmul(&self.lm_head.transpose(), dlogits);

        // === Contraction backward ===
        let mut d_streams_final: [Matrix; 2] = [
            Matrix::new(self.n_embd, seq_len),
            Matrix::new(self.n_embd, seq_len),
        ];
        let mut d_hc_contract = Matrix::new(N_STREAMS, 1);
        for s in 0..N_STREAMS {
            let w = self.hc_contract[(s, 0)];
            for i in 0..d_final_hidden.data.len() {
                d_streams_final[s].data[i] = w * d_final_hidden.data[i];
            }
            d_hc_contract[(s, 0)] = Matrix::elementwise_dot(&d_final_hidden, &cache.hc_streams_final[s]);
        }

        // === MLP post-distribution backward ===
        // streams_final[i] = mixed_mlp[i] + beta_mlp[i] * y_mlp
        let mut d_mlp_mixed: [Matrix; 2] = [
            d_streams_final[0].clone(),
            d_streams_final[1].clone(),
        ];
        // d_y_mlp = beta[0]*d_streams[0] + beta[1]*d_streams[1]
        let mut d_y_mlp = Matrix::new(self.n_embd, seq_len);
        let mut d_hc_mlp_beta = Matrix::new(N_STREAMS, 1);
        for s in 0..N_STREAMS {
            let b = self.hc_mlp_beta[(s, 0)];
            for i in 0..d_y_mlp.data.len() {
                d_y_mlp.data[i] += b * d_streams_final[s].data[i];
            }
            d_hc_mlp_beta[(s, 0)] = Matrix::elementwise_dot(&d_streams_final[s], &cache.hc_mlp_y);
        }

        // === MLP sublayer backward ===
        let d_mlp_fc2 = Matrix::matmul(&d_y_mlp, &cache.mlp_hidden_relu.transpose());
        let mlp_hidden_relu_grad = Matrix::matmul(&self.mlp_fc2.transpose(), &d_y_mlp);
        let mut mlp_hidden_grad = Matrix::new(cache.mlp_hidden.rows, cache.mlp_hidden.cols);
        for idx in 0..mlp_hidden_grad.data.len() {
            mlp_hidden_grad.data[idx] =
                if cache.mlp_hidden.data[idx] > 0.0 {
                    mlp_hidden_relu_grad.data[idx]
                } else { 0.0 };
        }

        let mlp_norm_grad = Matrix::matmul(&self.mlp_fc1.transpose(), &mlp_hidden_grad);
        let d_mlp_fc1 = Matrix::matmul(&mlp_hidden_grad, &cache.mlp_norm.transpose());
        let d_mlp_aggregated =
            rmsnorm_backward(&mlp_norm_grad, &cache.hc_mlp_aggregated, &cache.mlp_rms);

        // === MLP pre-aggregation backward ===
        let mut d_hc_mlp_alpha = Matrix::new(N_STREAMS, 1);
        for s in 0..N_STREAMS {
            d_hc_mlp_alpha[(s, 0)] = Matrix::elementwise_dot(&d_mlp_aggregated, &cache.hc_mlp_mixed[s]);
            let a = self.hc_mlp_alpha[(s, 0)];
            for i in 0..d_mlp_mixed[s].data.len() {
                d_mlp_mixed[s].data[i] += a * d_mlp_aggregated.data[i];
            }
        }

        // === MLP mixing backward ===
        let t_mlp = 1.0 / (1.0 + (-self.hc_mlp_t[(0, 0)]).exp());
        let omt_mlp = 1.0 - t_mlp;
        let n = d_mlp_mixed[0].data.len();
        let mut d_mlp_streams_in: [Matrix; 2] = [
            Matrix::new(self.n_embd, seq_len),
            Matrix::new(self.n_embd, seq_len),
        ];
        // A^T = A (symmetric), so: d_in[0] = t*d_mixed[0] + (1-t)*d_mixed[1]
        for i in 0..n {
            d_mlp_streams_in[0].data[i] = t_mlp * d_mlp_mixed[0].data[i] + omt_mlp * d_mlp_mixed[1].data[i];
            d_mlp_streams_in[1].data[i] = omt_mlp * d_mlp_mixed[0].data[i] + t_mlp * d_mlp_mixed[1].data[i];
        }
        // d_t gradient
        let mut d_t_mlp_val = 0.0f32;
        for i in 0..n {
            d_t_mlp_val += (d_mlp_mixed[0].data[i] - d_mlp_mixed[1].data[i])
                         * (cache.hc_mlp_streams_in[0].data[i] - cache.hc_mlp_streams_in[1].data[i]);
        }
        let mut d_hc_mlp_t = Matrix::new(1, 1);
        d_hc_mlp_t[(0, 0)] = d_t_mlp_val * t_mlp * (1.0 - t_mlp); // sigmoid derivative

        // === Attention post-distribution backward ===
        // d_mlp_streams_in = d_streams_after_attn
        let mut d_attn_mixed: [Matrix; 2] = [
            d_mlp_streams_in[0].clone(),
            d_mlp_streams_in[1].clone(),
        ];
        let mut d_y_attn = Matrix::new(self.n_embd, seq_len);
        let mut d_hc_attn_beta = Matrix::new(N_STREAMS, 1);
        for s in 0..N_STREAMS {
            let b = self.hc_attn_beta[(s, 0)];
            for i in 0..d_y_attn.data.len() {
                d_y_attn.data[i] += b * d_mlp_streams_in[s].data[i];
            }
            d_hc_attn_beta[(s, 0)] = Matrix::elementwise_dot(&d_mlp_streams_in[s], &cache.hc_attn_y);
        }

        // === Attention sublayer backward ===
        let d_attn_wo = Matrix::matmul(&d_y_attn, &cache.attn_output.transpose());
        let attn_output_grad = Matrix::matmul(&self.attn_wo.transpose(), &d_y_attn);

        let mut queries_grad = Matrix::new(self.n_embd, seq_len);
        let mut keys_grad = Matrix::new(self.n_embd, seq_len);
        let mut values_grad = Matrix::new(self.n_embd, seq_len);

        for h in 0..self.n_head {
            let head_start = h * self.head_dim;
            let head_end = head_start + self.head_dim;
            flash_attention_backward_head(
                &attn_output_grad,
                &cache.queries, &cache.keys, &cache.values, &cache.attn_output,
                &cache.attn_m_by_head[h], &cache.attn_l_by_head[h],
                &mut queries_grad, &mut keys_grad, &mut values_grad,
                head_start, head_end, self.head_dim, seq_len,
            );
        }

        let d_attn_wq = Matrix::matmul(&queries_grad, &cache.attn_norm.transpose());
        let d_attn_wk = Matrix::matmul(&keys_grad, &cache.attn_norm.transpose());
        let d_attn_wv = Matrix::matmul(&values_grad, &cache.attn_norm.transpose());
        let mut attn_norm_grad = Matrix::matmul(&self.attn_wq.transpose(), &queries_grad);
        attn_norm_grad.add_inplace(&Matrix::matmul(&self.attn_wk.transpose(), &keys_grad));
        attn_norm_grad.add_inplace(&Matrix::matmul(&self.attn_wv.transpose(), &values_grad));

        let d_attn_aggregated =
            rmsnorm_backward(&attn_norm_grad, &cache.hc_attn_aggregated, &cache.attn_rms);

        // === Attention pre-aggregation backward ===
        let mut d_hc_attn_alpha = Matrix::new(N_STREAMS, 1);
        for s in 0..N_STREAMS {
            d_hc_attn_alpha[(s, 0)] = Matrix::elementwise_dot(&d_attn_aggregated, &cache.hc_attn_mixed[s]);
            let a = self.hc_attn_alpha[(s, 0)];
            for i in 0..d_attn_mixed[s].data.len() {
                d_attn_mixed[s].data[i] += a * d_attn_aggregated.data[i];
            }
        }

        // === Attention mixing backward ===
        let t_attn = 1.0 / (1.0 + (-self.hc_attn_t[(0, 0)]).exp());
        let omt_attn = 1.0 - t_attn;
        let mut d_embed_streams: [Matrix; 2] = [
            Matrix::new(self.n_embd, seq_len),
            Matrix::new(self.n_embd, seq_len),
        ];
        for i in 0..n {
            d_embed_streams[0].data[i] = t_attn * d_attn_mixed[0].data[i] + omt_attn * d_attn_mixed[1].data[i];
            d_embed_streams[1].data[i] = omt_attn * d_attn_mixed[0].data[i] + t_attn * d_attn_mixed[1].data[i];
        }
        // For single-layer: streams_in[0] = streams_in[1] = embed_norm, so d_t_attn = 0
        let mut d_hc_attn_t = Matrix::new(1, 1);
        d_hc_attn_t[(0, 0)] = 0.0;

        // === Expansion backward ===
        let mut d_embed_norm = d_embed_streams[0].clone();
        d_embed_norm.add_inplace(&d_embed_streams[1]);

        // === Embedding backward ===
        let embeddings_grad = rmsnorm_backward(&d_embed_norm, &cache.embeddings, &cache.embed_rms);

        let mut d_wte = Matrix::new(self.wte.rows, self.wte.cols);
        let mut d_wpe = Matrix::new(self.wpe.rows, self.wpe.cols);

        for t in 0..seq_len {
            let id = cache.ids[t];
            for r in 0..self.n_embd {
                let val = embeddings_grad[(r, t)];
                d_wte[(id, r)] += val;
                d_wpe[(t, r)] += val;
            }
        }

        grads.push(d_wte);
        grads.push(d_wpe);
        grads.push(d_lm_head);
        grads.push(d_attn_wq);
        grads.push(d_attn_wk);
        grads.push(d_attn_wv);
        grads.push(d_attn_wo);
        grads.push(d_mlp_fc1);
        grads.push(d_mlp_fc2);
        grads.push(d_hc_attn_t);
        grads.push(d_hc_attn_alpha);
        grads.push(d_hc_attn_beta);
        grads.push(d_hc_mlp_t);
        grads.push(d_hc_mlp_alpha);
        grads.push(d_hc_mlp_beta);
        grads.push(d_hc_contract);

        grads
    }

    pub fn step_all(
        &mut self,
        grads: Vec<Matrix>,
        step: usize,
        total_steps: usize,
    ) {

        let lr = 0.01f32;
        let beta1 = 0.85f32;
        let beta2 = 0.99f32;
        let eps = 1e-8f32;

        let mut params = [
            &mut self.wte,
            &mut self.wpe,
            &mut self.lm_head,
            &mut self.attn_wq,
            &mut self.attn_wk,
            &mut self.attn_wv,
            &mut self.attn_wo,
            &mut self.mlp_fc1,
            &mut self.mlp_fc2,
            &mut self.hc_attn_t,
            &mut self.hc_attn_alpha,
            &mut self.hc_attn_beta,
            &mut self.hc_mlp_t,
            &mut self.hc_mlp_alpha,
            &mut self.hc_mlp_beta,
            &mut self.hc_contract,
        ];

        for param_idx in 0..params.len() {
            let param = &mut params[param_idx];
            let grad = &grads[param_idx];
            let state = &mut self.adam[param_idx];
            let lr_t = lr * (1.0f32 - (step as f32 - 1.0f32) / total_steps as f32);

            for elem_idx in 0..param.data.len() {

                state.m.data[elem_idx] =
                    beta1 * state.m.data[elem_idx] +
                    (1.0 - beta1) * grad.data[elem_idx];

                state.v.data[elem_idx] =
                    beta2 * state.v.data[elem_idx] +
                    (1.0 - beta2) * grad.data[elem_idx] * grad.data[elem_idx];

                let m_hat =
                    state.m.data[elem_idx] / (1.0 - beta1.powi(step as i32));

                let v_hat =
                    state.v.data[elem_idx] / (1.0 - beta2.powi(step as i32));

                param.data[elem_idx] -=
                    lr_t * m_hat / (v_hat.sqrt() + eps);
            }
        }
    }
}
