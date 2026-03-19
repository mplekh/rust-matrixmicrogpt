use crate::algebra::*;
use crate::mt19937_rng::PythonRandom;

const FLASH_BLOCK: usize = 4;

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

    pub attn_residual_input: Matrix,
    pub attn_norm: Matrix,
    pub attn_rms: Vec<f32>,

    pub queries: Matrix,
    pub keys: Matrix,
    pub values: Matrix,
    pub attn_output: Matrix,
    pub attn_m_by_head: Vec<Vec<f32>>,
    pub attn_l_by_head: Vec<Vec<f32>>,

    pub mlp_residual_input: Matrix,
    pub mlp_norm: Matrix,
    pub mlp_rms: Vec<f32>,

    pub mlp_hidden: Matrix,
    pub mlp_hidden_relu: Matrix,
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

        let params = vec![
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

        // Attention
        let attn_residual_input = embed_norm.clone();
        let (attn_norm, attn_rms) = rmsnorm(&attn_residual_input);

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

        let mut attn_projected = Matrix::matmul(&self.attn_wo, &attn_output);
        attn_projected.add_inplace(&attn_residual_input);

        let mlp_residual_input = attn_projected.clone();
        let (mlp_norm, mlp_rms) = rmsnorm(&mlp_residual_input);

        // MLP
        let mlp_hidden = Matrix::matmul(&self.mlp_fc1, &mlp_norm);
        let mlp_hidden_relu = mlp_hidden.relu();
        let mut final_hidden = Matrix::matmul(&self.mlp_fc2, &mlp_hidden_relu);
        final_hidden.add_inplace(&mlp_residual_input);

        let logits = Matrix::matmul(&self.lm_head, &final_hidden);

        (
            Cache {
                ids,
                seq_len,
                embeddings,
                embed_rms,
                attn_residual_input,
                attn_norm,
                attn_rms,
                queries,
                keys,
                values,
                attn_output,
                attn_m_by_head,
                attn_l_by_head,
                mlp_residual_input,
                mlp_norm,
                mlp_rms,
                mlp_hidden,
                mlp_hidden_relu,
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
        let logits_grad_input = Matrix::matmul(&self.lm_head.transpose(), dlogits);
        let mlp_residual_grad = logits_grad_input.clone();

        // MLP
        let mlp_hidden_relu_grad = Matrix::matmul(&self.mlp_fc2.transpose(), &logits_grad_input);
        let d_mlp_fc2 = Matrix::matmul(&logits_grad_input, &cache.mlp_hidden_relu.transpose());
        let mut mlp_hidden_grad = Matrix::new(cache.mlp_hidden.rows, cache.mlp_hidden.cols);
        for idx in 0..mlp_hidden_grad.data.len() {
            mlp_hidden_grad.data[idx] =
                if cache.mlp_hidden.data[idx] > 0.0 {
                    mlp_hidden_relu_grad.data[idx]
                } else { 0.0 };
        }

        let mlp_norm_grad = Matrix::matmul(&self.mlp_fc1.transpose(), &mlp_hidden_grad);
        let d_mlp_fc1 = Matrix::matmul(&mlp_hidden_grad, &cache.mlp_norm.transpose());
        let mut attn_input_grad =
            rmsnorm_backward(&mlp_norm_grad, &cache.mlp_residual_input, &cache.mlp_rms);
        attn_input_grad.add_inplace(&mlp_residual_grad);
        let attn_residual_grad = attn_input_grad.clone();

        // Attention output
        let attn_output_grad = Matrix::matmul(&self.attn_wo.transpose(), &attn_input_grad);
        let d_attn_wo = Matrix::matmul(&attn_input_grad, &cache.attn_output.transpose());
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
        let mut attn_norm_grad =  Matrix::matmul(&self.attn_wq.transpose(), &queries_grad);
        attn_norm_grad.add_inplace(&Matrix::matmul(&self.attn_wk.transpose(), &keys_grad));
        attn_norm_grad.add_inplace(&Matrix::matmul(&self.attn_wv.transpose(), &values_grad));

        let mut embed_norm_grad =
            rmsnorm_backward(&attn_norm_grad, &cache.attn_residual_input, &cache.attn_rms);

        embed_norm_grad.add_inplace(&attn_residual_grad);
        let embeddings_grad = rmsnorm_backward(&embed_norm_grad, &cache.embeddings, &cache.embed_rms);

        // embedding grads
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
