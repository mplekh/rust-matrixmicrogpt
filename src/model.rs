use crate::algebra::*;
use crate::mt19937_rng::PythonRandom;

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
    pub attn_probs_by_head: Vec<Matrix>,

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
        let mut attn_probs_by_head = vec![];

        for h in 0..self.n_head {

            let head_start = h * self.head_dim;
            let head_end = head_start + self.head_dim;

            let mut score_matrix = Matrix::new(seq_len, seq_len);

            for i in 0..seq_len {
                for j in 0..seq_len {
                    let mut dot_product = 0.0;
                    for r in head_start..head_end {
                        dot_product += keys[(r, i)] * queries[(r, j)];
                    }
                    score_matrix[(i, j)] = dot_product / (self.head_dim as f32).sqrt();
                }
            }

            for t in 0..seq_len {
                for j in (t+1)..seq_len {
                    score_matrix[(j, t)] = f32::NEG_INFINITY;
                }
            }

            score_matrix.softmax_columns();
            attn_probs_by_head.push(score_matrix.clone());

            for i in 0..seq_len {
                for r in head_start..head_end {
                    let mut weighted_sum = 0.0;
                    for j in 0..seq_len {
                        weighted_sum += values[(r, j)] * score_matrix[(j, i)];
                    }
                    attn_output[(r, i)] = weighted_sum;
                }
            }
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
                attn_probs_by_head,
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
            let attn_probs = &cache.attn_probs_by_head[h];

            for r in head_start..head_end {
                for i in 0..seq_len {
                    let mut weighted_sum = 0.0;
                    for j in 0..seq_len {
                        weighted_sum += attn_output_grad[(r, j)] * attn_probs[(i, j)];
                    }
                    values_grad[(r, i)] = weighted_sum;
                }
            }

            let mut attn_probs_grad = Matrix::new(seq_len, seq_len);
            for i in 0..seq_len {
                for j in 0..seq_len {
                    let mut dot_product = 0.0;
                    for r in head_start..head_end {
                        dot_product += cache.values[(r, i)] * attn_output_grad[(r, j)];
                    }
                    attn_probs_grad[(i, j)] = dot_product;
                }
            }

            let mut score_matrix_grad = Matrix::new(seq_len, seq_len);
            for col in 0..seq_len {
                let mut dot = 0.0;
                for row in 0..seq_len {
                    dot += attn_probs_grad[(row, col)] * attn_probs[(row, col)];
                }

                for row in 0..seq_len {
                    score_matrix_grad[(row, col)] =
                        attn_probs[(row, col)] *
                        (attn_probs_grad[(row, col)] - dot);
                }
            }

            let scale = 1.0f32 / (self.head_dim as f32).sqrt();
            for r in head_start..head_end {
                for i in 0..seq_len {
                    let mut weighted_sum = 0.0;
                    for j in 0..seq_len {
                        weighted_sum += cache.keys[(r, j)] * score_matrix_grad[(j, i)];
                    }
                    queries_grad[(r, i)] = weighted_sum * scale;
                }
            }

            for r in head_start..head_end {
                for i in 0..seq_len {
                    let mut weighted_sum = 0.0;
                    for j in 0..seq_len {
                        weighted_sum += cache.queries[(r, j)] * score_matrix_grad[(i, j)];
                    }
                    keys_grad[(r, i)] = weighted_sum * scale;
                }
            }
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
