mod algebra;
mod model;
mod mt19937_rng;

use crate::model::GPT;
use crate::mt19937_rng::PythonRandom;

use std::io::Write;

const RANDOM_SEED: u32 = 42;
const BLOCK_SIZE: usize = 16;
const EMBEDDING_DIM: usize = 16;
const NUM_HEADS: usize = 4;
const NUM_STEPS: usize = 50000;
const NUM_SAMPLES: usize = 20;
const TEMPERATURE: f32 = 0.5;

fn encode(text: &str, charset: &[char]) -> Vec<usize> {
    text.chars()
        .map(|ch| {
            charset
                .iter()
                .position(|candidate| *candidate == ch)
                .expect("character must exist in charset")
        })
        .collect()
}

fn main() {

    let mut rng = PythonRandom::new(RANDOM_SEED);

    // ------------------------------------------------------------
    // DATASET
    // ------------------------------------------------------------

    let text = std::fs::read_to_string("input.txt")
        .expect("failed to read input.txt");

    let mut docs: Vec<&str> =
        text.lines()
            .filter(|l| !l.trim().is_empty())
            .collect();

    rng.shuffle(&mut docs);
    println!("Num docs: {}", docs.len());
    let mut charset: Vec<char> = docs.join("").chars().collect();
    charset.sort();
    charset.dedup();
    let bos = charset.len();
    let vocab_size = bos + 1;
    println!("Vocab size: {}", vocab_size);

    // ------------------------------------------------------------
    // MODEL
    // ------------------------------------------------------------

    let mut model = GPT::new(
        vocab_size,
        BLOCK_SIZE,
        EMBEDDING_DIM,
        NUM_HEADS,
        &mut rng,
    );
    let num_params =
        model.wte.data.len()
        + model.wpe.data.len()
        + model.lm_head.data.len()
        + model.attn_wq.data.len()
        + model.attn_wk.data.len()
        + model.attn_wv.data.len()
        + model.attn_wo.data.len()
        + model.mlp_fc1.data.len()
        + model.mlp_fc2.data.len()
        + model.hc_attn_t.data.len()
        + model.hc_attn_alpha.data.len()
        + model.hc_attn_beta.data.len()
        + model.hc_mlp_t.data.len()
        + model.hc_mlp_alpha.data.len()
        + model.hc_mlp_beta.data.len()
        + model.hc_contract.data.len();
    println!("Num params: {}", num_params);

    // ------------------------------------------------------------
    // TRAINING LOOP
    // ------------------------------------------------------------

    for step in 0..NUM_STEPS {

        let current_doc = docs[step % docs.len()];

        let mut tokens = vec![bos];
        tokens.extend(encode(current_doc, &charset));
        if tokens.len() > BLOCK_SIZE {
            tokens.truncate(BLOCK_SIZE);
        }
        tokens.push(bos);

        let (cache, logits) =
            model.forward(&tokens);

        let (loss, dlogits) =
            model.cross_entropy(&logits, &tokens[1..]);

        let grads =
            model.backward(&cache, &dlogits);

        model.step_all(grads, step + 1, NUM_STEPS);

        if (step + 1) % 10 == 0 {
            let beta1_pow = 0.85f32.powi((step + 1) as i32);
            let beta2_pow = 0.99f32.powi((step + 1) as i32);
            print!(
                "Step {} / {} | loss {:.4} | beta1_pow {:.6} | beta2_pow {:.6} \r",
                step + 1,
                NUM_STEPS,
                loss,
                beta1_pow,
                beta2_pow,
            );
            std::io::stdout().flush().expect("failed to flush stdout");
        }
    }

    println!("\n\n-------- inference --------\n");
    for sample_idx in 0..NUM_SAMPLES {

        let mut generated_token_ids = vec![bos];
        let mut output = String::new();

        for _ in 0..BLOCK_SIZE {
            let mut input_tokens = generated_token_ids.clone();
            input_tokens.push(bos);
            let (_, logits) = model.forward(&input_tokens);
            let last_col = logits.cols - 1;

            // temperature scaling
            let mut scaled_logits = vec![0f32; vocab_size];
            let mut max_logit = f32::NEG_INFINITY;
            for token_id in 0..vocab_size {
                let logit = logits[(token_id, last_col)] / TEMPERATURE;
                scaled_logits[token_id] = logit;
                if logit > max_logit {
                    max_logit = logit;
                }
            }

            // numerically stable softmax
            let mut exp_sum = 0.0;
            for token_id in 0..vocab_size {
                scaled_logits[token_id] = (scaled_logits[token_id] - max_logit).exp();
                exp_sum += scaled_logits[token_id];
            }

            for token_id in 0..vocab_size {
                scaled_logits[token_id] /= exp_sum;
            }

            let next_token_id = rng.choices(&scaled_logits[..vocab_size], 1)[0];
            if next_token_id == bos {
                break;
            }

            generated_token_ids.push(next_token_id);
            output.push(charset[next_token_id]);
        }
        println!("{}: {}", sample_idx, output);
    }
}
