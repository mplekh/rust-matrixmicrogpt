use std::ops::{Index, IndexMut};

#[derive(Clone)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Matrix {
    pub fn new(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn from_fn(rows: usize, cols: usize, mut f: impl FnMut(usize, usize) -> f32) -> Self {
        let mut matrix = Self::new(rows, cols);
        for row in 0..rows {
            for col in 0..cols {
                matrix[(row, col)] = f(row, col);
            }
        }
        matrix
    }

    #[inline]
    fn idx(&self, row: usize, col: usize) -> usize {
        col * self.rows + row
    }

    pub fn transpose(&self) -> Self {
        Matrix::from_fn(self.cols, self.rows, |row, col| self[(col, row)])
    }

    pub fn matmul(a: &Matrix, b: &Matrix) -> Matrix {
        assert_eq!(a.cols, b.rows);
        let mut out = Matrix::new(a.rows, b.cols);

        for j in 0..b.cols {
            for k in 0..a.cols {
                let bkj = b[(k, j)];
                for i in 0..a.rows {
                    out[(i, j)] += a[(i, k)] * bkj;
                }
            }
        }

        out
    }

    pub fn add_inplace(&mut self, other: &Matrix) {
        assert_eq!(self.rows, other.rows);
        assert_eq!(self.cols, other.cols);
        for i in 0..self.data.len() {
            self.data[i] += other.data[i];
        }
    }

    pub fn relu(&self) -> Matrix {
        Matrix::from_fn(self.rows, self.cols, |r, c| self[(r, c)].max(0.0))
    }

    pub fn scale_inplace(&mut self, scalar: f32) {
        for value in &mut self.data {
            *value *= scalar;
        }
    }

    pub fn colwise_max(&self) -> Vec<f32> {
        let mut max_per_col = vec![f32::NEG_INFINITY; self.cols];
        for col in 0..self.cols {
            for row in 0..self.rows {
                max_per_col[col] = max_per_col[col].max(self[(row, col)]);
            }
        }
        max_per_col
    }

    pub fn colwise_sum(&self) -> Vec<f32> {
        let mut sum_per_col = vec![0.0; self.cols];
        for col in 0..self.cols {
            for row in 0..self.rows {
                sum_per_col[col] += self[(row, col)];
            }
        }
        sum_per_col
    }

    pub fn sub_colwise(&mut self, values: &[f32]) {
        assert_eq!(values.len(), self.cols);
        for col in 0..self.cols {
            for row in 0..self.rows {
                self[(row, col)] -= values[col];
            }
        }
    }

    pub fn div_colwise(&mut self, values: &[f32]) {
        assert_eq!(values.len(), self.cols);
        for col in 0..self.cols {
            for row in 0..self.rows {
                self[(row, col)] /= values[col];
            }
        }
    }

    pub fn exp_inplace(&mut self) {
        for value in &mut self.data {
            *value = value.exp();
        }
    }

    pub fn elementwise_dot(a: &Matrix, b: &Matrix) -> f32 {
        assert_eq!(a.data.len(), b.data.len());
        a.data.iter().zip(b.data.iter()).map(|(x, y)| x * y).sum()
    }

    pub fn softmax_columns(&mut self) {
        let maxv = self.colwise_max();
        self.sub_colwise(&maxv);
        self.exp_inplace();
        let sums = self.colwise_sum();
        self.div_colwise(&sums);
    }
}

impl Index<(usize, usize)> for Matrix {
    type Output = f32;
    fn index(&self, index: (usize, usize)) -> &Self::Output {
        &self.data[self.idx(index.0, index.1)]
    }
}

impl IndexMut<(usize, usize)> for Matrix {
    fn index_mut(&mut self, index: (usize, usize)) -> &mut Self::Output {
        let idx = self.idx(index.0, index.1);
        &mut self.data[idx]
    }
}

// ------------------------------------------------
// RMSNorm
// ------------------------------------------------

pub fn rmsnorm(input: &Matrix) -> (Matrix, Vec<f32>) {
    const EPSILON: f32 = 1e-5;
    let mut rms_per_col = vec![0.0; input.cols];

    for col in 0..input.cols {
        let mut sum_sq = 0.0;
        for row in 0..input.rows {
            sum_sq += input[(row, col)] * input[(row, col)];
        }
        rms_per_col[col] = (sum_sq / input.rows as f32 + EPSILON).sqrt();
    }

    let mut normalized = Matrix::new(input.rows, input.cols);

    for col in 0..input.cols {
        for row in 0..input.rows {
            normalized[(row, col)] = input[(row, col)] / rms_per_col[col];
        }
    }

    (normalized, rms_per_col)
}

pub fn rmsnorm_backward(grad_output: &Matrix, input: &Matrix, rms_per_col: &[f32]) -> Matrix {
    assert_eq!(grad_output.rows, input.rows);
    assert_eq!(grad_output.cols, input.cols);
    assert_eq!(rms_per_col.len(), input.cols);
    let mut grad_input = Matrix::new(input.rows, input.cols);

    for col in 0..input.cols {
        let mut dot = 0.0;
        for row in 0..input.rows {
            dot += grad_output[(row, col)] * input[(row, col)];
        }

        for row in 0..input.rows {
            grad_input[(row, col)] =
                grad_output[(row, col)] / rms_per_col[col]
                - input[(row, col)] * dot
                / (rms_per_col[col].powi(3) * input.rows as f32);
        }
    }

    grad_input
}
