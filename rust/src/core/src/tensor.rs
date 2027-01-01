use std::fmt;

pub const DEFAULT_ALIGNMENT: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatusCode {
    InvalidArgument,
    InvalidDimensions,
    AllocationFailed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorError {
    pub code: StatusCode,
    pub message: String,
}

impl TensorError {
    pub fn new(code: StatusCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

pub type Result<T> = std::result::Result<T, TensorError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataType {
    Float32,
    Float16,
    Int64,
    Int32,
    Int8,
    UInt8,
    Bool,
}

impl DataType {
    pub fn size_bytes(self) -> usize {
        match self {
            DataType::Float32 | DataType::Int32 => 4,
            DataType::Float16 => 2,
            DataType::Int64 => 8,
            DataType::Int8 | DataType::UInt8 | DataType::Bool => 1,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            DataType::Float32 => "float32",
            DataType::Float16 => "float16",
            DataType::Int64 => "int64",
            DataType::Int32 => "int32",
            DataType::Int8 => "int8",
            DataType::UInt8 => "uint8",
            DataType::Bool => "bool",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shape {
    dims: Vec<i64>,
}

impl Shape {
    pub fn new(dims: Vec<i64>) -> Self {
        Self { dims }
    }

    pub fn dims(&self) -> &[i64] {
        &self.dims
    }

    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    pub fn num_elements(&self) -> i64 {
        if self.dims.is_empty() {
            return 1;
        }
        self.dims.iter().product()
    }
}

impl std::ops::Index<usize> for Shape {
    type Output = i64;
    fn index(&self, index: usize) -> &Self::Output {
        &self.dims[index]
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.dims.is_empty() {
            return write!(f, "[]");
        }
        write!(f, "[")?;
        for (i, d) in self.dims.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{d}")?;
        }
        write!(f, "]")
    }
}

pub fn compute_contiguous_strides(shape: &[i64]) -> Vec<i64> {
    let r = shape.len();
    if r == 0 {
        return Vec::new();
    }
    let mut strides = vec![1; r];
    for i in (0..r - 1).rev() {
        strides[i] = strides[i + 1] * shape[i + 1].max(1);
    }
    strides
}

pub fn is_contiguous_layout(shape: &Shape, strides: &[i64]) -> bool {
    let r = shape.rank();
    if r == 0 || shape.num_elements() <= 1 {
        return true;
    }
    if r != strides.len() {
        return false;
    }
    let mut expected_stride = 1i64;
    for i in (0..r).rev() {
        let dim = shape[i];
        if dim == 1 {
            continue;
        }
        if strides[i] != expected_stride {
            return false;
        }
        expected_stride *= dim;
    }
    true
}
