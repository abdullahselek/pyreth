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
