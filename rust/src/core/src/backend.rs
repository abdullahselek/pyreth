#[derive(Debug, PartialEq)]
pub enum ExecutionProvider {
    Cpu,
    CoreML,
    Cuda,
    TensorRT,
    DirectML,
    Rcom,
    Unknown,
}

pub fn parse_execution_provider(name: &str) -> ExecutionProvider {
    match name {
        "CPUExecutionProvider" => ExecutionProvider::Cpu,
        "CoreMLExecutionProvider" => ExecutionProvider::CoreML,
        "CUDAExecutionProvider" => ExecutionProvider::Cuda,
        "TensorrtExecutionProvider" => ExecutionProvider::TensorRT,
        "DmlExecutionProvider" => ExecutionProvider::DirectML,
        "ROCMExecutionProvider" => ExecutionProvider::Rcom,
        _ => ExecutionProvider::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_execution_provider() {
        assert_eq!(
            parse_execution_provider("CPUExecutionProvider"),
            ExecutionProvider::Cpu
        );
        assert_eq!(
            parse_execution_provider("ROCMExecutionProvider"),
            ExecutionProvider::Rcom
        );
        assert_eq!(
            parse_execution_provider("InvalidProvider"),
            ExecutionProvider::Unknown
        );
    }
}
