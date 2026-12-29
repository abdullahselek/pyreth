use std::ffi::CStr;
use std::ptr;

#[cfg(any(
    feature = "tensorrt",
    feature = "cuda",
    feature = "coreml",
    feature = "directml",
    feature = "rocm"
))]
use ort::ep::{self, ExecutionProvider as OrtExecutionProvider};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionProvider {
    CPU,
    CoreML,
    CUDA,
    TensorRT,
    DirectML,
    ROCm,
}

pub struct Backend;

impl Backend {
    pub fn get_runtime_version() -> String {
        let info = ort::info();
        println!("ONNX Runtime info: {}", info);
        let splitted_info = info.split(",");
        let mut iter = splitted_info.take(1);
        let item = iter.next();
        let str_item = item.unwrap();
        let release_version = str_item.split("=").last().unwrap();
        release_version.to_owned()
    }

    pub fn get_available_providers() -> Vec<String> {
        let api = ort::api();
        let mut providers_ptr: *mut *mut std::os::raw::c_char = ptr::null_mut();
        let mut num_providers: std::os::raw::c_int = 0;

        unsafe {
            let status = (api.GetAvailableProviders)(&mut providers_ptr, &mut num_providers);
            if !status.0.is_null() {
                return Vec::new();
            }

            let mut providers = Vec::with_capacity(num_providers as usize);
            for i in 0..num_providers {
                let c_str = CStr::from_ptr(*providers_ptr.offset(i as isize));
                providers.push(c_str.to_string_lossy().into_owned());
            }

            let _ = (api.ReleaseAvailableProviders)(providers_ptr, num_providers);
            providers
        }
    }

    pub fn get_available_execution_providers() -> Vec<String> {
        let providers: Vec<String> = Backend::get_available_providers();
        let mut result: Vec<String> = Vec::with_capacity(providers.len());
        for provider in providers {
            result.push(provider);
        }
        result
    }

    pub fn is_provider_available(execution_provider: ExecutionProvider) -> bool {
        match execution_provider {
            #[cfg(feature = "tensorrt")]
            ExecutionProvider::TensorRT => ep::TensorRT::is_available().unwrap_or(false),

            #[cfg(feature = "cuda")]
            ExecutionProvider::CUDA => ep::CUDA::is_available().unwrap_or(false),

            #[cfg(feature = "coreml")]
            ExecutionProvider::CoreML => ep::CoreML::is_available().unwrap_or(false),

            #[cfg(feature = "directml")]
            ExecutionProvider::DirectML => ep::DirectML::is_available().unwrap_or(false),

            #[cfg(feature = "rocm")]
            ExecutionProvider::ROCm => ep::ROCm::is_available().unwrap_or(false),

            ExecutionProvider::CPU => true,

            #[allow(unreachable_patterns)]
            _ => false,
        }
    }

    pub fn get_best_available_provider() -> ExecutionProvider {
        const PRIORITY: &[ExecutionProvider] = &[
            ExecutionProvider::TensorRT,
            ExecutionProvider::CUDA,
            ExecutionProvider::CoreML,
            ExecutionProvider::DirectML,
            ExecutionProvider::ROCm,
        ];

        for ep in PRIORITY {
            if Self::is_provider_available(*ep) {
                return *ep;
            }
        }

        ExecutionProvider::CPU
    }

    pub fn has_hardware_acceleration() -> bool {
        let best_provider: ExecutionProvider = Self::get_best_available_provider();
        best_provider != ExecutionProvider::CPU
    }
}

#[cfg(test)]
mod tests {
    use crate::backend::Backend;

    #[test]
    fn test_get_runtime_version() {
        assert_eq!(Backend::get_runtime_version(), "rel-1.31.0");
    }

    #[test]
    fn test_get_available_providers() {
        assert!(Backend::get_available_providers().len().ge(&1));
    }

    #[test]
    fn test_get_available_execution_providers() {
        assert!(Backend::get_available_execution_providers().len().ge(&1));
    }

    #[test]
    fn test_is_provider_available() {
        assert!(Backend::is_provider_available(
            crate::backend::ExecutionProvider::CPU
        ));
        assert!(!Backend::is_provider_available(
            crate::backend::ExecutionProvider::CUDA
        ));
    }

    #[test]
    fn test_get_best_available_provider() {
        assert_eq!(
            Backend::get_best_available_provider(),
            crate::backend::ExecutionProvider::CPU
        );
    }

    #[test]
    fn test_has_hardware_acceleration() {
        assert!(!crate::backend::Backend::has_hardware_acceleration());
    }
}
