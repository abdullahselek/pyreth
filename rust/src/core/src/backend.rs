use std::ffi::CStr;
use std::ptr;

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
    let providers: Vec<String> = get_available_providers();
    let mut result: Vec<String> = Vec::with_capacity(providers.len());
    for provider in providers {
        result.push(provider);
    }
    result
}

pub fn is_provider_available(provider_name: &str) -> bool {
    let providers: Vec<String> = get_available_providers();
    providers.iter().any(|p| p == provider_name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_get_runtime_version() {
        assert_eq!(get_runtime_version(), "rel-1.31.0");
    }

    #[test]
    fn test_get_available_providers() {
        assert!(get_available_providers().len().ge(&1));
    }

    #[test]
    fn test_get_available_execution_providers() {
        assert!(get_available_execution_providers().len().ge(&1));
    }

    #[test]
    fn test_is_provider_available() {
        assert!(is_provider_available("CPUExecutionProvider"));
        assert!(!is_provider_available("CUDAExecutionProvider"))
    }
}
